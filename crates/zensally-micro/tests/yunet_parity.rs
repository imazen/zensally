//! End-to-end parity of `YuNetModel` / `YuNetMicroDetector` against the
//! `tract-onnx` oracle on real photos and synthetic fixtures, plus warm
//! zero-allocation and multi-tier SIMD parity gates.
#![cfg(feature = "yunet")]

use std::sync::{Arc, OnceLock, PoisonError};

use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
use tract_onnx::prelude::*;
use zensally::{FaceDetector, ImageRef, PixelFormat};
use zensally_micro::{
    YUNET_INPUT_SIZE, YuNetMicroDetector, YuNetModel, YuNetRawOutputs, YuNetWorkspace,
    preprocess_image_yunet_640_nhwc,
};

const MODEL_GZ: &[u8] = include_bytes!("../models/yunet_2023mar.onnx.gz");

const TEST_IMAGES: &[&str] = &["test_data/portrait.jpg", "test_data/saliency/group.jpg"];

struct TractYuNet {
    model: Arc<TypedRunnableModel>,
    mapping: [usize; 12],
}

fn raw_onnx() -> Vec<u8> {
    let len = MODEL_GZ.len();
    let orig = u32::from_le_bytes([
        MODEL_GZ[len - 4],
        MODEL_GZ[len - 3],
        MODEL_GZ[len - 2],
        MODEL_GZ[len - 1],
    ]) as usize;
    let mut out = vec![0u8; orig];
    let o = zenflate::Decompressor::new()
        .gzip_decompress(MODEL_GZ, &mut out, enough::Unstoppable)
        .expect("yunet gzip failed");
    assert_eq!(o.output_written, orig);
    out
}

fn tract_yunet() -> &'static TractYuNet {
    static M: OnceLock<TractYuNet> = OnceLock::new();
    M.get_or_init(|| {
        let bytes = raw_onnx();
        let model = tract_onnx::onnx()
            .model_for_read(&mut std::io::Cursor::new(&bytes))
            .expect("onnx parse")
            .with_input_fact(
                0,
                InferenceFact::dt_shape(DatumType::F32, [1, 3, YUNET_INPUT_SIZE, YUNET_INPUT_SIZE]),
            )
            .expect("input fact");
        let labels: Vec<(usize, String)> = model
            .output_outlets()
            .expect("outlets")
            .iter()
            .enumerate()
            .filter_map(|(i, o)| model.outlet_label(*o).map(|n| (i, n.to_string())))
            .collect();
        let find = |pfx: &str, s: usize| {
            let name = format!("{pfx}_{s}");
            labels.iter().find(|(_, n)| n == &name).expect(&name).0
        };
        let mapping = [
            find("cls", 8),
            find("cls", 16),
            find("cls", 32),
            find("obj", 8),
            find("obj", 16),
            find("obj", 32),
            find("bbox", 8),
            find("bbox", 16),
            find("bbox", 32),
            find("kps", 8),
            find("kps", 16),
            find("kps", 32),
        ];
        let runnable = model
            .into_optimized()
            .expect("optimize")
            .into_runnable()
            .expect("runnable");
        TractYuNet {
            model: runnable,
            mapping,
        }
    })
}

fn tract_forward(nhwc_bgr: &[f32]) -> Vec<Vec<f32>> {
    let n = YUNET_INPUT_SIZE * YUNET_INPUT_SIZE;
    let mut nchw = vec![0.0f32; 3 * n];
    for i in 0..n {
        nchw[i] = nhwc_bgr[i * 3];
        nchw[n + i] = nhwc_bgr[i * 3 + 1];
        nchw[2 * n + i] = nhwc_bgr[i * 3 + 2];
    }
    let input =
        Tensor::from_shape(&[1, 3, YUNET_INPUT_SIZE, YUNET_INPUT_SIZE], &nchw).expect("tensor");
    let ty = tract_yunet();
    let outs = ty.model.run(tvec!(input.into())).expect("tract run");
    ty.mapping
        .iter()
        .map(|&idx| {
            outs[idx]
                .as_plain_ram()
                .and_then(|t| t.as_slice::<f32>().ok())
                .expect("plain f32")
                .to_vec()
        })
        .collect()
}

fn load_rgb_image(path: &str) -> (Vec<u8>, u32, u32) {
    let full = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path);
    let img = image::open(&full)
        .unwrap_or_else(|e| panic!("test image {}: {e}", full.display()))
        .to_rgb8();
    let (w, h) = img.dimensions();
    (img.into_raw(), w, h)
}

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn yunet_forward_matches_tract_all_12_heads() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let model = YuNetModel::new().expect("yunet load");
    let mut ws = YuNetWorkspace::new();
    let mut out = YuNetRawOutputs::new();
    let mut nhwc = vec![0.0f32; YUNET_INPUT_SIZE * YUNET_INPUT_SIZE * 3];

    for path in TEST_IMAGES {
        let (rgb, w, h) = load_rgb_image(path);
        let img = ImageRef::new(&rgb, w, h, PixelFormat::Rgb).unwrap();
        preprocess_image_yunet_640_nhwc(&img, &mut nhwc);

        let oracle = tract_forward(&nhwc);
        model.forward_nhwc(&nhwc, &mut ws, &mut out);

        let micro_heads: [&[f32]; 12] = [
            &out.cls[0],
            &out.cls[1],
            &out.cls[2],
            &out.obj[0],
            &out.obj[1],
            &out.obj[2],
            &out.bbox[0],
            &out.bbox[1],
            &out.bbox[2],
            &out.kps[0],
            &out.kps[1],
            &out.kps[2],
        ];
        let head_names = [
            "cls_8", "cls_16", "cls_32", "obj_8", "obj_16", "obj_32", "bbox_8", "bbox_16",
            "bbox_32", "kps_8", "kps_16", "kps_32",
        ];

        let mut worst_abs = 0.0f32;
        let mut worst_rel = 0.0f32;
        for i in 0..12 {
            assert_eq!(micro_heads[i].len(), oracle[i].len(), "{}", head_names[i]);
            for (&a, &b) in micro_heads[i].iter().zip(oracle[i].iter()) {
                assert!(a.is_finite(), "non-finite in {}", head_names[i]);
                let diff = (a - b).abs();
                let tol = 2e-5 + 2e-5 * b.abs();
                assert!(
                    diff <= tol,
                    "{path} {}: micro={a} tract={b} diff={diff:e} tol={tol:e}",
                    head_names[i]
                );
                worst_abs = worst_abs.max(diff);
                worst_rel = worst_rel.max(diff / (1.0 + b.abs()));
            }
        }
        eprintln!(
            "{path}: yunet vs tract (134,400 vals) worst_abs={worst_abs:e} worst_rel={worst_rel:e}"
        );
    }
}

#[test]
fn yunet_detects_faces_and_landmarks_on_real_photos() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let mut det = YuNetMicroDetector::new().expect("yunet load");

    let (rgb, w, h) = load_rgb_image("test_data/portrait.jpg");
    let img = ImageRef::new(&rgb, w, h, PixelFormat::Rgb).unwrap();
    let faces = det.detect(&img);
    let with_kps = det.detect_with_landmarks(&img);
    assert!(
        !faces.is_empty(),
        "portrait.jpg should detect at least 1 face"
    );
    assert_eq!(faces.len(), with_kps.len());
    assert!(
        faces[0].confidence > 0.7,
        "portrait face confidence={}",
        faces[0].confidence
    );
    assert!(with_kps[0].landmarks.is_some());

    let (rgb_g, wg, hg) = load_rgb_image("test_data/saliency/group.jpg");
    let img_g = ImageRef::new(&rgb_g, wg, hg, PixelFormat::Rgb).unwrap();
    let group_faces = det.detect(&img_g);
    assert!(
        group_faces.len() >= 2,
        "group.jpg should detect multiple faces, got {}",
        group_faces.len()
    );
}

#[test]
fn yunet_tier_parity() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let model = YuNetModel::new().expect("yunet load");
    let (rgb, w, h) = load_rgb_image("test_data/portrait.jpg");
    let img = ImageRef::new(&rgb, w, h, PixelFormat::Rgb).unwrap();
    let mut nhwc = vec![0.0f32; YUNET_INPUT_SIZE * YUNET_INPUT_SIZE * 3];
    preprocess_image_yunet_640_nhwc(&img, &mut nhwc);

    let mut ws = YuNetWorkspace::new();
    let mut reference = YuNetRawOutputs::new();
    model.forward_nhwc(&nhwc, &mut ws, &mut reference);

    let mut cur = YuNetRawOutputs::new();
    let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
        model.forward_nhwc(&nhwc, &mut ws, &mut cur);
        for lvl in 0..3 {
            for (a, b) in cur.cls[lvl].iter().zip(reference.cls[lvl].iter()) {
                assert!((a - b).abs() <= 2e-5, "cls tier diff at {perm}: {a} vs {b}");
            }
            for (a, b) in cur.bbox[lvl].iter().zip(reference.bbox[lvl].iter()) {
                assert!(
                    (a - b).abs() <= 2e-5,
                    "bbox tier diff at {perm}: {a} vs {b}"
                );
            }
        }
    });
    eprintln!("yunet tier parity: {report}");
}

mod alloc_count {
    use core::sync::atomic::{AtomicUsize, Ordering};
    use std::alloc::{GlobalAlloc, Layout, System};

    pub static ALLOCS: AtomicUsize = AtomicUsize::new(0);

    pub struct Counting;
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            ALLOCS.fetch_add(1, Ordering::SeqCst);
            unsafe { System.alloc(l) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            unsafe { System.dealloc(p, l) }
        }
    }
}

#[global_allocator]
static COUNTING: alloc_count::Counting = alloc_count::Counting;

#[test]
fn yunet_warm_forward_allocates_nothing() {
    use core::sync::atomic::Ordering;
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let model = YuNetModel::new().expect("yunet load");
    let mut ws = YuNetWorkspace::new();
    let mut out = YuNetRawOutputs::new();
    let nhwc = vec![127.0f32; YUNET_INPUT_SIZE * YUNET_INPUT_SIZE * 3];

    model.forward_nhwc(&nhwc, &mut ws, &mut out);
    let before = alloc_count::ALLOCS.load(Ordering::SeqCst);
    model.forward_nhwc(&nhwc, &mut ws, &mut out);
    let allocs = alloc_count::ALLOCS.load(Ordering::SeqCst) - before;
    assert_eq!(allocs, 0, "warm yunet forward allocated {allocs} times");
}
