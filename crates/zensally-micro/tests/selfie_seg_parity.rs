//! End-to-end parity of `SelfieSegModel` / `SelfieSegMicro` against the
//! `tract-onnx` oracle on real photos and synthetic fixtures, plus warm
//! zero-allocation and multi-tier SIMD parity gates.
#![cfg(feature = "selfie_seg")]

use std::sync::{Arc, OnceLock, PoisonError};

use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
use tract_onnx::prelude::*;
use tract_onnx::tract_core::{floats::FloatPrecisionTranslator, transform::ModelTransform};
use zensally_micro::{SELFIE_SEG_SIZE, SelfieSegModel, SelfieSegWorkspace};

const MODEL_GZ: &[u8] = include_bytes!("../models/selfie_seg.onnx.gz");

const TEST_IMAGES: &[&str] = &[
    "test_data/portrait.jpg",
    "test_data/saliency/group.jpg",
    "test_data/saliency/dog_beach.jpg",
    "test_data/saliency/person_dark.jpg",
];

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
        .expect("selfie_seg gzip failed");
    assert_eq!(o.output_written, orig);
    out
}

/// The oracle, evaluated in `f64`. tract picks `f32` kernels by CPU, and on AVX2
/// without AVX-512 they are up to 5.2e-5 off on `dog_beach.jpg`, more than the
/// limit below.
fn tract_model() -> &'static Arc<TypedRunnableModel> {
    static M: OnceLock<Arc<TypedRunnableModel>> = OnceLock::new();
    M.get_or_init(|| {
        let bytes = raw_onnx();
        let mut model = tract_onnx::onnx()
            .model_for_read(&mut std::io::Cursor::new(&bytes))
            .expect("onnx parse")
            .with_input_fact(
                0,
                InferenceFact::dt_shape(DatumType::F32, [1, 3, SELFIE_SEG_SIZE, SELFIE_SEG_SIZE]),
            )
            .expect("input fact")
            .into_typed()
            .expect("typed model");
        // tract cannot run these in f64. Each output depends on a few inputs, so
        // in f32 they add no accumulated error.
        FloatPrecisionTranslator::with_filter(DatumType::F32, DatumType::F64, |node| {
            !matches!(&*node.op.name(), "HardSwish" | "Sigmoid" | "Resize")
        })
        .transform(&mut model)
        .expect("f64 model");
        model
            .into_optimized()
            .expect("optimize")
            .into_runnable()
            .expect("runnable")
    })
}

fn tract_forward(nhwc: &[f32]) -> Vec<f64> {
    let n = SELFIE_SEG_SIZE * SELFIE_SEG_SIZE;
    let mut nchw = vec![0.0f64; 3 * n];
    for i in 0..n {
        nchw[i] = f64::from(nhwc[i * 3]);
        nchw[n + i] = f64::from(nhwc[i * 3 + 1]);
        nchw[2 * n + i] = f64::from(nhwc[i * 3 + 2]);
    }
    let input =
        Tensor::from_shape(&[1, 3, SELFIE_SEG_SIZE, SELFIE_SEG_SIZE], &nchw).expect("tensor");
    let out = tract_model().run(tvec!(input.into())).expect("tract run");
    out[0]
        .as_plain_ram()
        .and_then(|t| t.as_slice::<f64>().ok())
        .expect("plain f64")
        .to_vec()
}

fn load_input(path: &str) -> Vec<f32> {
    let full = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path);
    let img = image::open(&full)
        .unwrap_or_else(|e| panic!("test image {}: {e}", full.display()))
        .resize_exact(
            SELFIE_SEG_SIZE as u32,
            SELFIE_SEG_SIZE as u32,
            image::imageops::FilterType::Triangle,
        )
        .to_rgb8();
    img.pixels()
        .flat_map(|p| p.0)
        .map(|v| v as f32 / 255.0)
        .collect()
}

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn selfie_seg_forward_matches_tract_on_real_images() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let model = SelfieSegModel::new().expect("selfie_seg load");
    let mut ws = SelfieSegWorkspace::new();
    let mut out = vec![0.0f32; SELFIE_SEG_SIZE * SELFIE_SEG_SIZE];

    for path in TEST_IMAGES {
        let input = load_input(path);
        let oracle = tract_forward(&input);
        model.forward_nhwc(&input, &mut ws, &mut out);

        assert_eq!(out.len(), oracle.len());
        let mut max_abs = 0.0f64;
        let mut sum_abs = 0.0f64;
        for (&a, &b) in out.iter().zip(oracle.iter()) {
            assert!((0.0..=1.0).contains(&a), "{path}: out of [0,1]: {a}");
            let d = (f64::from(a) - b).abs();
            max_abs = max_abs.max(d);
            sum_abs += d;
        }
        let mean_abs = sum_abs / out.len() as f64;
        eprintln!("{path}: selfie_seg vs tract max_abs={max_abs:e} mean_abs={mean_abs:e}");
        assert!(max_abs < 5e-5, "{path}: selfie_seg max_abs={max_abs:e}");
        assert!(mean_abs < 2e-6, "{path}: selfie_seg mean_abs={mean_abs:e}");
    }
}

#[test]
fn selfie_seg_tier_parity() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let model = SelfieSegModel::new().expect("selfie_seg load");
    let input = load_input(TEST_IMAGES[0]);
    let mut ws = SelfieSegWorkspace::new();
    let mut reference = vec![0.0f32; SELFIE_SEG_SIZE * SELFIE_SEG_SIZE];
    model.forward_nhwc(&input, &mut ws, &mut reference);

    let mut cur = vec![0.0f32; SELFIE_SEG_SIZE * SELFIE_SEG_SIZE];
    let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
        model.forward_nhwc(&input, &mut ws, &mut cur);
        let d = cur
            .iter()
            .zip(reference.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(d <= 3e-5, "selfie_seg tier diff {d} at {perm}");
    });
    eprintln!("selfie_seg tier parity: {report}");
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
fn selfie_seg_warm_forward_allocates_nothing() {
    use core::sync::atomic::Ordering;
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let model = SelfieSegModel::new().expect("selfie_seg load");
    let input = load_input(TEST_IMAGES[0]);
    let mut ws = SelfieSegWorkspace::new();
    let mut out = vec![0.0f32; SELFIE_SEG_SIZE * SELFIE_SEG_SIZE];

    model.forward_nhwc(&input, &mut ws, &mut out);
    let before = alloc_count::ALLOCS.load(Ordering::SeqCst);
    model.forward_nhwc(&input, &mut ws, &mut out);
    let allocs = alloc_count::ALLOCS.load(Ordering::SeqCst) - before;
    assert_eq!(
        allocs, 0,
        "warm selfie_seg forward allocated {allocs} times"
    );
}
