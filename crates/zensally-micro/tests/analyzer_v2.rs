//! Integration tests for the tract-free `CropAnalyzerV2` and `MicroCropAnalyzer`,
//! including cooperative cancellation and progress via `how-far`.
#![cfg(feature = "analyzer_v2")]

use std::path::Path;
use zensally::sat_crop::{SatCropConfig, SatCropMode};
use zensally::{CropMetadata, ImageRef, PixelFormat};
use zensally_micro::{CropAnalyzerV2, MicroCropAnalyzer, MicroError};

fn portrait_image() -> (Vec<u8>, u32, u32) {
    let img_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("test_data/portrait.jpg");
    let img = image::open(&img_path)
        .expect("failed to open portrait.jpg")
        .to_rgb8();
    let (w, h) = img.dimensions();
    (img.into_raw(), w, h)
}

#[test]
fn crop_analyzer_v2_end_to_end_and_metadata_roundtrip() {
    let (rgb, w, h) = portrait_image();
    let img = ImageRef::new(&rgb, w, h, PixelFormat::Rgb).unwrap();

    let mut analyzer = CropAnalyzerV2::new().expect("CropAnalyzerV2::new");
    assert!(analyzer.workspace_bytes() > 0);

    let requests = [
        ((1, 1), SatCropMode::Minimal),
        ((1, 1), SatCropMode::Maximal),
        ((16, 9), SatCropMode::Minimal),
        ((9, 16), SatCropMode::Maximal),
    ];
    let crops = analyzer.compute_crops(&img, &requests, &[]);
    assert_eq!(crops.len(), requests.len());
    for (i, c) in crops.iter().enumerate() {
        let r = c.unwrap_or_else(|| panic!("request {i} returned None"));
        assert!(r.w > 0 && r.h > 0 && r.x + r.w <= w && r.y + r.h <= h);
    }

    let meta = analyzer.extract_metadata(&img, &[]);
    assert!(
        !meta.subjects.is_empty(),
        "portrait should contain a face subject"
    );
    let cbor = meta.to_cbor();
    let decoded = CropMetadata::from_cbor(&cbor).expect("valid CBOR");
    assert_eq!(decoded, meta);

    let meta_crops = decoded.compute_crops(w, h, &requests, &[], &SatCropConfig::default());
    assert_eq!(meta_crops.len(), requests.len());
    for c in &meta_crops {
        assert!(c.is_some());
    }
}

#[test]
fn pulse_cancellation_stops_crop_analyzer_v2_and_micro_crop_analyzer() {
    let (rgb, w, h) = portrait_image();
    let img = ImageRef::new(&rgb, w, h, PixelFormat::Rgb).unwrap();

    struct AlwaysCancelled;
    impl enough::Stop for AlwaysCancelled {
        fn check(&self) -> Result<(), enough::StopReason> {
            Err(enough::StopReason::Cancelled)
        }
        fn may_stop(&self) -> bool {
            true
        }
    }
    let cancelled = how_far::StopOnly::borrowed(&AlwaysCancelled);

    let mut v2 = CropAnalyzerV2::new().expect("CropAnalyzerV2::new");
    let err = v2
        .compute_crop_with_pulse(&img, (1, 1), SatCropMode::Minimal, &[], &cancelled)
        .expect_err("cancelled pulse must abort CropAnalyzerV2");
    assert!(matches!(err.error(), MicroError::Cancelled(_)));

    let mut fast = MicroCropAnalyzer::new().expect("MicroCropAnalyzer::new");
    assert!(fast.workspace_bytes() > 0);
    let err2 = fast
        .compute_crops_with_pulse(&img, &[((1, 1), SatCropMode::Minimal)], &[], &cancelled)
        .expect_err("cancelled pulse must abort MicroCropAnalyzer");
    assert!(matches!(err2.error(), MicroError::Cancelled(_)));
}
