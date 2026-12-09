#![forbid(unsafe_code)]

//! MediaPipe Selfie Segmentation via tract.
//!
//! MobileNetV3-based person segmentation (106K params, ~259KB gzipped).
//! Input: NCHW RGB float32 [0, 1], 256x256.
//! Output: single-channel alpha matte [1, 1, 256, 256] in [0, 1].
//!
//! This is a person-only segmentation model (not general salient object
//! detection). It's useful as a fast saliency proxy since most photos
//! that need smart cropping contain people.
//!
//! The ONNX model is simplified (onnxsim) with Resize ops converted to
//! scales-based for tract compatibility.

use tract_onnx::prelude::*;
use zensally::{ImageRef, PixelFormat, SaliencyDetector, SaliencyMap};

/// Embedded gzip-compressed MediaPipe Selfie Segmentation ONNX model.
const MODEL_GZ: &[u8] = include_bytes!("../../zensally-micro/models/selfie_seg.onnx.gz");

const INPUT_SIZE: usize = 256;

/// MediaPipe Selfie Segmentation detector using tract for pure-Rust ONNX inference.
pub struct SelfieSeg {
    model: Arc<TypedRunnableModel>,
    /// Reusable preprocessing buffer: [3, 256, 256] NCHW RGB.
    preprocess_buf: Vec<f32>,
}

impl SelfieSeg {
    /// Create a new selfie segmentation detector.
    pub fn new() -> Result<Self, anyhow::Error> {
        let model_bytes = crate::decompress_gz(MODEL_GZ);
        let proto = tract_onnx::onnx()
            .model_for_read(&mut std::io::Cursor::new(&model_bytes))?
            .with_input_fact(
                0,
                InferenceFact::dt_shape(DatumType::F32, [1, 3, INPUT_SIZE, INPUT_SIZE]),
            )?;
        let model = proto.into_optimized()?.into_runnable()?;

        let preprocess_buf = vec![0.0f32; 3 * INPUT_SIZE * INPUT_SIZE];

        Ok(Self {
            model,
            preprocess_buf,
        })
    }

    /// Preprocess: bilinear resize to 256x256 (stretch), RGB float32 [0, 1], NCHW layout.
    fn preprocess(
        &mut self,
        pixels: &[u8],
        src_w: u32,
        src_h: u32,
        src_stride: usize,
        format: PixelFormat,
    ) {
        let bpp = format.bytes_per_pixel();

        let (r_idx, g_idx, b_idx) = match format {
            PixelFormat::Bgra => (2, 1, 0),
            PixelFormat::Rgba | PixelFormat::Rgb => (0, 1, 2),
        };

        let x_ratio = if INPUT_SIZE > 1 {
            (src_w as f32 - 1.0) / (INPUT_SIZE as f32 - 1.0)
        } else {
            0.0
        };
        let y_ratio = if INPUT_SIZE > 1 {
            (src_h as f32 - 1.0) / (INPUT_SIZE as f32 - 1.0)
        } else {
            0.0
        };
        let plane_size = INPUT_SIZE * INPUT_SIZE;

        for dst_y in 0..INPUT_SIZE {
            let src_yf = dst_y as f32 * y_ratio;
            let y0 = src_yf as usize;
            let y1 = (y0 + 1).min(src_h as usize - 1);
            let fy = src_yf - y0 as f32;
            let fy_inv = 1.0 - fy;

            for dst_x in 0..INPUT_SIZE {
                let src_xf = dst_x as f32 * x_ratio;
                let x0 = src_xf as usize;
                let x1 = (x0 + 1).min(src_w as usize - 1);
                let fx = src_xf - x0 as f32;
                let fx_inv = 1.0 - fx;

                let off00 = y0 * src_stride + x0 * bpp;
                let off10 = y0 * src_stride + x1 * bpp;
                let off01 = y1 * src_stride + x0 * bpp;
                let off11 = y1 * src_stride + x1 * bpp;

                let w00 = fx_inv * fy_inv;
                let w10 = fx * fy_inv;
                let w01 = fx_inv * fy;
                let w11 = fx * fy;

                let r = pixels[off00 + r_idx] as f32 * w00
                    + pixels[off10 + r_idx] as f32 * w10
                    + pixels[off01 + r_idx] as f32 * w01
                    + pixels[off11 + r_idx] as f32 * w11;
                let g = pixels[off00 + g_idx] as f32 * w00
                    + pixels[off10 + g_idx] as f32 * w10
                    + pixels[off01 + g_idx] as f32 * w01
                    + pixels[off11 + g_idx] as f32 * w11;
                let b = pixels[off00 + b_idx] as f32 * w00
                    + pixels[off10 + b_idx] as f32 * w10
                    + pixels[off01 + b_idx] as f32 * w01
                    + pixels[off11 + b_idx] as f32 * w11;

                let pixel_idx = dst_y * INPUT_SIZE + dst_x;

                // NCHW RGB, scale to [0,1] only (no normalization)
                self.preprocess_buf[pixel_idx] = r / 255.0;
                self.preprocess_buf[plane_size + pixel_idx] = g / 255.0;
                self.preprocess_buf[2 * plane_size + pixel_idx] = b / 255.0;
            }
        }
    }

    /// Run segmentation from an already-normalized `256×256×3` NHWC RGB
    /// `[0, 1]` buffer into `out_256x256` without re-resizing the source image
    /// or allocating a new output `Vec<f32>`.
    #[cfg(all(feature = "yunet", feature = "microsalnet"))]
    pub(crate) fn forward_from_nhwc_256_into(&mut self, nhwc_256: &[f32], out_256x256: &mut [f32]) {
        const PLANE: usize = INPUT_SIZE * INPUT_SIZE;
        assert!(
            nhwc_256.len() >= 3 * PLANE && out_256x256.len() >= PLANE,
            "SelfieSeg::forward_from_nhwc_256_into: buffer too small"
        );
        let (r_plane, rest) = self.preprocess_buf[..3 * PLANE].split_at_mut(PLANE);
        let (g_plane, b_plane) = rest.split_at_mut(PLANE);
        for i in 0..PLANE {
            let s = i * 3;
            r_plane[i] = nhwc_256[s];
            g_plane[i] = nhwc_256[s + 1];
            b_plane[i] = nhwc_256[s + 2];
        }
        let Ok(input) = Tensor::from_shape(
            &[1, 3, INPUT_SIZE, INPUT_SIZE],
            &self.preprocess_buf[..3 * PLANE],
        ) else {
            out_256x256[..PLANE].fill(0.0);
            return;
        };
        let Ok(outputs) = self.model.run(tvec!(input.into())) else {
            out_256x256[..PLANE].fill(0.0);
            return;
        };
        let Ok(raw) = crate::output::plain_f32(&outputs[0]) else {
            out_256x256[..PLANE].fill(0.0);
            return;
        };
        for (dst, &v) in out_256x256[..PLANE].iter_mut().zip(raw.iter()) {
            *dst = v.clamp(0.0, 1.0);
        }
    }
}

impl SaliencyDetector for SelfieSeg {
    fn saliency_map(&mut self, image: &ImageRef<'_>) -> SaliencyMap {
        self.preprocess(
            image.pixels,
            image.width,
            image.height,
            image.stride,
            image.format,
        );

        let input = match Tensor::from_shape(
            &[1, 3, INPUT_SIZE, INPUT_SIZE],
            &self.preprocess_buf[..3 * INPUT_SIZE * INPUT_SIZE],
        ) {
            Ok(t) => t,
            Err(_) => {
                return SaliencyMap {
                    data: vec![0.0; INPUT_SIZE * INPUT_SIZE],
                    width: INPUT_SIZE as u32,
                    height: INPUT_SIZE as u32,
                };
            }
        };

        let outputs = match self.model.run(tvec!(input.into())) {
            Ok(o) => o,
            Err(_) => {
                return SaliencyMap {
                    data: vec![0.0; INPUT_SIZE * INPUT_SIZE],
                    width: INPUT_SIZE as u32,
                    height: INPUT_SIZE as u32,
                };
            }
        };

        let raw = match crate::output::plain_f32(&outputs[0]) {
            Ok(s) => s,
            Err(_) => {
                return SaliencyMap {
                    data: vec![0.0; INPUT_SIZE * INPUT_SIZE],
                    width: INPUT_SIZE as u32,
                    height: INPUT_SIZE as u32,
                };
            }
        };

        // Output is already sigmoided [0, 1] — just clamp
        let data: Vec<f32> = raw.iter().map(|&v| v.clamp(0.0, 1.0)).collect();

        SaliencyMap {
            data,
            width: INPUT_SIZE as u32,
            height: INPUT_SIZE as u32,
        }
    }
}
