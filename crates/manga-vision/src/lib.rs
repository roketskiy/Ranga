//! Vision pipeline: bubble detection, segmentation, PaddleOCR-VL manga recognition, and LaMa inpainting.

#![forbid(unsafe_code)]

pub mod bubble;
pub mod deps;
pub mod inpaint;
pub mod ocr;
pub mod overlay;
pub mod runtime;
pub mod text_loc;

use image::GrayImage;
use image::Luma;
use manga_core::BubbleRegion;
use serde::Deserialize;
use serde::Serialize;
use std::collections::HashMap;
use std::path::Path;
use std::path::PathBuf;
use thiserror::Error;

pub use bubble::BubbleMask;
pub use bubble::BubbleSessions;
pub use bubble::detect_and_segment_bubbles;
pub use bubble::detect_and_segment_with_sessions;
pub use inpaint::InpaintOptions;
pub use inpaint::InpaintSession;
pub use inpaint::NonDialoguePolicy;
pub use inpaint::inpaint_page;
pub use inpaint::inpaint_page_with_session;
pub use ocr::OcrSessions;
pub use ocr::recognize_page_ocr;
pub use ocr::recognize_page_ocr_with_sessions;
pub use ocr::recognize_pages_ocr_with_sessions;
pub use overlay::render_detection_overlay;
pub use runtime::ModelPaths;
pub use runtime::build_session;
pub use runtime::ensure_models;
pub use runtime::init_ort_env;
pub use text_loc::locate_text_lines;
pub use text_loc::locate_text_lines_with_session;

/// Fits `(width, height)` inside `max_side` and `max_pixels`, keeping small sizes at `1:1`.
pub(crate) fn fit_dimensions(
    width: u32,
    height: u32,
    max_side: u32,
    max_pixels: u64,
) -> (u32, u32) {
    if width == 0 || height == 0 {
        return (0, 0);
    }
    let area = u64::from(width) * u64::from(height);
    if width <= max_side && height <= max_side && area <= max_pixels {
        return (width, height);
    }
    let side_scale = f64::from(max_side) / f64::from(width.max(height));
    let area_scale = (max_pixels as f64 / area as f64).sqrt();
    let scale = side_scale.min(area_scale).min(1.0);
    let out_w = ((f64::from(width) * scale).round() as u32).clamp(1, max_side);
    let out_h = ((f64::from(height) * scale).round() as u32).clamp(1, max_side);
    (out_w, out_h)
}

#[derive(Serialize, Deserialize)]
struct MaskMeta {
    id: usize,
    origin_x: u32,
    origin_y: u32,
    width: u32,
    height: u32,
    file: String,
}

/// Per-page pixel masks generated during bubble segmentation for inpainting and safe typesetting.
#[derive(Clone, Debug, Default)]
pub struct PageMaskSet {
    /// Map from `BubbleRegion::id` to its cropped binary interior mask.
    pub bubble_masks: HashMap<usize, BubbleMask>,
}

impl PageMaskSet {
    /// Persists all bubble interior masks to `dir` so later stages can run standalone.
    pub fn save_to_dir(&self, dir: &Path) -> Result<(), VisionError> {
        std::fs::create_dir_all(dir).map_err(|source| VisionError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let mut metas = Vec::new();
        for (&id, mask) in &self.bubble_masks {
            let file_name = format!("mask_{id:04}.png");
            let mut img = GrayImage::new(mask.width, mask.height);
            for y in 0..mask.height {
                for x in 0..mask.width {
                    let val = if mask.data[(y * mask.width + x) as usize] != 0 {
                        255
                    } else {
                        0
                    };
                    img.put_pixel(x, y, Luma([val]));
                }
            }
            img.save(dir.join(&file_name))?;
            metas.push(MaskMeta {
                id,
                origin_x: mask.origin_x,
                origin_y: mask.origin_y,
                width: mask.width,
                height: mask.height,
                file: file_name,
            });
        }
        let json = serde_json::to_string_pretty(&metas)
            .map_err(|err| VisionError::Shape(format!("mask manifest encode: {err}")))?;
        let manifest_path = dir.join("masks.json");
        std::fs::write(&manifest_path, json).map_err(|source| VisionError::Io {
            path: manifest_path,
            source,
        })?;
        Ok(())
    }

    /// Loads saved bubble interior masks from `dir` or rebuilds fallback masks from `bubbles`.
    #[must_use]
    pub fn load_or_fallback(dir: Option<&Path>, bubbles: &[BubbleRegion]) -> Self {
        if let Some(d) = dir
            && let Ok(raw) = std::fs::read_to_string(d.join("masks.json"))
            && let Ok(metas) = serde_json::from_str::<Vec<MaskMeta>>(&raw)
        {
            let mut loaded = HashMap::new();
            for meta in metas {
                if let Ok(img) = image::open(d.join(&meta.file)) {
                    let gray = img.to_luma8();
                    let data: Vec<u8> = gray.as_raw().iter().map(|&v| u8::from(v > 127)).collect();
                    loaded.insert(
                        meta.id,
                        BubbleMask {
                            origin_x: meta.origin_x,
                            origin_y: meta.origin_y,
                            width: meta.width,
                            height: meta.height,
                            data,
                        },
                    );
                }
            }
            if !loaded.is_empty() {
                return Self {
                    bubble_masks: loaded,
                };
            }
        }

        let mut fallback = HashMap::new();
        for b in bubbles {
            let ox = b.bbox.x.floor().max(0.0) as u32;
            let oy = b.bbox.y.floor().max(0.0) as u32;
            let w = (b.bbox.width.ceil() as u32).max(1);
            let h = (b.bbox.height.ceil() as u32).max(1);
            fallback.insert(
                b.id,
                BubbleMask {
                    origin_x: ox,
                    origin_y: oy,
                    width: w,
                    height: h,
                    data: vec![1u8; (w * h) as usize],
                },
            );
        }
        Self {
            bubble_masks: fallback,
        }
    }
}

/// Errors produced by ONNX vision models, runtime loading, or model downloads.
#[derive(Debug, Error)]
#[must_use]
pub enum VisionError {
    #[error("ONNX runtime error: {0}")]
    Ort(#[from] ort::Error),
    #[error("ONNX dynamic loader error: {0}")]
    LoadDynamic(#[from] ort::LoadDynamicError),
    #[error("Image error: {0}")]
    Image(#[from] image::ImageError),
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("Model download error: {0}")]
    Download(String),
    #[error("Download cancelled")]
    Cancelled,
    #[error("ONNX runtime library not found: {0}")]
    RuntimeNotFound(String),
    #[error("ONNX execution provider: {0}")]
    Provider(String),
    #[error("OCR server error: {0}")]
    OcrServer(String),
    #[error("Invalid tensor shape: {0}")]
    Shape(String),
}
