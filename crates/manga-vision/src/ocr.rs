//! Stage 3: Japanese manga text recognition using PP-OCRv5 (`cls` + `server_rec` + `ppocrv5_dict.txt`).

use image::DynamicImage;
use image::Rgb;
use image::RgbImage;
use image::imageops::FilterType;
use manga_core::BubbleRegion;
use manga_core::TextOrientation;
use ndarray::Array4;
use ort::environment::Environment;
use ort::value::Tensor;

use crate::VisionError;
use crate::runtime::ModelPaths;
use crate::runtime::build_session;

/// Preloaded sessions and dictionary for Stage 3 PP-OCRv5 recognition.
pub struct OcrSessions {
    pub cls: ort::session::Session,
    pub rec: ort::session::Session,
    pub dict: Vec<String>,
}

impl OcrSessions {
    /// Loads PP-OCRv5 classification, recognition, and dictionary once for batch reuse.
    pub fn load(env: &Environment, models: &ModelPaths) -> Result<Self, VisionError> {
        let dict_raw = std::fs::read_to_string(&models.ppocr_dict).map_err(|source| VisionError::Io {
            path: models.ppocr_dict.clone(),
            source,
        })?;
        let dict: Vec<String> = dict_raw.lines().map(str::to_string).collect();
        let cls = build_session(env, &models.ppocr_cls)?;
        let rec = build_session(env, &models.ppocr_rec)?;
        Ok(Self { cls, rec, dict })
    }
}

/// Recognizes Japanese text inside every non-furigana `TextLine` via PP-OCRv5.
pub fn recognize_page_ocr(
    env: &Environment,
    models: &ModelPaths,
    image: &DynamicImage,
    regions: &mut [BubbleRegion],
) -> Result<(), VisionError> {
    let mut sessions = OcrSessions::load(env, models)?;
    recognize_page_ocr_with_sessions(&mut sessions, image, regions)
}

/// Runs Stage 3 PP-OCRv5 recognition using preloaded sessions and dictionary.
pub fn recognize_page_ocr_with_sessions(
    sessions: &mut OcrSessions,
    image: &DynamicImage,
    regions: &mut [BubbleRegion],
) -> Result<(), VisionError> {
    let rgb = image.to_rgb8();
    let (img_w, img_h) = rgb.dimensions();
    let cls_session = &mut sessions.cls;
    let rec_session = &mut sessions.rec;
    let dict = &sessions.dict;

    for region in regions.iter_mut() {
        let mut combined = String::new();
        for line in &mut region.lines {
            if line.is_furigana {
                continue;
            }
            let x = (line.bbox.x.floor() as i32 - 2).max(0) as u32;
            let y = (line.bbox.y.floor() as i32 - 2).max(0) as u32;
            let r = (line.bbox.right().ceil() as i32 + 2).min(img_w as i32) as u32;
            let b = (line.bbox.bottom().ceil() as i32 + 2).min(img_h as i32) as u32;
            let w = r.saturating_sub(x).max(4);
            let h = b.saturating_sub(y).max(4);

            let mut cropped = image::imageops::crop_imm(&rgb, x, y, w, h).to_image();
            if line.orientation == TextOrientation::Vertical {
                // Counterclockwise 90 deg rotation turns top-to-bottom columns into left-to-right strips.
                cropped = image::imageops::rotate270(&cropped);
            } else if is_upside_down(cls_session, &cropped)? {
                cropped = image::imageops::rotate180(&cropped);
            }

            let (cw, ch) = cropped.dimensions();
            let target_w = (((cw as f32) * (48.0 / (ch.max(1) as f32))).round() as u32).max(32);
            let resized = image::imageops::resize(&cropped, target_w, 48, FilterType::CatmullRom);
            let mut padded = RgbImage::from_pixel(target_w + 16, 48, Rgb([255, 255, 255]));
            image::imageops::overlay(&mut padded, &resized, 8, 0);

            let input = normalize_bgr_half(&padded);
            let tensor = Tensor::from_array(input)?;
            let outputs = rec_session.run(ort::inputs!["x" => tensor])?;
            let logits = outputs["fetch_name_0"].try_extract_array::<f32>()?;

            let (text, conf) = ctc_greedy_decode(&logits, dict);
            line.text_ja = text.trim().to_string();
            line.confidence = conf;

            if !line.text_ja.is_empty() {
                combined.push_str(&line.text_ja);
            }
        }
        region.source_ja = combined;
    }

    Ok(())
}

fn is_upside_down(session: &mut ort::session::Session, img: &RgbImage) -> Result<bool, VisionError> {
    let resized = image::imageops::resize(img, 192, 48, FilterType::Triangle);
    let input = normalize_bgr_half(&resized);
    let tensor = Tensor::from_array(input)?;
    let outputs = session.run(ort::inputs!["x" => tensor])?;
    let probs = outputs["softmax_0.tmp_0"].try_extract_array::<f32>()?;
    let p0 = probs[[0, 0]];
    let p180 = probs[[0, 1]];
    Ok(p180 > 0.90 && p180 > p0)
}

fn normalize_bgr_half(img: &RgbImage) -> Array4<f32> {
    let (w, h) = img.dimensions();
    let mut tensor = Array4::<f32>::zeros((1, 3, h as usize, w as usize));
    for y in 0..h {
        for x in 0..w {
            let Rgb([r, g, b]) = *img.get_pixel(x, y);
            tensor[[0, 0, y as usize, x as usize]] = (f32::from(b) / 255.0 - 0.5) / 0.5;
            tensor[[0, 1, y as usize, x as usize]] = (f32::from(g) / 255.0 - 0.5) / 0.5;
            tensor[[0, 2, y as usize, x as usize]] = (f32::from(r) / 255.0 - 0.5) / 0.5;
        }
    }
    tensor
}

fn ctc_greedy_decode(logits: &ndarray::ArrayViewD<'_, f32>, dict: &[String]) -> (String, f32) {
    let shape = logits.shape();
    let steps = shape.get(1).copied().unwrap_or(0);
    let vocab = shape.get(2).copied().unwrap_or(0);
    if steps == 0 || vocab == 0 {
        return (String::new(), 0.0);
    }

    let mut out = String::new();
    let mut prev_idx: usize = 0;
    let mut prob_sum = 0.0f32;
    let mut char_count = 0u32;

    for t in 0..steps {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for c in 0..vocab {
            let val = logits[[0, t, c]];
            if val > best_val {
                best_val = val;
                best_idx = c;
            }
        }
        if best_idx != 0 && best_idx != prev_idx {
            let prob = softmax_peak(logits, t, vocab, best_val);
            prob_sum += prob;
            char_count += 1;
            let dict_pos = best_idx - 1;
            if let Some(ch) = dict.get(dict_pos) {
                out.push_str(ch);
            } else if best_idx == dict.len() + 1 {
                out.push(' ');
            }
        }
        prev_idx = best_idx;
    }

    let avg_conf = if char_count == 0 {
        0.0
    } else {
        prob_sum / char_count as f32
    };
    (out, avg_conf)
}

fn softmax_peak(logits: &ndarray::ArrayViewD<'_, f32>, t: usize, vocab: usize, max_val: f32) -> f32 {
    let mut raw_sum = 0.0f32;
    for c in 0..vocab {
        raw_sum += logits[[0, t, c]];
    }
    // PP-OCRv5 ONNX rec already outputs softmax probabilities; avoid squashing them a second time.
    if (raw_sum - 1.0).abs() < 0.05 && (0.0..=1.0).contains(&max_val) {
        return max_val;
    }
    let mut denom = 0.0f32;
    for c in 0..vocab {
        denom += (logits[[0, t, c]] - max_val).exp();
    }
    if denom <= 0.0 { 0.0 } else { 1.0 / denom }
}
