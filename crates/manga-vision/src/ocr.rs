//! Stage 3: Japanese manga text recognition using PP-OCRv5 (`cls` + `server_rec` + `ppocrv5_dict.txt`).

use std::collections::BTreeMap;

use image::DynamicImage;
use image::RgbImage;
use image::imageops::FilterType;
use manga_core::BubbleRegion;
use manga_core::TextOrientation;
use ndarray::Array4;
use ndarray::Ix2;
use ndarray::Ix3;
use ort::environment::Environment;
use ort::session::Session;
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

/// Runs Stage 3 PP-OCRv5 recognition on one page using preloaded sessions and dictionary.
pub fn recognize_page_ocr_with_sessions(
    sessions: &mut OcrSessions,
    image: &DynamicImage,
    regions: &mut [BubbleRegion],
) -> Result<(), VisionError> {
    let mut one = [(image, regions)];
    recognize_pages_ocr_with_sessions(sessions, &mut one)
}

/// Runs Stage 3 PP-OCRv5 recognition across multiple pages in one width-bucketed batch pass.
pub fn recognize_pages_ocr_with_sessions(
    sessions: &mut OcrSessions,
    pages: &mut [(&DynamicImage, &mut [BubbleRegion])],
) -> Result<(), VisionError> {
    struct PreparedLine {
        page_idx: usize,
        region_idx: usize,
        line_idx: usize,
        crop: RgbImage,
        horizontal: bool,
        upside_down: bool,
    }

    let cls_session = &mut sessions.cls;
    let rec_session = &mut sessions.rec;
    let dict = &sessions.dict;

    let mut prepared = Vec::new();
    for (page_idx, (image, regions)) in pages.iter().enumerate() {
        let rgb = image.to_rgb8();
        let (img_w, img_h) = rgb.dimensions();
        for (region_idx, region) in regions.iter().enumerate() {
            for (line_idx, line) in region.lines.iter().enumerate() {
                if line.is_furigana {
                    continue;
                }
                let x = (line.bbox.x.floor() as u32)
                    .saturating_sub(2)
                    .min(img_w.saturating_sub(1));
                let y = (line.bbox.y.floor() as u32)
                    .saturating_sub(2)
                    .min(img_h.saturating_sub(1));
                let r = (line.bbox.right().ceil() as u32).saturating_add(2).min(img_w);
                let b = (line.bbox.bottom().ceil() as u32).saturating_add(2).min(img_h);
                let w = r.saturating_sub(x).max(4).min(img_w - x);
                let h = b.saturating_sub(y).max(4).min(img_h - y);
                if w == 0 || h == 0 {
                    continue;
                }
                prepared.push(PreparedLine {
                    page_idx,
                    region_idx,
                    line_idx,
                    crop: image::imageops::crop_imm(&rgb, x, y, w, h).to_image(),
                    horizontal: line.orientation != TextOrientation::Vertical,
                    upside_down: false,
                });
            }
        }
    }

    let mut horizontal: Vec<&mut PreparedLine> =
        prepared.iter_mut().filter(|line| line.horizontal).collect();
    for chunk in horizontal.chunks_mut(batch_size(cls_session)) {
        let mut input = Array4::<f32>::zeros((chunk.len(), 3, 48, 192));
        for (idx, line) in chunk.iter().enumerate() {
            let resized = image::imageops::resize(&line.crop, 192, 48, FilterType::Triangle);
            write_bgr_half_slice(&mut input, idx, &resized, 0);
        }
        let outputs = cls_session.run(ort::inputs!["x" => Tensor::from_array(input)?])?;
        let scores = outputs["softmax_0.tmp_0"]
            .try_extract_array::<f32>()?
            .into_dimensionality::<Ix2>()
            .map_err(|err| VisionError::Shape(err.to_string()))?;
        if scores.shape() != [chunk.len(), 2] {
            return Err(VisionError::Shape(format!(
                "OCR orientation output: {:?}",
                scores.shape()
            )));
        }
        for (line, score) in chunk.iter_mut().zip(scores.rows()) {
            line.upside_down = score[1] > 0.90 && score[1] > score[0];
        }
    }

    let mut buckets: BTreeMap<u32, Vec<(PreparedLine, u32)>> = BTreeMap::new();
    for mut line in prepared {
        let crop = if !line.horizontal {
            image::imageops::rotate270(&line.crop)
        } else if line.upside_down {
            image::imageops::rotate180(&line.crop)
        } else {
            line.crop
        };
        let (width, height) = crop.dimensions();
        let target_w = (width as f32 * (48.0 / height as f32))
            .round()
            .clamp(32.0, 2048.0) as u32;
        line.crop = image::imageops::resize(&crop, target_w, 48, FilterType::CatmullRom);
        // Bucket widths to 32-px steps so CUDA caches a small set of batch shapes across pages.
        let bucket_w = (target_w + 16).div_ceil(32).max(1) * 32;
        buckets.entry(bucket_w).or_default().push((line, target_w));
    }

    let rec_batch_size = batch_size(rec_session);
    for (bucket_w, items) in buckets {
        for chunk in items.chunks(rec_batch_size) {
            // Match PaddleOCR batch zero-padding (0.0) so right-side bucket padding does not induce high-contrast edges.
            let mut input = Array4::<f32>::zeros((chunk.len(), 3, 48, bucket_w as usize));
            for (idx, (line, _)) in chunk.iter().enumerate() {
                write_bgr_half_slice(&mut input, idx, &line.crop, 8);
            }
            let tensor = Tensor::from_array(input)?;
            let outputs = rec_session.run(ort::inputs!["x" => tensor])?;
            let logits = outputs["fetch_name_0"]
                .try_extract_array::<f32>()?
                .into_dimensionality::<Ix3>()
                .map_err(|err| VisionError::Shape(err.to_string()))?;
            if logits.shape()[0] != chunk.len() {
                return Err(VisionError::Shape(format!(
                    "OCR recognition output: {:?}",
                    logits.shape()
                )));
            }

            for ((item, _), logits) in chunk.iter().zip(logits.outer_iter()) {
                let (text, conf) = ctc_greedy_decode(logits, dict);
                let line = &mut pages[item.page_idx].1[item.region_idx].lines[item.line_idx];
                line.text_ja = text.trim().to_string();
                line.confidence = conf;
            }
        }
    }

    for (_, regions) in pages.iter_mut() {
        for region in regions.iter_mut() {
            let mut combined = String::new();
            for line in &region.lines {
                if !line.is_furigana && !line.text_ja.is_empty() {
                    combined.push_str(&line.text_ja);
                }
            }
            region.source_ja = combined;
        }
    }

    Ok(())
}

fn batch_size(session: &Session) -> usize {
    match session
        .inputs()
        .first()
        .and_then(|input| input.dtype().tensor_shape())
    {
        Some(shape) if shape.first() == Some(&-1) => 16,
        _ => 1,
    }
}

fn write_bgr_half_slice(tensor: &mut Array4<f32>, batch_idx: usize, img: &RgbImage, x_offset: usize) {
    let (w, h) = img.dimensions();
    let dst_h = tensor.shape()[2];
    let dst_w = tensor.shape()[3];
    let plane_len = dst_h * dst_w;
    let batch_stride = 3 * plane_len;
    let scale = 2.0f32 / 255.0;
    if let Some(raw_dst) = tensor.as_slice_mut() {
        let item_dst = &mut raw_dst[batch_idx * batch_stride..(batch_idx + 1) * batch_stride];
        let (p0, rest) = item_dst.split_at_mut(plane_len);
        let (p1, p2) = rest.split_at_mut(plane_len);
        let src_raw = img.as_raw();
        let src_stride = w as usize * 3;
        for y in 0..h as usize {
            let src_row = &src_raw[y * src_stride..(y + 1) * src_stride];
            let dst_off = y * dst_w + x_offset;
            for (x, &[r, g, b]) in src_row.as_chunks::<3>().0.iter().enumerate() {
                p0[dst_off + x] = f32::from(b) * scale - 1.0;
                p1[dst_off + x] = f32::from(g) * scale - 1.0;
                p2[dst_off + x] = f32::from(r) * scale - 1.0;
            }
        }
    }
}

fn ctc_greedy_decode(logits: ndarray::ArrayView2<'_, f32>, dict: &[String]) -> (String, f32) {
    let mut out = String::new();
    let mut prev_idx: usize = 0;
    let mut prob_sum = 0.0f32;
    let mut char_count = 0u32;

    for step in logits.rows() {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        let mut raw_sum = 0.0f32;
        if let Some(slice) = step.as_slice() {
            for (c, &val) in slice.iter().enumerate() {
                raw_sum += val;
                if val > best_val {
                    best_val = val;
                    best_idx = c;
                }
            }
        } else {
            for (c, &val) in step.iter().enumerate() {
                raw_sum += val;
                if val > best_val {
                    best_val = val;
                    best_idx = c;
                }
            }
        }
        if best_idx != 0 && best_idx != prev_idx {
            let prob = softmax_peak(step, best_val, raw_sum);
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

fn softmax_peak(step: ndarray::ArrayView1<'_, f32>, max_val: f32, raw_sum: f32) -> f32 {
    // PP-OCRv5 ONNX rec already outputs softmax probabilities; avoid squashing them a second time.
    if (raw_sum - 1.0).abs() < 0.05 && (0.0..=1.0).contains(&max_val) {
        return max_val;
    }
    let denom: f32 = step.iter().map(|&value| (value - max_val).exp()).sum();
    if denom <= 0.0 { 0.0 } else { 1.0 / denom }
}
