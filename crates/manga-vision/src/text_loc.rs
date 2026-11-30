//! Stage 2: Fine-grained text-line localization via the PP-OCRv6 manga detector.

use image::DynamicImage;
use image::RgbImage;
use image::imageops::FilterType;
use manga_core::BubbleKind;
use manga_core::BubbleRegion;
use manga_core::Point;
use manga_core::Rect;
use manga_core::TextLine;
use manga_core::TextOrientation;
use ndarray::Array4;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

use crate::BubbleMask;
use crate::PageMaskSet;
use crate::VisionError;
use crate::runtime::ModelPaths;
use crate::runtime::build_session;

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const DET_MAX_SIDE: u32 = 1536;
const DET_MAX_PIXELS: u64 = 1_500_000;

struct DetMap {
    prob: Vec<f32>,
    stride: usize,
    det_w: u32,
    det_h: u32,
    scale_x: f32,
    scale_y: f32,
}

/// Locates precise text lines in detected regions and filters furigana.
pub fn locate_text_lines(
    env: &Environment,
    models: &ModelPaths,
    image: &DynamicImage,
    regions: &mut [BubbleRegion],
    masks: &PageMaskSet,
    det_thresh: f32,
    furigana_ratio: f32,
) -> Result<(), VisionError> {
    let mut session = build_session(env, &models.ppocr_det)?;
    locate_text_lines_with_session(&mut session, image, regions, masks, det_thresh, furigana_ratio)
}

/// Runs Stage 2 text-line location using a preloaded PP-OCRv6 manga detector.
pub fn locate_text_lines_with_session(
    session: &mut Session,
    image: &DynamicImage,
    regions: &mut [BubbleRegion],
    masks: &PageMaskSet,
    det_thresh: f32,
    furigana_ratio: f32,
) -> Result<(), VisionError> {
    if regions.is_empty() {
        return Ok(());
    }
    let rgb = image.to_rgb8();
    let (img_w, img_h) = rgb.dimensions();
    if img_w == 0 || img_h == 0 {
        return Ok(());
    }

    // Extreme webtoon strips shrink too far on a single pass, so only use full-page det when scale >= 0.28.
    let (fit_w, _) = crate::fit_dimensions(img_w, img_h, DET_MAX_SIDE, DET_MAX_PIXELS);
    let full_det = if (fit_w as f32 / img_w as f32) >= 0.28 {
        Some(run_det_on_roi(session, &rgb, 0, 0, img_w, img_h)?)
    } else {
        None
    };
    let page_scale = (img_w.min(img_h) as f32 / 850.0).clamp(1.0, 4.0);
    let mut next_line_id = 0usize;

    for region in regions.iter_mut() {
        let (crop_x, crop_y, crop_w, crop_h) = region_crop_bounds(&rgb, region);
        let bubble_mask = masks.bubble_masks.get(&region.id);
        let mut lines = if let Some(ref det) = full_det {
            let dx0 = ((crop_x as f32 * det.scale_x).floor() as u32)
                .min(det.det_w.saturating_sub(1));
            let dy0 = ((crop_y as f32 * det.scale_y).floor() as u32)
                .min(det.det_h.saturating_sub(1));
            let dx1 = (((crop_x + crop_w) as f32 * det.scale_x).ceil() as u32)
                .min(det.det_w)
                .max(dx0 + 1);
            let dy1 = (((crop_y + crop_h) as f32 * det.scale_y).ceil() as u32)
                .min(det.det_h)
                .max(dy0 + 1);
            let min_area = (25.0 * det.scale_x * det.scale_y).round().clamp(4.0, 25.0) as u32;
            let raw_boxes = extract_connected_boxes_roi(
                det,
                dx0,
                dy0,
                dx1 - dx0,
                dy1 - dy0,
                det_thresh,
                min_area,
            );
            build_text_lines(
                &raw_boxes,
                region,
                bubble_mask,
                0,
                0,
                dx0,
                dy0,
                det.scale_x,
                det.scale_y,
                img_w,
                img_h,
                &mut next_line_id,
            )
        } else {
            Vec::new()
        };

        // Run local high-resolution crop detection if full-page detection was skipped or found nothing.
        if lines.is_empty() && (full_det.is_none() || crop_w < img_w || crop_h < img_h) {
            let crop_det = run_det_on_roi(session, &rgb, crop_x, crop_y, crop_w, crop_h)?;
            let min_area = (25.0 * crop_det.scale_x * crop_det.scale_y)
                .round()
                .clamp(4.0, 25.0) as u32;
            let raw_boxes = extract_connected_boxes_roi(
                &crop_det,
                0,
                0,
                crop_det.det_w,
                crop_det.det_h,
                det_thresh,
                min_area,
            );
            lines = build_text_lines(
                &raw_boxes,
                region,
                bubble_mask,
                crop_x,
                crop_y,
                0,
                0,
                crop_det.scale_x,
                crop_det.scale_y,
                img_w,
                img_h,
                &mut next_line_id,
            );
        }

        if lines.is_empty() {
            let orientation = if region.bbox.height > region.bbox.width * 1.35 {
                TextOrientation::Vertical
            } else {
                TextOrientation::Horizontal
            };
            lines.push(TextLine {
                id: next_line_id,
                polygon: region.contour.clone(),
                bbox: region.bbox,
                orientation,
                is_furigana: false,
                text_ja: String::new(),
                confidence: 0.0,
            });
            next_line_id += 1;
        }

        mark_furigana_and_sort(&mut lines, furigana_ratio, page_scale);
        region.lines = lines;
    }

    Ok(())
}

fn region_crop_bounds(rgb: &RgbImage, region: &BubbleRegion) -> (u32, u32, u32, u32) {
    let (img_w, img_h) = rgb.dimensions();
    let pad = if region.kind == BubbleKind::Speech { 6 } else { 14 };
    let crop_x = (region.bbox.x.floor() as i32 - pad).max(0) as u32;
    let crop_y = (region.bbox.y.floor() as i32 - pad).max(0) as u32;
    let crop_r = (region.bbox.right().ceil() as i32 + pad).min(img_w as i32) as u32;
    let crop_b = (region.bbox.bottom().ceil() as i32 + pad).min(img_h as i32) as u32;
    let crop_w = crop_r.saturating_sub(crop_x).max(8).min(img_w - crop_x);
    let crop_h = crop_b.saturating_sub(crop_y).max(8).min(img_h - crop_y);
    (crop_x, crop_y, crop_w, crop_h)
}

fn run_det_on_roi(
    session: &mut Session,
    rgb: &RgbImage,
    crop_x: u32,
    crop_y: u32,
    crop_w: u32,
    crop_h: u32,
) -> Result<DetMap, VisionError> {
    let (det_w, det_h) = crate::fit_dimensions(crop_w, crop_h, DET_MAX_SIDE, DET_MAX_PIXELS);
    let pad_w = det_w.div_ceil(32).max(1) * 32;
    let pad_h = det_h.div_ceil(32).max(1) * 32;
    let mut input = Array4::<f32>::zeros((1, 3, pad_h as usize, pad_w as usize));
    fill_imagenet_white(&mut input);
    if det_w == crop_w && det_h == crop_h {
        copy_crop_bgr_imagenet(rgb, crop_x, crop_y, crop_w, crop_h, &mut input);
    } else {
        let sub = image::imageops::crop_imm(rgb, crop_x, crop_y, crop_w, crop_h).to_image();
        let resized = image::imageops::resize(&sub, det_w, det_h, FilterType::Triangle);
        copy_crop_bgr_imagenet(&resized, 0, 0, det_w, det_h, &mut input);
    }

    let tensor = Tensor::from_array(input)?;
    let outputs = session.run(ort::inputs!["x" => tensor])?;
    let prob = outputs["fetch_name_0"].try_extract_array::<f32>()?;
    let shape = prob.shape();
    let out_h = shape.get(2).copied().unwrap_or(0);
    let out_w = shape.get(3).copied().unwrap_or(0);
    if out_h < det_h as usize || out_w < det_w as usize {
        return Err(VisionError::Shape(format!(
            "PP-OCRv6 manga det output shape mismatch: {shape:?}"
        )));
    }
    let flat = match prob.as_slice() {
        Some(slice) => slice.to_vec(),
        None => prob.iter().copied().collect(),
    };
    Ok(DetMap {
        prob: flat,
        stride: out_w,
        det_w,
        det_h,
        scale_x: det_w as f32 / crop_w as f32,
        scale_y: det_h as f32 / crop_h as f32,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_text_lines(
    raw_boxes: &[(u32, u32, u32, u32)],
    region: &BubbleRegion,
    bubble_mask: Option<&BubbleMask>,
    img_origin_x: u32,
    img_origin_y: u32,
    det_origin_x: u32,
    det_origin_y: u32,
    scale_x: f32,
    scale_y: f32,
    img_w: u32,
    img_h: u32,
    next_line_id: &mut usize,
) -> Vec<TextLine> {
    let mut lines = Vec::new();
    for &(bx, by, bw, bh) in raw_boxes {
        let map_x = img_origin_x as f32 + (det_origin_x + bx) as f32 / scale_x;
        let map_y = img_origin_y as f32 + (det_origin_y + by) as f32 / scale_y;
        let map_w = bw as f32 / scale_x;
        let map_h = bh as f32 / scale_y;
        let is_vertical_raw = map_h > map_w * 1.35;
        let (expand_x, expand_y) = if is_vertical_raw {
            ((map_w * 0.14).clamp(4.0, 14.0), (map_h * 0.08).clamp(4.0, 14.0))
        } else {
            ((map_w * 0.08).clamp(4.0, 14.0), (map_h * 0.18).clamp(5.0, 16.0))
        };
        let gx = (map_x - expand_x).max(0.0);
        let gy = (map_y - expand_y).max(0.0);
        let gr = (map_x + map_w + expand_x).min(img_w as f32);
        let gb = (map_y + map_h + expand_y).min(img_h as f32);
        let rect = Rect::new(gx, gy, gr - gx, gb - gy);

        if rect.width < 6.0 || rect.height < 6.0 {
            continue;
        }
        if region.kind == BubbleKind::Speech
            && let Some(mask) = bubble_mask
        {
            let cx = (rect.center_x() as u32).min(img_w.saturating_sub(1));
            let cy = (rect.center_y() as u32).min(img_h.saturating_sub(1));
            if !mask.contains(cx, cy) {
                continue;
            }
        }

        let orientation = if rect.height > rect.width * 1.35 {
            TextOrientation::Vertical
        } else {
            TextOrientation::Horizontal
        };

        let polygon = vec![
            Point { x: rect.x, y: rect.y },
            Point { x: rect.right(), y: rect.y },
            Point { x: rect.right(), y: rect.bottom() },
            Point { x: rect.x, y: rect.bottom() },
        ];

        lines.push(TextLine {
            id: *next_line_id,
            polygon,
            bbox: rect,
            orientation,
            is_furigana: false,
            text_ja: String::new(),
            confidence: 0.0,
        });
        *next_line_id += 1;
    }
    lines
}

fn fill_imagenet_white(tensor: &mut Array4<f32>) {
    // The manga model normalizes BGR channels in the order used by its reference implementation.
    let white_bgr = [
        (1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0],
        (1.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1],
        (1.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2],
    ];
    let plane_len = tensor.shape()[2] * tensor.shape()[3];
    if let Some(raw) = tensor.as_slice_mut() {
        for (c, &val) in white_bgr.iter().enumerate() {
            raw[c * plane_len..(c + 1) * plane_len].fill(val);
        }
    }
}

fn copy_crop_bgr_imagenet(
    rgb: &RgbImage,
    crop_x: u32,
    crop_y: u32,
    crop_w: u32,
    crop_h: u32,
    tensor: &mut Array4<f32>,
) {
    let img_stride = rgb.width() as usize * 3;
    let src_raw = rgb.as_raw();
    let dst_w = tensor.shape()[3];
    let plane_len = tensor.shape()[2] * dst_w;
    let inv255 = 1.0f32 / 255.0;
    let (m0, m1, m2) = (IMAGENET_MEAN[0], IMAGENET_MEAN[1], IMAGENET_MEAN[2]);
    let (s0, s1, s2) = (1.0 / IMAGENET_STD[0], 1.0 / IMAGENET_STD[1], 1.0 / IMAGENET_STD[2]);

    if let Some(dst) = tensor.as_slice_mut() {
        let (p0, rest) = dst.split_at_mut(plane_len);
        let (p1, p2) = rest.split_at_mut(plane_len);
        let cx = crop_x as usize;
        let cy = crop_y as usize;
        let cw = crop_w as usize;
        for ly in 0..crop_h as usize {
            let src_row = &src_raw[(cy + ly) * img_stride + cx * 3..];
            let dst_off = ly * dst_w;
            for lx in 0..cw {
                let s = lx * 3;
                let r = f32::from(src_row[s]) * inv255;
                let g = f32::from(src_row[s + 1]) * inv255;
                let b = f32::from(src_row[s + 2]) * inv255;
                p0[dst_off + lx] = (b - m0) * s0;
                p1[dst_off + lx] = (g - m1) * s1;
                p2[dst_off + lx] = (r - m2) * s2;
            }
        }
    }
}

fn extract_connected_boxes_roi(
    det: &DetMap,
    origin_x: u32,
    origin_y: u32,
    w: u32,
    h: u32,
    threshold: f32,
    min_area: u32,
) -> Vec<(u32, u32, u32, u32)> {
    let prob = &det.prob;
    let stride = det.stride;
    let total = (w * h) as usize;
    let mut visited = vec![0u8; total];
    let mut boxes = Vec::new();
    let mut stack = Vec::new();
    let ox = origin_x as usize;
    let oy = origin_y as usize;
    let wi = w as usize;
    let hi = h as usize;

    for sy in 0..hi {
        let row_prob = &prob[(oy + sy) * stride + ox..(oy + sy) * stride + ox + wi];
        for (sx, &p) in row_prob.iter().enumerate() {
            let idx = sy * wi + sx;
            if visited[idx] != 0 || p <= threshold {
                continue;
            }
            visited[idx] = 1;
            stack.push((sx, sy));
            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;
            let mut area = 0u32;

            while let Some((cx, cy)) = stack.pop() {
                area += 1;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);

                let neighbors = [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ];
                for (nx, ny) in neighbors {
                    if nx >= wi || ny >= hi {
                        continue;
                    }
                    let n_idx = ny * wi + nx;
                    if visited[n_idx] == 0 && prob[(oy + ny) * stride + (ox + nx)] > threshold {
                        visited[n_idx] = 1;
                        stack.push((nx, ny));
                    }
                }
            }

            if area >= min_area {
                boxes.push((
                    min_x as u32,
                    min_y as u32,
                    (max_x - min_x + 1) as u32,
                    (max_y - min_y + 1) as u32,
                ));
            }
        }
    }

    boxes
}

/// Filters thin furigana columns adjacent to main kanji columns and sorts lines in reading order.
fn mark_furigana_and_sort(lines: &mut [TextLine], furigana_ratio: f32, page_scale: f32) {
    if lines.len() > 1 {
        let vertical_count = lines
            .iter()
            .filter(|l| l.orientation == TextOrientation::Vertical)
            .count();
        if vertical_count * 2 >= lines.len() {
            let max_width = lines
                .iter()
                .map(|l| l.bbox.width)
                .fold(0.0f32, f32::max);
            let snapshot: Vec<Rect> = lines.iter().map(|l| l.bbox).collect();
            for (idx, line) in lines.iter_mut().enumerate() {
                if line.bbox.width < max_width * furigana_ratio
                    && line.bbox.width < 18.0 * page_scale
                {
                    let has_main_left_neighbor = snapshot.iter().enumerate().any(|(j, other)| {
                        j != idx
                            && other.width >= max_width * 0.72
                            && other.center_x() < line.bbox.center_x()
                            && (line.bbox.x - other.right()).abs() < max_width * 1.1
                            && vertical_overlap(&line.bbox, other) > 0.45
                    });
                    if has_main_left_neighbor {
                        line.is_furigana = true;
                    }
                }
            }
        }
    }

    let is_vertical = lines
        .iter()
        .filter(|l| !l.is_furigana)
        .filter(|l| l.orientation == TextOrientation::Vertical)
        .count()
        * 2
        >= lines.iter().filter(|l| !l.is_furigana).count().max(1);

    if is_vertical {
        lines.sort_by(|a, b| b.bbox.center_x().total_cmp(&a.bbox.center_x()));
    } else {
        lines.sort_by(|a, b| a.bbox.center_y().total_cmp(&b.bbox.center_y()));
    }
}

fn vertical_overlap(a: &Rect, b: &Rect) -> f32 {
    let top = a.y.max(b.y);
    let bottom = a.bottom().min(b.bottom());
    if bottom <= top || a.height <= 0.0 {
        return 0.0;
    }
    (bottom - top) / a.height
}
