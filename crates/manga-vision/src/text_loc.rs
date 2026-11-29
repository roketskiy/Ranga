//! Stage 2: Fine-grained text-line localization inside bubbles and free-text crops via PP-OCRv5 detector.

use image::DynamicImage;
use image::Rgb;
use image::RgbImage;
use manga_core::BubbleKind;
use manga_core::BubbleRegion;
use manga_core::Point;
use manga_core::Rect;
use manga_core::TextLine;
use manga_core::TextOrientation;
use ndarray::Array4;
use ort::environment::Environment;
use ort::value::Tensor;

use crate::PageMaskSet;
use crate::VisionError;
use crate::runtime::ModelPaths;
use crate::runtime::build_session;

/// Runs `ppocrv5-server-det` inside each detected region to locate precise text lines and filter furigana.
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

/// Runs Stage 2 text-line location using a preloaded PP-OCRv5 detector session.
pub fn locate_text_lines_with_session(
    session: &mut ort::session::Session,
    image: &DynamicImage,
    regions: &mut [BubbleRegion],
    masks: &PageMaskSet,
    det_thresh: f32,
    furigana_ratio: f32,
) -> Result<(), VisionError> {
    let rgb = image.to_rgb8();
    let (img_w, img_h) = rgb.dimensions();
    let mut next_line_id = 0usize;

    for region in regions.iter_mut() {
        let pad = if region.kind == BubbleKind::Speech { 6 } else { 14 };
        let crop_x = (region.bbox.x.floor() as i32 - pad).max(0) as u32;
        let crop_y = (region.bbox.y.floor() as i32 - pad).max(0) as u32;
        let crop_r = (region.bbox.right().ceil() as i32 + pad).min(img_w as i32) as u32;
        let crop_b = (region.bbox.bottom().ceil() as i32 + pad).min(img_h as i32) as u32;
        let crop_w = crop_r.saturating_sub(crop_x).max(8);
        let crop_h = crop_b.saturating_sub(crop_y).max(8);

        let pad_w = crop_w.div_ceil(32).max(1) * 32;
        let pad_h = crop_h.div_ceil(32).max(1) * 32;

        let mut input = Array4::<f32>::zeros((1, 3, pad_h as usize, pad_w as usize));
        // Fill padded canvas with white normalized ImageNet values so borders do not trigger false text edges.
        fill_imagenet_white(&mut input);
        copy_crop_bgr_imagenet(&rgb, crop_x, crop_y, crop_w, crop_h, &mut input);

        let tensor = Tensor::from_array(input)?;
        let outputs = session.run(ort::inputs!["x" => tensor])?;
        let prob = outputs["fetch_name_0"].try_extract_array::<f32>()?;

        let raw_boxes = extract_connected_boxes(
            |lx, ly| prob[[0, 0, ly as usize, lx as usize]],
            crop_w,
            crop_h,
            det_thresh,
        );

        let bubble_mask = masks.bubble_masks.get(&region.id);
        let mut lines: Vec<TextLine> = Vec::new();

        for (bx, by, bw, bh) in raw_boxes {
            let expand_x = (bw as f32 * 0.14).clamp(3.0, 8.0);
            let expand_y = (bh as f32 * 0.08).clamp(3.0, 8.0);
            let gx = ((crop_x + bx) as f32 - expand_x).max(0.0);
            let gy = ((crop_y + by) as f32 - expand_y).max(0.0);
            let gr = ((crop_x + bx + bw) as f32 + expand_x).min(img_w as f32);
            let gb = ((crop_y + by + bh) as f32 + expand_y).min(img_h as f32);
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
                id: next_line_id,
                polygon,
                bbox: rect,
                orientation,
                is_furigana: false,
                text_ja: String::new(),
                confidence: 0.0,
            });
            next_line_id += 1;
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

        mark_furigana_and_sort(&mut lines, furigana_ratio);
        region.lines = lines;
    }

    Ok(())
}

fn fill_imagenet_white(tensor: &mut Array4<f32>) {
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    // BGR channel order matches PaddleOCR DetResizeForTest/NormalizeImage.
    let white_bgr = [
        (1.0 - MEAN[2]) / STD[2],
        (1.0 - MEAN[1]) / STD[1],
        (1.0 - MEAN[0]) / STD[0],
    ];
    for (c, &val) in white_bgr.iter().enumerate() {
        let shape = tensor.raw_dim();
        for y in 0..shape[2] {
            for x in 0..shape[3] {
                tensor[[0, c, y, x]] = val;
            }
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
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];

    for ly in 0..crop_h {
        for lx in 0..crop_w {
            let Rgb([r, g, b]) = *rgb.get_pixel(crop_x + lx, crop_y + ly);
            tensor[[0, 0, ly as usize, lx as usize]] = (f32::from(b) / 255.0 - MEAN[2]) / STD[2];
            tensor[[0, 1, ly as usize, lx as usize]] = (f32::from(g) / 255.0 - MEAN[1]) / STD[1];
            tensor[[0, 2, ly as usize, lx as usize]] = (f32::from(r) / 255.0 - MEAN[0]) / STD[0];
        }
    }
}

fn extract_connected_boxes<F>(prob_at: F, w: u32, h: u32, threshold: f32) -> Vec<(u32, u32, u32, u32)>
where
    F: Fn(u32, u32) -> f32,
{
    let total = (w * h) as usize;
    let mut visited = vec![false; total];
    let mut boxes = Vec::new();
    let mut stack = Vec::new();

    for sy in 0..h {
        for sx in 0..w {
            let idx = (sy * w + sx) as usize;
            if visited[idx] || prob_at(sx, sy) <= threshold {
                continue;
            }
            visited[idx] = true;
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
                    if nx >= w || ny >= h {
                        continue;
                    }
                    let n_idx = (ny * w + nx) as usize;
                    if !visited[n_idx] && prob_at(nx, ny) > threshold {
                        visited[n_idx] = true;
                        stack.push((nx, ny));
                    }
                }
            }

            if area >= 25 {
                boxes.push((min_x, min_y, max_x - min_x + 1, max_y - min_y + 1));
            }
        }
    }

    boxes
}

/// Filters thin furigana columns adjacent to main kanji columns and sorts lines in reading order.
fn mark_furigana_and_sort(lines: &mut [TextLine], furigana_ratio: f32) {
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
                if line.bbox.width < max_width * furigana_ratio && line.bbox.width < 18.0 {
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
