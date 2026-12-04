//! Stage 2: Fine-grained text-line localization via the PP-OCRv6 medium detector.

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

struct DetComponent {
    boundary: Vec<Point>,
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
    locate_text_lines_with_session(
        &mut session,
        image,
        regions,
        masks,
        det_thresh,
        furigana_ratio,
    )
}

/// Runs Stage 2 text-line location using a preloaded PP-OCRv6 medium detector.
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
            let dx0 =
                ((crop_x as f32 * det.scale_x).floor() as u32).min(det.det_w.saturating_sub(1));
            let dy0 =
                ((crop_y as f32 * det.scale_y).floor() as u32).min(det.det_h.saturating_sub(1));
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
                angle_degrees: None,
                is_furigana: false,
                text_ja: String::new(),
                confidence: 0.0,
            });
            next_line_id += 1;
        }

        mark_furigana_and_sort(&mut lines, furigana_ratio, page_scale);
        extend_speech_lines_over_vertical_strokes(&rgb, region.kind, bubble_mask, &mut lines);
        region.lines = lines;
    }

    Ok(())
}

fn region_crop_bounds(rgb: &RgbImage, region: &BubbleRegion) -> (u32, u32, u32, u32) {
    let (img_w, img_h) = rgb.dimensions();
    let pad = if region.kind == BubbleKind::Speech {
        6
    } else {
        14
    };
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
            "PP-OCRv6 medium det output shape mismatch: {shape:?}"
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
    raw_boxes: &[DetComponent],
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
    for component in raw_boxes {
        let points: Vec<Point> = component
            .boundary
            .iter()
            .map(|point| Point {
                x: img_origin_x as f32 + (det_origin_x as f32 + point.x) / scale_x,
                y: img_origin_y as f32 + (det_origin_y as f32 + point.y) / scale_y,
            })
            .collect();
        let Some((mut polygon, long_angle, aspect)) = minimum_area_box(points) else {
            continue;
        };
        // DB outputs shrunk text regions. Expand along the fitted axes, preserving the skew.
        let center = Point {
            x: polygon.iter().map(|p| p.x).sum::<f32>() / 4.0,
            y: polygon.iter().map(|p| p.y).sum::<f32>() / 4.0,
        };
        let edge_x = (polygon[1].x - polygon[0].x, polygon[1].y - polygon[0].y);
        let edge_y = (polygon[3].x - polygon[0].x, polygon[3].y - polygon[0].y);
        let len_x = edge_x.0.hypot(edge_x.1).max(0.001);
        let len_y = edge_y.0.hypot(edge_y.1).max(0.001);
        let pad_x = (len_x * 0.14).clamp(4.0, 14.0);
        let pad_y = (len_y * 0.14).clamp(4.0, 14.0);
        for point in &mut polygon {
            let dx = point.x - center.x;
            let dy = point.y - center.y;
            let along_x = dx * edge_x.0 / len_x + dy * edge_x.1 / len_x;
            let along_y = dx * edge_y.0 / len_y + dy * edge_y.1 / len_y;
            point.x = (point.x
                + along_x.signum() * pad_x * edge_x.0 / len_x
                + along_y.signum() * pad_y * edge_y.0 / len_y)
                .clamp(0.0, img_w as f32);
            point.y = (point.y
                + along_x.signum() * pad_x * edge_x.1 / len_x
                + along_y.signum() * pad_y * edge_y.1 / len_y)
                .clamp(0.0, img_h as f32);
        }
        let left = polygon.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
        let top = polygon.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
        let right = polygon
            .iter()
            .map(|p| p.x)
            .fold(f32::NEG_INFINITY, f32::max);
        let bottom = polygon
            .iter()
            .map(|p| p.y)
            .fold(f32::NEG_INFINITY, f32::max);
        let rect = Rect::new(left, top, right - left, bottom - top);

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

        let degrees = long_angle.to_degrees().rem_euclid(180.0);
        let orientation = if (aspect < 1.35 && rect.height > rect.width * 1.35)
            || (aspect >= 1.35 && (45.0..135.0).contains(&degrees))
        {
            TextOrientation::Vertical
        } else {
            TextOrientation::Horizontal
        };
        let angle_degrees = if aspect >= 1.35 {
            let axis = if orientation == TextOrientation::Vertical {
                90.0
            } else {
                0.0
            };
            Some((degrees - axis + 90.0).rem_euclid(180.0) - 90.0)
        } else {
            None
        };

        lines.push(TextLine {
            id: *next_line_id,
            polygon,
            bbox: rect,
            orientation,
            angle_degrees,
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
    let (s0, s1, s2) = (
        1.0 / IMAGENET_STD[0],
        1.0 / IMAGENET_STD[1],
        1.0 / IMAGENET_STD[2],
    );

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
) -> Vec<DetComponent> {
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
            let mut area = 0u32;
            let mut boundary = Vec::new();

            while let Some((cx, cy)) = stack.pop() {
                area += 1;

                let neighbors = [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ];
                let mut is_boundary = false;
                for (nx, ny) in neighbors {
                    if nx >= wi || ny >= hi {
                        is_boundary = true;
                        continue;
                    }
                    let n_idx = ny * wi + nx;
                    if prob[(oy + ny) * stride + (ox + nx)] <= threshold {
                        is_boundary = true;
                    }
                    if visited[n_idx] == 0 && prob[(oy + ny) * stride + (ox + nx)] > threshold {
                        visited[n_idx] = 1;
                        stack.push((nx, ny));
                    }
                }
                if is_boundary {
                    boundary.push(Point {
                        x: cx as f32,
                        y: cy as f32,
                    });
                }
            }

            if area >= min_area {
                boxes.push(DetComponent { boundary });
            }
        }
    }

    boxes
}

// Fit the minimum-area rectangle to the convex hull in image coordinates. Working after
// rescaling is important because the detector's horizontal and vertical scales can differ.
fn minimum_area_box(mut points: Vec<Point>) -> Option<(Vec<Point>, f32, f32)> {
    if points.len() < 3 {
        return None;
    }
    points.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    points.dedup_by(|a, b| a.x == b.x && a.y == b.y);
    if points.len() < 3 {
        return None;
    }
    fn cross(a: Point, b: Point, c: Point) -> f32 {
        (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
    }
    let mut hull: Vec<Point> = Vec::new();
    for &point in &points {
        while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], point) <= 0.0 {
            hull.pop();
        }
        hull.push(point);
    }
    let lower_len = hull.len();
    for &point in points.iter().rev().skip(1) {
        while hull.len() > lower_len
            && cross(hull[hull.len() - 2], hull[hull.len() - 1], point) <= 0.0
        {
            hull.pop();
        }
        hull.push(point);
    }
    hull.pop();
    if hull.len() < 3 {
        return None;
    }

    let mut best_area = f32::INFINITY;
    let mut best = None;
    for index in 0..hull.len() {
        let a = hull[index];
        let b = hull[(index + 1) % hull.len()];
        let length = (b.x - a.x).hypot(b.y - a.y);
        if length <= f32::EPSILON {
            continue;
        }
        let ux = (b.x - a.x) / length;
        let uy = (b.y - a.y) / length;
        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for point in &hull {
            let u = point.x * ux + point.y * uy;
            let v = -point.x * uy + point.y * ux;
            min_u = min_u.min(u);
            max_u = max_u.max(u);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let width = max_u - min_u;
        let height = max_v - min_v;
        let area = width * height;
        if area > f32::EPSILON && area < best_area {
            best_area = area;
            let corner = |u: f32, v: f32| Point {
                x: u * ux - v * uy,
                y: u * uy + v * ux,
            };
            let polygon = vec![
                corner(min_u, min_v),
                corner(max_u, min_v),
                corner(max_u, max_v),
                corner(min_u, max_v),
            ];
            let angle = uy.atan2(ux)
                + if height > width {
                    std::f32::consts::FRAC_PI_2
                } else {
                    0.0
                };
            best = Some((polygon, angle, width.max(height) / width.min(height)));
        }
    }
    best
}

/// Filters thin furigana columns adjacent to main kanji columns and sorts lines in reading order.
fn mark_furigana_and_sort(lines: &mut [TextLine], furigana_ratio: f32, page_scale: f32) {
    if lines.len() > 1 {
        let vertical_count = lines
            .iter()
            .filter(|l| l.orientation == TextOrientation::Vertical)
            .count();
        if vertical_count * 2 >= lines.len() {
            let max_width = lines.iter().map(|l| l.bbox.width).fold(0.0f32, f32::max);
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

/// Extends vertical speech-bubble text lines over thin vertical dashes (`ー`, `――`) missed by DB text detection.
fn extend_speech_lines_over_vertical_strokes(
    rgb: &RgbImage,
    kind: BubbleKind,
    bubble_mask: Option<&BubbleMask>,
    lines: &mut [TextLine],
) {
    if kind != BubbleKind::Speech || lines.is_empty() {
        return;
    }
    let Some(mask) = bubble_mask else {
        return;
    };
    let Some(bg_lum) = estimate_mask_median_luminance(rgb, mask) else {
        return;
    };

    let (img_w, img_h) = rgb.dimensions();
    let mask_top = mask.origin_y as i32;
    let mask_bottom = (mask.origin_y + mask.height) as i32;

    for line in lines.iter_mut() {
        if line.is_furigana || line.orientation != TextOrientation::Vertical {
            continue;
        }
        let cx = line.bbox.center_x();
        let half_w = (line.bbox.width * 0.42).clamp(6.0, 18.0);
        let px0 = (cx - half_w).floor().max(0.0) as u32;
        let px1 = (cx + half_w).ceil().min(img_w.saturating_sub(1) as f32) as u32;
        if px1 <= px0 {
            continue;
        }

        let gap_limit = (line.bbox.width * 1.8).clamp(24.0, 64.0) as i32;
        let max_scan = (line.bbox.height.max(line.bbox.width * 4.0)).clamp(90.0, 260.0) as i32;

        // Extend downward (e.g. "やめー", "対象ノ鬼号――").
        let start_down = (line.bbox.bottom().ceil() as i32).max(mask_top);
        let end_down = (start_down + max_scan)
            .min(mask_bottom - 2)
            .min(img_h as i32 - 1);
        let mut last_down: Option<i32> = None;
        let mut gap = 0i32;
        for py in start_down..=end_down {
            if !band_has_safe_mask_interior(mask, px0, px1, py as u32) {
                break;
            }
            if band_has_ink(rgb, bg_lum, px0, px1, py as u32) {
                last_down = Some(py);
                gap = 0;
            } else {
                gap += 1;
                if gap > gap_limit {
                    break;
                }
            }
        }

        // Extend upward (e.g. "ーーた").
        let start_up = (line.bbox.y.floor() as i32 - 1).min(mask_bottom - 1);
        let end_up = (start_up - max_scan).max(mask_top + 2).max(0);
        let mut last_up: Option<i32> = None;
        let mut gap_up = 0i32;
        let mut py = start_up;
        while py >= end_up {
            if !band_has_safe_mask_interior(mask, px0, px1, py as u32) {
                break;
            }
            if band_has_ink(rgb, bg_lum, px0, px1, py as u32) {
                last_up = Some(py);
                gap_up = 0;
            } else {
                gap_up += 1;
                if gap_up > gap_limit {
                    break;
                }
            }
            py -= 1;
        }

        if let Some(top_ink) = last_up {
            let new_top = (top_ink as f32 - 3.0).max(mask.origin_y as f32 + 2.0);
            if new_top < line.bbox.y {
                let bottom = line.bbox.bottom();
                line.bbox.y = new_top;
                line.bbox.height = (bottom - new_top).max(line.bbox.height);
            }
        }
        if let Some(bot_ink) = last_down {
            let new_bot = (bot_ink as f32 + 4.0).min((mask.origin_y + mask.height) as f32 - 2.0);
            if new_bot > line.bbox.bottom() {
                line.bbox.height = (new_bot - line.bbox.y).max(line.bbox.height);
            }
        }
    }
}

fn estimate_mask_median_luminance(rgb: &RgbImage, mask: &BubbleMask) -> Option<i16> {
    let step = ((mask.width * mask.height) / 512).max(1);
    let mut lums = Vec::with_capacity(512);
    let mut idx = 0u32;
    for ly in 0..mask.height {
        for lx in 0..mask.width {
            if mask.data[(ly * mask.width + lx) as usize] == 0 {
                continue;
            }
            idx += 1;
            if !idx.is_multiple_of(step) {
                continue;
            }
            let p = rgb.get_pixel(mask.origin_x + lx, mask.origin_y + ly);
            let lum =
                ((u16::from(p[0]) * 77 + u16::from(p[1]) * 150 + u16::from(p[2]) * 29) >> 8) as i16;
            lums.push(lum);
        }
    }
    if lums.len() < 8 {
        return None;
    }
    lums.sort_unstable();
    Some(lums[lums.len() / 2])
}

fn band_has_safe_mask_interior(mask: &BubbleMask, px0: u32, px1: u32, py: u32) -> bool {
    if py < 2 {
        return false;
    }
    let cx = (px0 + px1) / 2;
    let check_xs = [px0.max(2), cx.max(2), px1.max(2)];
    check_xs.iter().any(|&x| {
        mask.contains(x, py)
            && mask.contains(x.saturating_sub(2), py)
            && mask.contains(x + 2, py)
            && mask.contains(x, py - 2)
            && mask.contains(x, py + 2)
    })
}

fn band_has_ink(rgb: &RgbImage, bg_lum: i16, px0: u32, px1: u32, py: u32) -> bool {
    for px in px0..=px1 {
        let p = rgb.get_pixel(px, py);
        let lum =
            ((u16::from(p[0]) * 77 + u16::from(p[1]) * 150 + u16::from(p[2]) * 29) >> 8) as i16;
        if (lum - bg_lum).abs() >= 52 {
            return true;
        }
    }
    false
}
