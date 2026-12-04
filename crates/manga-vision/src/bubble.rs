//! Stage 1: Dedicated speech-bubble detection, instance segmentation, safe-box solving, and reading-order sorting.

use std::collections::HashMap;

use image::DynamicImage;
use image::RgbImage;
use image::imageops::FilterType;
use manga_core::BubbleKind;
use manga_core::BubbleRegion;
use manga_core::InpaintMode;
use manga_core::Point;
use manga_core::Rect;
use ndarray::Array2;
use ndarray::Array4;
use ort::environment::Environment;
use ort::value::Tensor;

use crate::PageMaskSet;
use crate::VisionError;
use crate::runtime::ModelPaths;
use crate::runtime::build_session;

/// Cropped binary mask aligned to a `BubbleRegion::bbox`.
#[derive(Clone, Debug)]
pub struct BubbleMask {
    pub origin_x: u32,
    pub origin_y: u32,
    pub width: u32,
    pub height: u32,
    /// Row-major `0` or `1` foreground values indicating bubble interior.
    pub data: Vec<u8>,
}

impl BubbleMask {
    /// Samples whether image coordinate `(px, py)` falls inside the segmented bubble interior.
    #[must_use]
    pub fn contains(&self, px: u32, py: u32) -> bool {
        if px < self.origin_x || py < self.origin_y {
            return false;
        }
        let lx = px - self.origin_x;
        let ly = py - self.origin_y;
        if lx >= self.width || ly >= self.height {
            return false;
        }
        self.data[(ly * self.width + lx) as usize] != 0
    }
}

#[derive(Clone, Debug)]
struct RawDet {
    label: i64,
    score: f32,
    bbox: Rect,
}

#[derive(Clone, Debug)]
struct SegInstance {
    bbox: Rect,
    mask: BubbleMask,
}

/// Preloaded sessions for Stage 1 bubble detection and optional segmentation.
pub struct BubbleSessions {
    pub det: ort::session::Session,
    pub seg: Option<ort::session::Session>,
}

impl BubbleSessions {
    /// Loads Stage 1 ONNX sessions once for batch reuse.
    pub fn load(
        env: &Environment,
        models: &ModelPaths,
        use_yolo_seg: bool,
    ) -> Result<Self, VisionError> {
        let det = build_session(env, &models.bubble_det)?;
        let seg = if use_yolo_seg && models.bubble_seg.is_file() {
            Some(build_session(env, &models.bubble_seg)?)
        } else {
            None
        };
        Ok(Self { det, seg })
    }
}

/// Runs RT-DETR bubble/text detection and optional YOLO11-seg bubble mask segmentation on `image`.
pub fn detect_and_segment_bubbles(
    env: &Environment,
    models: &ModelPaths,
    image: &DynamicImage,
    use_yolo_seg: bool,
    score_thresh: f32,
) -> Result<(Vec<BubbleRegion>, PageMaskSet), VisionError> {
    let mut sessions = BubbleSessions::load(env, models, use_yolo_seg)?;
    detect_and_segment_with_sessions(&mut sessions, image, score_thresh)
}

/// Runs Stage 1 bubble detection and segmentation using preloaded ONNX sessions.
pub fn detect_and_segment_with_sessions(
    sessions: &mut BubbleSessions,
    image: &DynamicImage,
    score_thresh: f32,
) -> Result<(Vec<BubbleRegion>, PageMaskSet), VisionError> {
    let rgb = image.to_rgb8();
    let (img_w, img_h) = rgb.dimensions();

    let dets = run_rtdetr_detector(&mut sessions.det, &rgb, score_thresh)?;
    let bubble_dets: Vec<RawDet> = nms_dets(
        dets.iter().filter(|d| d.label == 0).cloned().collect(),
        0.55,
    );
    let free_text_dets: Vec<RawDet> = nms_dets(
        dets.iter().filter(|d| d.label == 2).cloned().collect(),
        0.55,
    );
    let text_bubble_dets: Vec<RawDet> = nms_dets(
        dets.iter().filter(|d| d.label == 1).cloned().collect(),
        0.55,
    );

    let seg_instances = if let Some(seg_session) = sessions.seg.as_mut() {
        run_yolo_bubble_seg(seg_session, &rgb, score_thresh.max(0.35))?
    } else {
        Vec::new()
    };

    let mut regions: Vec<BubbleRegion> = Vec::new();
    let mut masks = HashMap::new();
    let mut next_id = 0usize;

    for det in &bubble_dets {
        let matched_seg = best_matching_seg(&det.bbox, &seg_instances);
        let id = next_id;
        next_id += 1;

        let mask = if let Some(seg) = matched_seg {
            let eroded = erode_mask(&seg.mask, 3);
            match clip_mask_to_rect(&eroded, &det.bbox) {
                Some(clipped) => clipped,
                None => erode_mask(&build_rect_mask(&det.bbox, img_w, img_h), 3),
            }
        } else {
            erode_mask(&build_rect_mask(&det.bbox, img_w, img_h), 3)
        };
        let contour = extract_contour(&mask, 24);

        let safe_rect = compute_safe_rect(&mask, &det.bbox);
        let inpaint_mode = classify_bubble_inpaint(&rgb, &mask);
        masks.insert(id, mask);

        regions.push(BubbleRegion {
            id,
            reading_order: id,
            kind: BubbleKind::Speech,
            bbox: det.bbox,
            contour,
            safe_rect,
            inpaint_mode,
            ..BubbleRegion::default()
        });
    }

    // Add any YOLO-detected bubbles that RT-DETR missed.
    for seg in &seg_instances {
        let covered_sum: f32 = regions
            .iter()
            .map(|r| r.bbox.intersection_area(&seg.bbox))
            .sum();
        let already_covered = regions
            .iter()
            .any(|r| iou(&r.bbox, &seg.bbox) > 0.35 || r.bbox.contains_center_of(&seg.bbox))
            || covered_sum > seg.bbox.area() * 0.45;
        if !already_covered {
            let id = next_id;
            next_id += 1;
            let eroded = erode_mask(&seg.mask, 3);
            let contour = extract_contour(&eroded, 24);
            let safe_rect = compute_safe_rect(&eroded, &seg.bbox);
            let inpaint_mode = classify_bubble_inpaint(&rgb, &eroded);
            masks.insert(id, eroded);
            regions.push(BubbleRegion {
                id,
                reading_order: id,
                kind: BubbleKind::Speech,
                bbox: seg.bbox,
                contour,
                safe_rect,
                inpaint_mode,
                ..BubbleRegion::default()
            });
        }
    }

    // Add any text_bubble detections that fell outside detected bubble regions.
    for tb in &text_bubble_dets {
        let inside_bubble = regions.iter().any(|r| {
            r.bbox.contains_center_of(&tb.bbox)
                || r.bbox.intersection_area(&tb.bbox) > tb.bbox.area() * 0.4
        });
        if !inside_bubble {
            let id = next_id;
            next_id += 1;
            let mask = erode_mask(&build_rect_mask(&tb.bbox, img_w, img_h), 3);
            let safe_rect = compute_safe_rect(&mask, &tb.bbox);
            let inpaint_mode = classify_bubble_inpaint(&rgb, &mask);
            masks.insert(id, mask);
            regions.push(BubbleRegion {
                id,
                reading_order: id,
                kind: BubbleKind::Speech,
                bbox: tb.bbox,
                contour: rect_to_contour(&tb.bbox),
                safe_rect,
                inpaint_mode,
                ..BubbleRegion::default()
            });
        }
    }

    // Add free-text regions (SFX / captions outside speech bubbles).
    for ft in &free_text_dets {
        let inside_bubble = regions.iter().any(|r| {
            r.bbox.contains_center_of(&ft.bbox)
                || r.bbox.intersection_area(&ft.bbox) > ft.bbox.area() * 0.5
        });
        if inside_bubble {
            continue;
        }
        let id = next_id;
        next_id += 1;
        let mask = build_rect_mask(&ft.bbox, img_w, img_h);
        masks.insert(id, mask);
        regions.push(BubbleRegion {
            id,
            reading_order: id,
            kind: BubbleKind::FreeText,
            bbox: ft.bbox,
            contour: rect_to_contour(&ft.bbox),
            safe_rect: ft.bbox,
            inpaint_mode: InpaintMode::LamaInpaint,
            ..BubbleRegion::default()
        });
    }

    sort_manga_reading_order(&mut regions);
    for (order, region) in regions.iter_mut().enumerate() {
        region.reading_order = order;
    }

    Ok((
        regions,
        PageMaskSet {
            bubble_masks: masks,
        },
    ))
}

fn run_rtdetr_detector(
    session: &mut ort::session::Session,
    rgb: &RgbImage,
    score_thresh: f32,
) -> Result<Vec<RawDet>, VisionError> {
    let (img_w, img_h) = rgb.dimensions();
    let resized = image::imageops::resize(rgb, 640, 640, FilterType::Triangle);

    let mut input_tensor = Array4::<f32>::zeros((1, 3, 640, 640));
    let plane_len = 640 * 640;
    let inv255 = 1.0f32 / 255.0;
    if let Some(dst) = input_tensor.as_slice_mut() {
        let (p0, rest) = dst.split_at_mut(plane_len);
        let (p1, p2) = rest.split_at_mut(plane_len);
        let raw = resized.as_raw();
        for (i, &[r, g, b]) in raw.as_chunks::<3>().0.iter().enumerate() {
            p0[i] = f32::from(r) * inv255;
            p1[i] = f32::from(g) * inv255;
            p2[i] = f32::from(b) * inv255;
        }
    }
    let orig_sizes =
        Array2::<i64>::from_shape_vec((1, 2), vec![i64::from(img_w), i64::from(img_h)])
            .map_err(|err| VisionError::Shape(err.to_string()))?;

    let img_val = Tensor::from_array(input_tensor)?;
    let size_val = Tensor::from_array(orig_sizes)?;
    let outputs =
        session.run(ort::inputs!["images" => img_val, "orig_target_sizes" => size_val])?;

    let labels = outputs["labels"].try_extract_array::<i64>()?;
    let boxes = outputs["boxes"].try_extract_array::<f32>()?;
    let scores = outputs["scores"].try_extract_array::<f32>()?;

    let count = scores.shape().get(1).copied().unwrap_or(0);
    let mut out = Vec::new();
    for i in 0..count {
        let score = scores[[0, i]];
        if score < score_thresh {
            continue;
        }
        let label = labels[[0, i]];
        let x0 = boxes[[0, i, 0]].clamp(0.0, img_w as f32);
        let y0 = boxes[[0, i, 1]].clamp(0.0, img_h as f32);
        let x1 = boxes[[0, i, 2]].clamp(0.0, img_w as f32);
        let y1 = boxes[[0, i, 3]].clamp(0.0, img_h as f32);
        if x1 - x0 < 8.0 || y1 - y0 < 8.0 {
            continue;
        }
        out.push(RawDet {
            label,
            score,
            bbox: Rect::new(x0, y0, x1 - x0, y1 - y0),
        });
    }
    Ok(out)
}

fn run_yolo_bubble_seg(
    session: &mut ort::session::Session,
    rgb: &RgbImage,
    score_thresh: f32,
) -> Result<Vec<SegInstance>, VisionError> {
    const INPUT_SIDE: u32 = 1600;
    const PROTO_SIDE: u32 = 400;
    const NUM_ANCHORS: usize = 52_500;

    let (img_w, img_h) = rgb.dimensions();
    let scale = (INPUT_SIDE as f32 / img_w as f32).min(INPUT_SIDE as f32 / img_h as f32);
    let new_w = ((img_w as f32 * scale).round() as u32).max(1);
    let new_h = ((img_h as f32 * scale).round() as u32).max(1);
    let pad_x = (INPUT_SIDE - new_w) / 2;
    let pad_y = (INPUT_SIDE - new_h) / 2;

    let resized = image::imageops::resize(rgb, new_w, new_h, FilterType::Triangle);
    let mut input = Array4::<f32>::from_elem(
        (1, 3, INPUT_SIDE as usize, INPUT_SIDE as usize),
        114.0 / 255.0,
    );
    let side = INPUT_SIDE as usize;
    let plane_len = side * side;
    let inv255 = 1.0f32 / 255.0;
    if let Some(dst) = input.as_slice_mut() {
        let (p0, rest) = dst.split_at_mut(plane_len);
        let (p1, p2) = rest.split_at_mut(plane_len);
        let raw = resized.as_raw();
        let src_stride = new_w as usize * 3;
        let px_off = pad_x as usize;
        let py_off = pad_y as usize;
        for y in 0..new_h as usize {
            let src_row = &raw[y * src_stride..(y + 1) * src_stride];
            let dst_off = (y + py_off) * side + px_off;
            for (x, &[r, g, b]) in src_row.as_chunks::<3>().0.iter().enumerate() {
                p0[dst_off + x] = f32::from(r) * inv255;
                p1[dst_off + x] = f32::from(g) * inv255;
                p2[dst_off + x] = f32::from(b) * inv255;
            }
        }
    }

    let img_val = Tensor::from_array(input)?;
    let outputs = session.run(ort::inputs!["images" => img_val])?;
    let pred = outputs["output0"].try_extract_array::<f32>()?;
    let proto = outputs["output1"].try_extract_array::<f32>()?;

    struct Candidate {
        score: f32,
        bbox: Rect,
        coeffs: [f32; 32],
    }

    let mut candidates = Vec::new();
    for i in 0..NUM_ANCHORS {
        let score = pred[[0, 4, i]];
        if score < score_thresh {
            continue;
        }
        let cx = pred[[0, 0, i]];
        let cy = pred[[0, 1, i]];
        let bw = pred[[0, 2, i]];
        let bh = pred[[0, 3, i]];
        let x0 = ((cx - bw * 0.5 - pad_x as f32) / scale).clamp(0.0, img_w as f32);
        let y0 = ((cy - bh * 0.5 - pad_y as f32) / scale).clamp(0.0, img_h as f32);
        let x1 = ((cx + bw * 0.5 - pad_x as f32) / scale).clamp(0.0, img_w as f32);
        let y1 = ((cy + bh * 0.5 - pad_y as f32) / scale).clamp(0.0, img_h as f32);
        if x1 - x0 < 12.0 || y1 - y0 < 12.0 {
            continue;
        }
        let mut coeffs = [0.0f32; 32];
        for (k, slot) in coeffs.iter_mut().enumerate() {
            *slot = pred[[0, 5 + k, i]];
        }
        candidates.push(Candidate {
            score,
            bbox: Rect::new(x0, y0, x1 - x0, y1 - y0),
            coeffs,
        });
    }

    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Candidate> = Vec::new();
    for cand in candidates {
        if kept.iter().all(|k| iou(&k.bbox, &cand.bbox) <= 0.50) {
            kept.push(cand);
        }
    }

    let mut instances = Vec::with_capacity(kept.len());
    let proto_scale = PROTO_SIDE as f32 / INPUT_SIDE as f32;

    for cand in kept {
        let ox = (cand.bbox.x.floor() as u32).min(img_w.saturating_sub(1));
        let oy = (cand.bbox.y.floor() as u32).min(img_h.saturating_sub(1));
        let max_x = (cand.bbox.right().ceil() as u32).min(img_w);
        let max_y = (cand.bbox.bottom().ceil() as u32).min(img_h);
        let mw = max_x.saturating_sub(ox).max(1);
        let mh = max_y.saturating_sub(oy).max(1);
        let mut data = vec![0u8; (mw * mh) as usize];

        for ly in 0..mh {
            let py = oy + ly;
            let proto_y = ((py as f32 * scale + pad_y as f32) * proto_scale)
                .round()
                .clamp(0.0, (PROTO_SIDE - 1) as f32) as usize;
            for lx in 0..mw {
                let px = ox + lx;
                let proto_x = ((px as f32 * scale + pad_x as f32) * proto_scale)
                    .round()
                    .clamp(0.0, (PROTO_SIDE - 1) as f32) as usize;
                let mut sum = 0.0f32;
                for (k, coeff) in cand.coeffs.iter().enumerate() {
                    sum += *coeff * proto[[0, k, proto_y, proto_x]];
                }
                if sum > 0.0 {
                    data[(ly * mw + lx) as usize] = 1;
                }
            }
        }

        instances.push(SegInstance {
            bbox: cand.bbox,
            mask: BubbleMask {
                origin_x: ox,
                origin_y: oy,
                width: mw,
                height: mh,
                data,
            },
        });
    }

    Ok(instances)
}

fn best_matching_seg<'a>(bbox: &Rect, segs: &'a [SegInstance]) -> Option<&'a SegInstance> {
    segs.iter()
        .map(|s| (s, iou(bbox, &s.bbox)))
        .filter(|(_, score)| *score > 0.25)
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(s, _)| s)
}

/// Shrinks a binary bubble mask inward by `radius` pixels so bubble stroke outlines stay untouched.
fn erode_mask(mask: &BubbleMask, radius: i32) -> BubbleMask {
    let w = mask.width as i32;
    let h = mask.height as i32;
    if w <= radius * 2 || h <= radius * 2 {
        return mask.clone();
    }
    let mut out = vec![0u8; mask.data.len()];
    for y in radius..(h - radius) {
        for x in radius..(w - radius) {
            let mut all_fg = true;
            'check: for dy in -radius..=radius {
                for dx in -radius..=radius {
                    if mask.data[((y + dy) * w + (x + dx)) as usize] == 0 {
                        all_fg = false;
                        break 'check;
                    }
                }
            }
            if all_fg {
                out[(y * w + x) as usize] = 1;
            }
        }
    }
    BubbleMask {
        origin_x: mask.origin_x,
        origin_y: mask.origin_y,
        width: mask.width,
        height: mask.height,
        data: out,
    }
}

fn build_rect_mask(bbox: &Rect, img_w: u32, img_h: u32) -> BubbleMask {
    let ox = (bbox.x.floor() as u32).min(img_w.saturating_sub(1));
    let oy = (bbox.y.floor() as u32).min(img_h.saturating_sub(1));
    let max_x = (bbox.right().ceil() as u32).min(img_w);
    let max_y = (bbox.bottom().ceil() as u32).min(img_h);
    let w = max_x.saturating_sub(ox).max(1);
    let h = max_y.saturating_sub(oy).max(1);
    BubbleMask {
        origin_x: ox,
        origin_y: oy,
        width: w,
        height: h,
        data: vec![1u8; (w * h) as usize],
    }
}

/// Restricts a segmented mask to a single detector box so merged touching bubbles keep separate `safe_rect`s.
fn clip_mask_to_rect(mask: &BubbleMask, rect: &Rect) -> Option<BubbleMask> {
    let x0 = mask.origin_x.max(rect.x.floor().max(0.0) as u32);
    let y0 = mask.origin_y.max(rect.y.floor().max(0.0) as u32);
    let x1 = (mask.origin_x + mask.width).min(rect.right().ceil().max(0.0) as u32);
    let y1 = (mask.origin_y + mask.height).min(rect.bottom().ceil().max(0.0) as u32);
    if x1 <= x0 + 8 || y1 <= y0 + 8 {
        return None;
    }
    let w = x1 - x0;
    let h = y1 - y0;
    let mut data = vec![0u8; (w * h) as usize];
    let mut fg = 0usize;
    for ly in 0..h {
        let src_y = (y0 + ly - mask.origin_y) as usize;
        for lx in 0..w {
            let src_x = (x0 + lx - mask.origin_x) as usize;
            let val = mask.data[src_y * mask.width as usize + src_x];
            if val != 0 {
                data[(ly * w + lx) as usize] = val;
                fg += 1;
            }
        }
    }
    if fg < 16 {
        return None;
    }
    Some(BubbleMask {
        origin_x: x0,
        origin_y: y0,
        width: w,
        height: h,
        data,
    })
}

fn rect_to_contour(r: &Rect) -> Vec<Point> {
    vec![
        Point { x: r.x, y: r.y },
        Point {
            x: r.right(),
            y: r.y,
        },
        Point {
            x: r.right(),
            y: r.bottom(),
        },
        Point {
            x: r.x,
            y: r.bottom(),
        },
    ]
}

fn extract_contour(mask: &BubbleMask, samples: usize) -> Vec<Point> {
    let mut pts = Vec::new();
    let step_y = (mask.height as usize / samples.max(4)).max(1);
    let mut left_side = Vec::new();
    let mut right_side = Vec::new();
    for ly in (0..mask.height as usize).step_by(step_y) {
        let row_start = ly * mask.width as usize;
        let row = &mask.data[row_start..row_start + mask.width as usize];
        if let Some(first) = row.iter().position(|&v| v != 0)
            && let Some(last) = row.iter().rposition(|&v| v != 0)
        {
            left_side.push(Point {
                x: (mask.origin_x + first as u32) as f32,
                y: (mask.origin_y + ly as u32) as f32,
            });
            right_side.push(Point {
                x: (mask.origin_x + last as u32) as f32,
                y: (mask.origin_y + ly as u32) as f32,
            });
        }
    }
    pts.extend(right_side);
    left_side.reverse();
    pts.extend(left_side);
    pts
}

/// Computes an inscribed safe typesetting box inside `mask` with margin from the bubble border.
fn compute_safe_rect(mask: &BubbleMask, fallback: &Rect) -> Rect {
    let w = mask.width as usize;
    let h = mask.height as usize;
    if w < 12 || h < 12 {
        return *fallback;
    }

    // Largest axis-aligned rectangle histogram DP inside the segmented bubble mask.
    let mut heights = vec![0usize; w];
    let mut best_area = 0usize;
    let mut best_rect = (0usize, 0usize, w, h);

    for y in 0..h {
        for x in 0..w {
            if mask.data[y * w + x] != 0 {
                heights[x] += 1;
            } else {
                heights[x] = 0;
            }
        }
        let mut stack: Vec<(usize, usize)> = Vec::new();
        for (x, &cur_h) in heights.iter().chain(std::iter::once(&0)).enumerate() {
            let mut start_x = x;
            while let Some(&(sx, sh)) = stack.last() {
                if sh <= cur_h {
                    break;
                }
                stack.pop();
                let rw = x - sx;
                let area = rw * sh;
                // Slightly bias against ultra-thin slivers near bubble tails.
                if area > best_area && rw >= (w / 4).max(12) && sh >= (h / 4).max(12) {
                    best_area = area;
                    best_rect = (sx, y + 1 - sh, rw, sh);
                }
                start_x = sx;
            }
            stack.push((start_x, cur_h));
        }
    }

    if best_area == 0 {
        let pad_x = (fallback.width * 0.06).clamp(2.0, 10.0);
        let pad_y = (fallback.height * 0.06).clamp(2.0, 10.0);
        return Rect::new(
            fallback.x + pad_x,
            fallback.y + pad_y,
            (fallback.width - 2.0 * pad_x).max(16.0),
            (fallback.height - 2.0 * pad_y).max(16.0),
        );
    }

    let (rx, ry, rw, rh) = best_rect;
    // Mask is already eroded inward by 3px; keep only a compact breathing margin inside the contour.
    let margin_x = (rw as f32 * 0.045).clamp(2.0, 8.0);
    let margin_y = (rh as f32 * 0.045).clamp(2.0, 8.0);
    Rect::new(
        (mask.origin_x as f32) + rx as f32 + margin_x,
        (mask.origin_y as f32) + ry as f32 + margin_y,
        (rw as f32 - 2.0 * margin_x).max(16.0),
        (rh as f32 - 2.0 * margin_y).max(16.0),
    )
}

/// Checks if a bubble interior has uniform light or dark background (fast solid fill) or textured/gradient background (LaMa).
fn classify_bubble_inpaint(rgb: &RgbImage, mask: &BubbleMask) -> InpaintMode {
    let mut total_samples = 0usize;
    let mut bright_lums: Vec<u8> = Vec::new();
    let mut bright_colors: Vec<[u8; 3]> = Vec::new();
    let mut dark_lums: Vec<u8> = Vec::new();
    let mut dark_colors: Vec<[u8; 3]> = Vec::new();
    let step = ((mask.width * mask.height) / 1024).max(1);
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
            total_samples += 1;
            let p = rgb.get_pixel(mask.origin_x + lx, mask.origin_y + ly);
            let lum =
                ((u16::from(p[0]) * 77 + u16::from(p[1]) * 150 + u16::from(p[2]) * 29) >> 8) as u8;
            if lum > 160 {
                bright_lums.push(lum);
                bright_colors.push([p[0], p[1], p[2]]);
            } else if lum < 95 {
                dark_lums.push(lum);
                dark_colors.push([p[0], p[1], p[2]]);
            }
        }
    }

    if total_samples < 12 {
        return InpaintMode::LamaInpaint;
    }

    if bright_lums.len() >= 12
        && bright_lums.len() * 100 >= total_samples * 55
        && let Some(rgba) = uniform_surface_rgba(&bright_lums, &bright_colors, 215.0, true)
    {
        return InpaintMode::BubbleSolidFill { rgba };
    }

    if dark_lums.len() >= 12
        && dark_lums.len() * 100 >= total_samples * 55
        && let Some(rgba) = uniform_surface_rgba(&dark_lums, &dark_colors, 55.0, false)
    {
        return InpaintMode::BubbleSolidFill { rgba };
    }

    InpaintMode::LamaInpaint
}

fn uniform_surface_rgba(
    lums: &[u8],
    colors: &[[u8; 3]],
    lum_thresh: f32,
    require_above: bool,
) -> Option<[u8; 4]> {
    let n = lums.len() as f32;
    let mean = lums.iter().map(|&v| f32::from(v)).sum::<f32>() / n;
    let var = lums
        .iter()
        .map(|&v| {
            let d = f32::from(v) - mean;
            d * d
        })
        .sum::<f32>()
        / n;
    let std_dev = var.sqrt();
    let matches_lum = if require_above {
        mean > lum_thresh
    } else {
        mean < lum_thresh
    };
    if std_dev >= 16.0 || !matches_lum {
        return None;
    }
    let count = colors.len() as u32;
    let r = (colors.iter().map(|c| u32::from(c[0])).sum::<u32>() / count) as u8;
    let g = (colors.iter().map(|c| u32::from(c[1])).sum::<u32>() / count) as u8;
    let b = (colors.iter().map(|c| u32::from(c[2])).sum::<u32>() / count) as u8;
    Some([r, g, b, 255])
}

/// Sorts bubbles in Japanese manga reading order (row bands top-to-bottom, right-to-left within each band).
fn sort_manga_reading_order(regions: &mut [BubbleRegion]) {
    if regions.len() <= 1 {
        return;
    }
    let avg_h = regions.iter().map(|r| r.bbox.height).sum::<f32>() / regions.len() as f32;
    let band_gap = (avg_h * 0.55).max(40.0);

    regions.sort_by(|a, b| a.bbox.center_y().total_cmp(&b.bbox.center_y()));

    let mut bands: Vec<Vec<BubbleRegion>> = Vec::new();
    for reg in regions.iter().cloned() {
        let matches_last = bands.last().is_some_and(|last_band| {
            let band_y =
                last_band.iter().map(|r| r.bbox.center_y()).sum::<f32>() / last_band.len() as f32;
            (reg.bbox.center_y() - band_y).abs() <= band_gap
        });
        if matches_last && let Some(last_band) = bands.last_mut() {
            last_band.push(reg);
        } else {
            bands.push(vec![reg]);
        }
    }

    let mut ordered = Vec::with_capacity(regions.len());
    for mut band in bands {
        band.sort_by(|a, b| b.bbox.center_x().total_cmp(&a.bbox.center_x()));
        ordered.extend(band);
    }
    regions.clone_from_slice(&ordered);
}

fn nms_dets(mut dets: Vec<RawDet>, iou_thresh: f32) -> Vec<RawDet> {
    dets.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<RawDet> = Vec::new();
    for det in dets {
        if kept.iter().all(|k| iou(&k.bbox, &det.bbox) <= iou_thresh) {
            kept.push(det);
        }
    }
    kept
}

fn iou(a: &Rect, b: &Rect) -> f32 {
    let inter = a.intersection_area(b);
    if inter <= 0.0 {
        return 0.0;
    }
    let union = a.area() + b.area() - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}
