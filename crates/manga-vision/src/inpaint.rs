//! Stage 4: Dual-mode text removal (clean interior solid fill + LaMa neural inpainting).

use std::path::Path;

use image::DynamicImage;
use image::GrayImage;
use image::Rgb;
use image::RgbImage;
use image::imageops::FilterType;
use manga_core::BubbleKind;
use manga_core::BubbleRegion;
use manga_core::InpaintMode;
use manga_core::Rect;
use ndarray::Array4;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use ort::value::TensorRef;

use crate::PageMaskSet;
use crate::VisionError;
use crate::runtime::ModelPaths;
use crate::runtime::build_session;

/// Controls whether post-OCR non-dialogue bubbles (hearts, symbols, empty marks) are kept untouched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonDialoguePolicy {
    EraseAll,
    PreserveOriginal,
}

/// Configuration for Stage 4 page inpainting.
#[derive(Clone, Copy, Debug)]
pub struct InpaintOptions {
    pub enable_lama: bool,
    pub lama_pad: i32,
    pub policy: NonDialoguePolicy,
}

/// Removes detected Japanese text from `image` into an inpainted RGB image.
pub fn inpaint_page(
    env: &Environment,
    models: &ModelPaths,
    image: &DynamicImage,
    regions: &[BubbleRegion],
    masks: &PageMaskSet,
    opts: InpaintOptions,
) -> Result<RgbImage, VisionError> {
    InpaintSession::new(env, models, opts.enable_lama).inpaint_page(
        image,
        regions,
        masks,
        opts.lama_pad,
        opts.policy,
    )
}

/// Reuses a LaMa session across pages, loading it only when a region needs neural inpainting.
pub struct InpaintSession<'a> {
    env: &'a Environment,
    model_path: Option<&'a Path>,
    lama: Option<Session>,
}

impl<'a> InpaintSession<'a> {
    /// Records the available model path without starting ONNX.
    pub fn new(env: &'a Environment, models: &'a ModelPaths, enable_lama: bool) -> Self {
        Self {
            env,
            model_path: (enable_lama && models.lama_inpaint.is_file())
                .then_some(models.lama_inpaint.as_path()),
            lama: None,
        }
    }

    /// Loads LaMa early when it is enabled, allowing callers to overlap loading with OCR.
    pub fn preload(&mut self) -> Result<(), VisionError> {
        if self.lama.is_none()
            && let Some(path) = self.model_path
        {
            self.lama = Some(build_session(self.env, path)?);
        }
        Ok(())
    }

    /// Removes detected text, preserving textured regions for LaMa and skipping ignored bubbles per `policy`.
    pub fn inpaint_page(
        &mut self,
        image: &DynamicImage,
        regions: &[BubbleRegion],
        masks: &PageMaskSet,
        lama_pad: i32,
        policy: NonDialoguePolicy,
    ) -> Result<RgbImage, VisionError> {
        let preserve = policy == NonDialoguePolicy::PreserveOriginal;
        if regions.iter().any(|region| {
            !region.lines.is_empty()
                && (!preserve || !region.should_preserve_original())
                && matches!(region.inpaint_mode, InpaintMode::LamaInpaint)
        }) {
            self.preload()?;
        }
        inpaint_page_with_session(self.lama.as_mut(), image, regions, masks, lama_pad, policy)
    }
}

/// Removes detected Japanese text using an optional preloaded LaMa session.
pub fn inpaint_page_with_session(
    lama_session: Option<&mut Session>,
    image: &DynamicImage,
    regions: &[BubbleRegion],
    masks: &PageMaskSet,
    lama_pad: i32,
    policy: NonDialoguePolicy,
) -> Result<RgbImage, VisionError> {
    let mut canvas = image.to_rgb8();
    let lama_pad = lama_pad.max(1) as f32;
    let preserve = policy == NonDialoguePolicy::PreserveOriginal;

    let mut lama_regions: Vec<&BubbleRegion> = Vec::new();
    for region in regions
        .iter()
        .filter(|r| !r.lines.is_empty() && (!preserve || !r.should_preserve_original()))
    {
        match region.inpaint_mode {
            InpaintMode::BubbleSolidFill { rgba } => {
                paint_solid_bubble(
                    &mut canvas,
                    region,
                    masks.bubble_masks.get(&region.id),
                    rgba,
                );
            }
            InpaintMode::LamaInpaint => {
                lama_regions.push(region);
            }
        }
    }

    if let Some(session) = lama_session
        && !lama_regions.is_empty()
    {
        run_lama_regions(session, &mut canvas, &lama_regions, masks, lama_pad)?;
    } else {
        for region in lama_regions {
            let mask = masks.bubble_masks.get(&region.id);
            let fallback_rgba = estimate_region_bg_rgba(&canvas, region, mask);
            paint_solid_bubble(&mut canvas, region, mask, fallback_rgba);
        }
    }

    Ok(canvas)
}

fn estimate_region_bg_rgba(
    canvas: &RgbImage,
    region: &BubbleRegion,
    mask: Option<&crate::BubbleMask>,
) -> [u8; 4] {
    let (img_w, img_h) = canvas.dimensions();
    if img_w == 0 || img_h == 0 {
        return [255, 255, 255, 255];
    }
    let x0 = (region.bbox.x.floor() as i64).clamp(0, i64::from(img_w) - 1) as u32;
    let y0 = (region.bbox.y.floor() as i64).clamp(0, i64::from(img_h) - 1) as u32;
    let x1 = (region.bbox.right().ceil() as i64).clamp(i64::from(x0) + 1, i64::from(img_w)) as u32;
    let y1 = (region.bbox.bottom().ceil() as i64).clamp(i64::from(y0) + 1, i64::from(img_h)) as u32;
    let step = (((x1 - x0) * (y1 - y0)) / 512).max(1);
    let mut samples: Vec<(u8, [u8; 3])> = Vec::new();
    let mut idx = 0u32;

    for y in y0..y1 {
        for x in x0..x1 {
            if let Some(m) = mask
                && !m.contains(x, y)
            {
                continue;
            }
            idx += 1;
            if !idx.is_multiple_of(step) {
                continue;
            }
            let p = canvas.get_pixel(x, y);
            let lum =
                ((u16::from(p[0]) * 77 + u16::from(p[1]) * 150 + u16::from(p[2]) * 29) >> 8) as u8;
            samples.push((lum, [p[0], p[1], p[2]]));
        }
    }

    if samples.is_empty() {
        return [255, 255, 255, 255];
    }
    samples.sort_by_key(|&(lum, _)| lum);
    let (_, rgb) = samples[samples.len() / 2];
    [rgb[0], rgb[1], rgb[2], 255]
}

fn padded_bounds(rect: Rect, pad: f32, width: u32, height: u32) -> (u32, u32, u32, u32) {
    (
        ((rect.x - pad).floor() as u32).min(width),
        ((rect.y - pad).floor() as u32).min(height),
        ((rect.right() + pad).ceil() as u32).min(width),
        ((rect.bottom() + pad).ceil() as u32).min(height),
    )
}

fn paint_solid_bubble(
    canvas: &mut RgbImage,
    region: &BubbleRegion,
    mask: Option<&crate::BubbleMask>,
    rgba: [u8; 4],
) {
    let (img_w, img_h) = canvas.dimensions();
    let fill = Rgb([rgba[0], rgba[1], rgba[2]]);
    if region.kind == BubbleKind::Speech {
        erase_speech_ink(canvas, region, mask, fill);
        return;
    }

    // Floating captions may have a wide outline. Keep their existing cleanup area.
    let (left, top, right, bottom) = padded_bounds(region.bbox, -4.0, img_w, img_h);
    for line in &region.lines {
        let (x0, y0, x1, y1) = padded_bounds(line.bbox, 8.0, img_w, img_h);
        let (tx0, ty0, tx1, ty1) = padded_bounds(line.bbox, 2.0, img_w, img_h);
        for y in y0..y1 {
            for x in x0..x1 {
                let in_tight_region = (tx0.max(left)..tx1.min(right)).contains(&x)
                    && (ty0.max(top)..ty1.min(bottom)).contains(&y);
                if in_tight_region || mask.is_none_or(|m| m.contains(x, y)) {
                    canvas.put_pixel(x, y, fill);
                }
            }
        }
    }
}

// Classify connected strokes before painting: even one rectangular pass can cut
// the outline into fragments that then look like isolated punctuation.
fn erase_speech_ink(
    canvas: &mut RgbImage,
    region: &BubbleRegion,
    mask: Option<&crate::BubbleMask>,
    fill: Rgb<u8>,
) {
    let (img_w, img_h) = canvas.dimensions();
    let (x0, y0, x1, y1) = padded_bounds(region.bbox, 0.0, img_w, img_h);
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let width = (x1 - x0) as usize;
    let height = (y1 - y0) as usize;
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Pixel {
        Outside,
        Paper,
        Ink,
        Visited,
    }
    let luminance = |p: Rgb<u8>| {
        ((u16::from(p[0]) * 77 + u16::from(p[1]) * 150 + u16::from(p[2]) * 29) >> 8) as u8
    };
    let bg = luminance(fill);
    let mut pixels = vec![Pixel::Outside; width * height];
    for y in y0..y1 {
        for x in x0..x1 {
            if mask.is_some_and(|m| !m.contains(x, y)) {
                continue;
            }
            let contrast = luminance(*canvas.get_pixel(x, y)).abs_diff(bg);
            let index = (y - y0) as usize * width + (x - x0) as usize;
            pixels[index] = if contrast >= 18 {
                Pixel::Ink
            } else {
                Pixel::Paper
            };
        }
    }

    // Use the actual stroke pixels to decide whether a line contains it. The
    // bounding box of a curved rim can overlap a line even when no ink does.
    let mut in_line = vec![false; pixels.len()];
    for line in &region.lines {
        let (left, top, right, bottom) = padded_bounds(line.bbox, 1.0, img_w, img_h);
        let left = left.clamp(x0, x1);
        let right = right.clamp(left, x1);
        for y in top.max(y0)..bottom.min(y1) {
            let row = (y - y0) as usize * width;
            in_line[row + (left - x0) as usize..row + (right - x0) as usize].fill(true);
        }
    }

    let mut stroke = Vec::new();
    for start in 0..pixels.len() {
        if pixels[start] != Pixel::Ink {
            continue;
        }
        stroke.clear();
        stroke.push(start);
        pixels[start] = Pixel::Visited;
        let mut touches_edge = false;
        let mut left = width;
        let mut top = height;
        let mut right = 0;
        let mut bottom = 0;
        let mut head = 0;
        while head < stroke.len() {
            let index = stroke[head];
            head += 1;
            let x = index % width;
            let y = index / width;
            left = left.min(x);
            right = right.max(x);
            top = top.min(y);
            bottom = bottom.max(y);
            touches_edge |= x == 0 || y == 0 || x + 1 == width || y + 1 == height;
            for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    let neighbor = ny * width + nx;
                    match pixels[neighbor] {
                        Pixel::Outside => touches_edge = true,
                        Pixel::Ink => {
                            pixels[neighbor] = Pixel::Visited;
                            stroke.push(neighbor);
                        }
                        Pixel::Paper | Pixel::Visited => {}
                    }
                }
            }
        }
        // A loose rectangular mask can enclose the entire rim without touching it.
        let spans_bubble =
            (right - left + 1) * 3 >= width * 2 && (bottom - top + 1) * 3 >= height * 2;
        if touches_edge || spans_bubble {
            continue;
        }
        let detected = stroke.iter().any(|&i| in_line[i]);
        // Keep the sweep for missed dashes and ruby on solid backgrounds only.
        // A textured LaMa fallback or a missing mask needs explicit text evidence.
        if !detected
            && (mask.is_none()
                || matches!(region.inpaint_mode, InpaintMode::LamaInpaint)
                || !stroke.iter().any(|&i| {
                    let p = canvas.get_pixel(x0 + (i % width) as u32, y0 + (i / width) as u32);
                    luminance(*p).abs_diff(bg) >= 45
                }))
        {
            continue;
        }
        for &index in &stroke {
            let x = index % width;
            let y = index / width;
            canvas.put_pixel(x0 + x as u32, y0 + y as u32, fill);
            // Clear faint compression fringes on paper only. Neither unvisited
            // ink nor a previously protected outline may be overwritten here.
            for ny in y.saturating_sub(2)..=(y + 2).min(height - 1) {
                for nx in x.saturating_sub(2)..=(x + 2).min(width - 1) {
                    if pixels[ny * width + nx] == Pixel::Paper {
                        canvas.put_pixel(x0 + nx as u32, y0 + ny as u32, fill);
                    }
                }
            }
        }
    }
}

const LAMA_MAX_SIDE: u32 = 1536;
const LAMA_MAX_PIXELS: u64 = 1_300_000;
const LAMA_CONTEXT_PAD: f32 = 48.0;

fn run_lama_regions(
    session: &mut Session,
    canvas: &mut RgbImage,
    regions: &[&BubbleRegion],
    masks: &PageMaskSet,
    lama_pad: f32,
) -> Result<(), VisionError> {
    let (img_w, img_h) = canvas.dimensions();
    if img_w == 0 || img_h == 0 || regions.is_empty() {
        return Ok(());
    }

    struct LamaGroup<'a> {
        roi: (u32, u32, u32, u32),
        regions: Vec<&'a BubbleRegion>,
    }

    let mut groups: Vec<LamaGroup<'_>> = Vec::new();
    for &region in regions {
        let Some(roi) = region_lama_bounds(region, lama_pad, img_w, img_h) else {
            continue;
        };
        if let Some(last) = groups.last_mut() {
            let ux0 = last.roi.0.min(roi.0);
            let uy0 = last.roi.1.min(roi.1);
            let ux1 = last.roi.2.max(roi.2);
            let uy1 = last.roi.3.max(roi.3);
            let uw = ux1 - ux0;
            let uh = uy1 - uy0;
            if uw <= LAMA_MAX_SIDE
                && uh <= LAMA_MAX_SIDE
                && u64::from(uw) * u64::from(uh) <= LAMA_MAX_PIXELS
            {
                last.roi = (ux0, uy0, ux1, uy1);
                last.regions.push(region);
                continue;
            }
        }
        groups.push(LamaGroup {
            roi,
            regions: vec![region],
        });
    }

    for group in groups {
        run_lama_roi(session, canvas, &group.regions, group.roi, masks, lama_pad)?;
    }

    Ok(())
}

fn effective_lama_pad(region: &BubbleRegion, lama_pad: f32) -> f32 {
    if region.kind == BubbleKind::FreeText {
        // Free-text captions/SFX often carry wide white/black outer strokes that cause LaMa boundary halos if clipped tightly.
        lama_pad.max(16.0)
    } else {
        lama_pad
    }
}

fn line_lama_bounds(
    region: &BubbleRegion,
    line_rect: Rect,
    pad: f32,
    img_w: u32,
    img_h: u32,
) -> (u32, u32, u32, u32) {
    let raw = padded_bounds(line_rect, pad, img_w, img_h);
    if region.kind != BubbleKind::FreeText {
        return raw;
    }
    let cap = padded_bounds(region.bbox, 2.0, img_w, img_h);
    let base = padded_bounds(line_rect, 6.0, img_w, img_h);
    // Allow wide outer-stroke coverage up to the detected FreeText container bounds without spilling onto neighboring art.
    (
        raw.0.max(cap.0.min(base.0)),
        raw.1.max(cap.1.min(base.1)),
        raw.2.min(cap.2.max(base.2)),
        raw.3.min(cap.3.max(base.3)),
    )
}

fn region_lama_bounds(
    region: &BubbleRegion,
    lama_pad: f32,
    img_w: u32,
    img_h: u32,
) -> Option<(u32, u32, u32, u32)> {
    let pad = effective_lama_pad(region, lama_pad);
    let mut union: Option<(u32, u32, u32, u32)> = None;
    for line in &region.lines {
        let (lx0, ly0, lx1, ly1) = line_lama_bounds(region, line.bbox, pad, img_w, img_h);
        let x0 = lx0.saturating_sub(LAMA_CONTEXT_PAD as u32);
        let y0 = ly0.saturating_sub(LAMA_CONTEXT_PAD as u32);
        let x1 = (lx1 + LAMA_CONTEXT_PAD as u32).min(img_w);
        let y1 = (ly1 + LAMA_CONTEXT_PAD as u32).min(img_h);
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        union = Some(match union {
            Some((ux0, uy0, ux1, uy1)) => (ux0.min(x0), uy0.min(y0), ux1.max(x1), uy1.max(y1)),
            None => (x0, y0, x1, y1),
        });
    }
    union
}

fn run_lama_roi(
    session: &mut Session,
    canvas: &mut RgbImage,
    regions: &[&BubbleRegion],
    roi: (u32, u32, u32, u32),
    masks: &PageMaskSet,
    lama_pad: f32,
) -> Result<(), VisionError> {
    let (img_w, img_h) = canvas.dimensions();
    let (x0, y0, x1, y1) = roi;
    let crop_w = x1.saturating_sub(x0);
    let crop_h = y1.saturating_sub(y0);
    if crop_w == 0 || crop_h == 0 {
        return Ok(());
    }

    let mut native_mask = vec![0u8; (crop_w as usize) * (crop_h as usize)];
    let mut has_masked_pixels = false;
    for region in regions {
        let bubble_mask = masks.bubble_masks.get(&region.id);
        let pad = effective_lama_pad(region, lama_pad);
        for line in &region.lines {
            let (left, top, right, bottom) = line_lama_bounds(region, line.bbox, pad, img_w, img_h);
            for y in top.max(y0)..bottom.min(y1) {
                let row_off = (y - y0) as usize * crop_w as usize;
                for x in left.max(x0)..right.min(x1) {
                    if region.kind == BubbleKind::Speech
                        && let Some(m) = bubble_mask
                        && !m.contains(x, y)
                    {
                        continue;
                    }
                    native_mask[row_off + (x - x0) as usize] = 255;
                    has_masked_pixels = true;
                }
            }
        }
    }
    if !has_masked_pixels {
        return Ok(());
    }

    let (in_w, in_h) = crate::fit_dimensions(crop_w, crop_h, LAMA_MAX_SIDE, LAMA_MAX_PIXELS);
    let downscaled = in_w < crop_w || in_h < crop_h;
    let pad_w = in_w.div_ceil(32).max(1) * 32;
    let pad_h = in_h.div_ceil(32).max(1) * 32;

    let mut img_tensor = Array4::<f32>::zeros((1, 3, pad_h as usize, pad_w as usize));
    let mut mask_tensor = Array4::<f32>::zeros((1, 1, pad_h as usize, pad_w as usize));

    let resized_rgb_buf;
    let (src_raw, src_stride, src_x0, src_y0, src_w, src_h) = if downscaled {
        let sub = image::imageops::crop_imm(canvas, x0, y0, crop_w, crop_h).to_image();
        resized_rgb_buf = image::imageops::resize(&sub, in_w, in_h, FilterType::Triangle);
        (
            resized_rgb_buf.as_raw().as_slice(),
            in_w as usize * 3,
            0u32,
            0u32,
            in_w,
            in_h,
        )
    } else {
        (
            canvas.as_raw().as_slice(),
            img_w as usize * 3,
            x0,
            y0,
            img_w,
            img_h,
        )
    };

    let dst_w = pad_w as usize;
    let plane_len = pad_h as usize * dst_w;
    let inv255 = 1.0f32 / 255.0;
    if let Some(dst) = img_tensor.as_slice_mut() {
        let (p0, rest) = dst.split_at_mut(plane_len);
        let (p1, p2) = rest.split_at_mut(plane_len);
        for py in 0..pad_h {
            let sy = (src_y0 + py.min(in_h - 1)).min(src_h - 1) as usize;
            let src_row = &src_raw[sy * src_stride..];
            let dst_off = py as usize * dst_w;
            for px in 0..pad_w {
                let sx = (src_x0 + px.min(in_w - 1)).min(src_w - 1) as usize;
                let s = sx * 3;
                p0[dst_off + px as usize] = f32::from(src_row[s]) * inv255;
                p1[dst_off + px as usize] = f32::from(src_row[s + 1]) * inv255;
                p2[dst_off + px as usize] = f32::from(src_row[s + 2]) * inv255;
            }
        }
    }

    if let Some(mask_raw) = mask_tensor.as_slice_mut() {
        if downscaled {
            let mask_img = GrayImage::from_raw(crop_w, crop_h, native_mask.clone())
                .ok_or_else(|| VisionError::Shape("LaMa mask buffer size mismatch".to_string()))?;
            let resized_mask = image::imageops::resize(&mask_img, in_w, in_h, FilterType::Triangle);
            let m_src = resized_mask.as_raw();
            for py in 0..in_h as usize {
                let src_row = &m_src[py * in_w as usize..(py + 1) * in_w as usize];
                let dst_row = &mut mask_raw[py * dst_w..py * dst_w + in_w as usize];
                for (px, &val) in src_row.iter().enumerate() {
                    if val > 25 {
                        dst_row[px] = 1.0;
                    }
                }
            }
        } else {
            for py in 0..crop_h as usize {
                let src_row = &native_mask[py * crop_w as usize..(py + 1) * crop_w as usize];
                let dst_row = &mut mask_raw[py * dst_w..py * dst_w + crop_w as usize];
                for (px, &val) in src_row.iter().enumerate() {
                    if val != 0 {
                        dst_row[px] = 1.0;
                    }
                }
            }
        }
    }

    let img_val = Tensor::from_array(img_tensor)?;
    let mask_val = TensorRef::from_array_view(mask_tensor.view())?;
    let outputs = session.run(ort::inputs!["image" => img_val, "mask" => mask_val])?;
    let out = outputs["inpainted"].try_extract_array::<f32>()?;

    if let Some(out_raw) = out.as_slice() {
        let out_plane = out.shape()[2] * out.shape()[3];
        let out_w = out.shape()[3];
        let (o0, rest) = out_raw.split_at(out_plane);
        let (o1, o2) = rest.split_at(out_plane);
        let canvas_stride = img_w as usize * 3;
        let dst_raw = canvas.as_mut();

        if downscaled {
            let mut small_out = RgbImage::new(in_w, in_h);
            let small_raw = small_out.as_mut();
            for py in 0..in_h as usize {
                let o_row = py * out_w;
                let s_row = py * in_w as usize * 3;
                for px in 0..in_w as usize {
                    let oi = o_row + px;
                    let si = s_row + px * 3;
                    small_raw[si] = (o0[oi].clamp(0.0, 1.0) * 255.0).round() as u8;
                    small_raw[si + 1] = (o1[oi].clamp(0.0, 1.0) * 255.0).round() as u8;
                    small_raw[si + 2] = (o2[oi].clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
            let full_out =
                image::imageops::resize(&small_out, crop_w, crop_h, FilterType::Triangle);
            let full_raw = full_out.as_raw();
            for py in 0..crop_h as usize {
                let m_row = &native_mask[py * crop_w as usize..];
                let f_row = py * crop_w as usize * 3;
                let c_row = (y0 as usize + py) * canvas_stride;
                for (px, &m_val) in m_row[..crop_w as usize].iter().enumerate() {
                    if m_val == 0 {
                        continue;
                    }
                    let fi = f_row + px * 3;
                    let ci = c_row + (x0 as usize + px) * 3;
                    dst_raw[ci] = full_raw[fi];
                    dst_raw[ci + 1] = full_raw[fi + 1];
                    dst_raw[ci + 2] = full_raw[fi + 2];
                }
            }
        } else {
            for py in 0..crop_h as usize {
                let m_row = &native_mask[py * crop_w as usize..];
                let o_row = py * out_w;
                let c_row = (y0 as usize + py) * canvas_stride;
                for (px, &m_val) in m_row[..crop_w as usize].iter().enumerate() {
                    if m_val == 0 {
                        continue;
                    }
                    let oi = o_row + px;
                    let ci = c_row + (x0 as usize + px) * 3;
                    dst_raw[ci] = (o0[oi].clamp(0.0, 1.0) * 255.0).round() as u8;
                    dst_raw[ci + 1] = (o1[oi].clamp(0.0, 1.0) * 255.0).round() as u8;
                    dst_raw[ci + 2] = (o2[oi].clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod fill_tests {
    use super::*;
    use manga_core::TextLine;

    #[test]
    fn speech_fill_preserves_outline_and_art_while_removing_text() {
        let region = BubbleRegion {
            bbox: Rect::new(0.0, 0.0, 32.0, 32.0),
            lines: vec![TextLine {
                bbox: Rect::new(7.0, 7.0, 10.0, 18.0),
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut mask = crate::BubbleMask {
            origin_x: 0,
            origin_y: 0,
            width: 32,
            height: 32,
            data: vec![1; 1024],
        };
        for y in 0..12 {
            for x in 0..12 - y {
                mask.data[y * 32 + x] = 0;
            }
        }
        for bg in [255, 0] {
            let paper = Rgb([bg; 3]);
            let ink = Rgb([255 - bg; 3]);
            for segmentation in [Some(&mask), None] {
                let mut page = RgbImage::from_pixel(32, 32, paper);
                for y in 0..32 {
                    page.put_pixel(13_u32.saturating_sub(y).max(2), y, ink);
                }
                page.put_pixel(5, 5, ink); // Artwork outside the diagonal edge.
                let expected = page.clone();
                for y in 9..25 {
                    page.put_pixel(8, y, ink);
                }
                paint_solid_bubble(&mut page, &region, segmentation, [bg; 4]);
                assert_eq!(page.get_pixel(5, 5), &ink, "outside art");
                assert_eq!(page.get_pixel(6, 7), &ink, "diagonal outline");
                assert_eq!(page, expected, "only the text should change");
            }
        }
    }

    #[test]
    fn rectangular_mask_preserves_closed_outline_and_cleans_faint_edges() {
        let region = BubbleRegion {
            bbox: Rect::new(4.0, 2.0, 40.0, 40.0),
            lines: vec![TextLine {
                bbox: Rect::new(15.0, 8.0, 10.0, 26.0),
                ..Default::default()
            }],
            ..Default::default()
        };
        let mask = crate::BubbleMask {
            origin_x: 4,
            origin_y: 2,
            width: 40,
            height: 40,
            data: vec![1; 1600],
        };
        let paper = Rgb([250; 3]);
        let ink = Rgb([10; 3]);
        let mut page = RgbImage::from_pixel(48, 44, paper);
        for x in 8..=39 {
            page.put_pixel(x, 6, ink);
            page.put_pixel(x, 37, ink);
        }
        for y in 6..=37 {
            page.put_pixel(8, y, ink);
            page.put_pixel(39, y, ink);
        }
        page.put_pixel(17, 7, Rgb([222; 3])); // Anti-aliased rim.
        page.put_pixel(13, 15, Rgb([246; 3])); // Original paper texture.
        let expected = page.clone();
        page.put_pixel(17, 9, ink);
        page.put_pixel(17, 10, Rgb([228; 3]));
        page.put_pixel(21, 12, Rgb([220; 3])); // Faint punctuation.
        for y in 18..25 {
            page.put_pixel(30, y, ink); // Missed vertical dash.
        }
        paint_solid_bubble(&mut page, &region, Some(&mask), [250; 4]);
        assert_eq!(page, expected, "preserve loose-mask outline and paper");
    }
}
