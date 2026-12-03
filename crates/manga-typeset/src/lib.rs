//! Bubble safe-area vertical/horizontal Chinese typesetting and RGBA compositing.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::path::Path;
use std::path::PathBuf;

use image::DynamicImage;
use image::Rgba;
use image::RgbaImage;
use manga_core::BubbleKind;
use manga_core::BubbleRegion;
use manga_core::InpaintMode;
use manga_core::Rect;
use manga_core::TextOrientation;
use swash::FontRef;
use swash::scale::Render;
use swash::scale::ScaleContext;
use swash::scale::Source;
use swash::scale::image::Content;
use thiserror::Error;

const DEFAULT_MANGA_FONT: &[u8] = include_bytes!("../assets/LXGWMarkerGothic-Regular.ttf");

/// Errors produced during font loading or page compositing.
#[derive(Debug, Error)]
#[must_use]
pub enum TypesetError {
    #[error("Image error: {0}")]
    Image(#[from] image::ImageError),
    #[error("No usable CJK font found: {0}")]
    FontNotFound(String),
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// Loaded Chinese typesetting font bytes.
#[derive(Clone)]
pub struct TypesetFont {
    bytes: Cow<'static, [u8]>,
    index: usize,
}

impl TypesetFont {
    /// Loads a CJK font from `explicit_path` or uses the bundled LXGW Marker Gothic manga font.
    pub fn load(explicit_path: Option<&Path>) -> Result<Self, TypesetError> {
        if let Some(path) = explicit_path {
            let bytes = std::fs::read(path).map_err(|source| TypesetError::Io {
                path: path.to_path_buf(),
                source,
            })?;
            if FontRef::from_index(&bytes, 0).is_none() {
                return Err(TypesetError::FontNotFound(format!(
                    "Invalid font file: {}",
                    path.display()
                )));
            }
            return Ok(Self {
                bytes: Cow::Owned(bytes),
                index: 0,
            });
        }

        if FontRef::from_index(DEFAULT_MANGA_FONT, 0).is_some() {
            return Ok(Self {
                bytes: Cow::Borrowed(DEFAULT_MANGA_FONT),
                index: 0,
            });
        }

        Err(TypesetError::FontNotFound(
            "Bundled LXGW Marker Gothic font is invalid; specify font_path".to_string(),
        ))
    }

    fn as_ref(&self) -> Option<FontRef<'_>> {
        FontRef::from_index(&self.bytes, self.index)
    }
}

#[derive(Clone, Copy)]
struct TextPalette {
    fg: [u8; 3],
    halo: [u8; 3],
    draw_halo: bool,
}

/// Renders all translated Chinese bubbles onto `base_image` and returns the composite RGBA frame.
pub fn render_translated_page(
    base_image: &DynamicImage,
    bubbles: &[BubbleRegion],
    font: &TypesetFont,
) -> Result<RgbaImage, TypesetError> {
    let mut canvas = base_image.to_rgba8();
    let Some(font_ref) = font.as_ref() else {
        return Err(TypesetError::FontNotFound("Invalid font table".to_string()));
    };
    let mut ctx = ScaleContext::new();

    for bubble in bubbles {
        let text = bubble.translated_zh.trim();
        if text.is_empty() || bubble.should_preserve_original() {
            continue;
        }
        let orientation = bubble
            .layout_override
            .unwrap_or_else(|| bubble.inferred_orientation());
        let scale_mul = bubble.font_scale_override.unwrap_or(1.0).clamp(0.4, 2.5);
        let palette = choose_text_palette(&canvas, bubble);
        let orig_char_px = estimate_source_char_size(bubble);
        let canvas_dims = canvas.dimensions();

        match orientation {
            TextOrientation::Vertical => {
                draw_vertical_bubble(
                    &mut canvas,
                    bubble,
                    canvas_dims,
                    orig_char_px,
                    text,
                    font_ref,
                    &mut ctx,
                    scale_mul,
                    palette,
                );
            }
            TextOrientation::Horizontal => {
                draw_horizontal_bubble(
                    &mut canvas,
                    bubble,
                    canvas_dims,
                    orig_char_px,
                    text,
                    font_ref,
                    &mut ctx,
                    scale_mul,
                    palette,
                );
            }
        }
    }

    Ok(canvas)
}

fn choose_text_palette(canvas: &RgbaImage, bubble: &BubbleRegion) -> TextPalette {
    let bg_lum = sample_safe_rect_median_luminance(canvas, &bubble.safe_rect).unwrap_or(
        match bubble.inpaint_mode {
            InpaintMode::BubbleSolidFill { rgba } => rgb_luminance(rgba[0], rgba[1], rgba[2]),
            InpaintMode::LamaInpaint => 255,
        },
    );
    let is_dark_bg = bg_lum < 115;
    let (fg, halo) = if is_dark_bg {
        ([248, 248, 250], [16, 16, 20])
    } else {
        ([18, 18, 22], [255, 255, 255])
    };
    TextPalette {
        fg,
        halo,
        draw_halo: bubble.kind == BubbleKind::FreeText,
    }
}

fn sample_safe_rect_median_luminance(canvas: &RgbaImage, rect: &Rect) -> Option<u8> {
    let (w, h) = canvas.dimensions();
    if w == 0 || h == 0 {
        return None;
    }
    let x0 = (rect.x.floor() as i64).clamp(0, i64::from(w) - 1) as u32;
    let y0 = (rect.y.floor() as i64).clamp(0, i64::from(h) - 1) as u32;
    let x1 = (rect.right().ceil() as i64).clamp(i64::from(x0) + 1, i64::from(w)) as u32;
    let y1 = (rect.bottom().ceil() as i64).clamp(i64::from(y0) + 1, i64::from(h)) as u32;
    let rw = x1.saturating_sub(x0);
    let rh = y1.saturating_sub(y0);
    if rw == 0 || rh == 0 {
        return None;
    }

    let step_x = (rw / 9).max(1);
    let step_y = (rh / 9).max(1);
    let mut lums = Vec::with_capacity(81);
    let mut y = y0;
    while y < y1 {
        let mut x = x0;
        while x < x1 {
            let p = canvas.get_pixel(x, y);
            lums.push(rgb_luminance(p[0], p[1], p[2]));
            x += step_x;
        }
        y += step_y;
    }
    if lums.is_empty() {
        return None;
    }
    lums.sort_unstable();
    Some(lums[lums.len() / 2])
}

fn rgb_luminance(r: u8, g: u8, b: u8) -> u8 {
    ((u16::from(r) * 77 + u16::from(g) * 150 + u16::from(b) * 29) >> 8) as u8
}

const VERTICAL_CELL_H_FACTOR: f32 = 1.02;
const VERTICAL_COL_STEP_FACTOR: f32 = 1.12;
const HORIZONTAL_CHAR_STEP_FACTOR: f32 = 1.00;
const HORIZONTAL_LINE_STEP_FACTOR: f32 = 1.14;

/// Estimates original Japanese glyph pixel size from Stage 2 detected text lines.
fn estimate_source_char_size(bubble: &BubbleRegion) -> Option<f32> {
    let mut samples: Vec<f32> = bubble
        .lines
        .iter()
        .filter(|l| !l.is_furigana && l.bbox.width >= 6.0 && l.bbox.height >= 6.0)
        .map(|l| {
            if l.bbox.height >= l.bbox.width * 1.15 {
                l.bbox.width
            } else if l.bbox.width >= l.bbox.height * 1.15 {
                l.bbox.height
            } else {
                l.bbox.width.min(l.bbox.height)
            }
        })
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(f32::total_cmp);
    Some(samples[samples.len() / 2])
}

/// Precomputed horizontal polygon scanlines inside a bubble contour for non-rectangular safe fitting.
struct ContourProfile {
    spans: Vec<(f32, f32, f32)>,
}

impl ContourProfile {
    fn from_bubble(bubble: &BubbleRegion) -> Option<Self> {
        if bubble.kind != BubbleKind::Speech || bubble.contour.len() < 6 {
            return None;
        }
        let mut y_min = f32::INFINITY;
        let mut y_max = f32::NEG_INFINITY;
        for pt in &bubble.contour {
            y_min = y_min.min(pt.y);
            y_max = y_max.max(pt.y);
        }
        if !y_min.is_finite() || !y_max.is_finite() || y_max - y_min < 16.0 {
            return None;
        }
        let y0 = y_min.floor() as i32;
        let y1 = y_max.ceil() as i32;
        let safe = &bubble.safe_rect;
        let cx = safe.center_x();
        let mut spans = Vec::with_capacity(((y1 - y0) / 2 + 2).max(0) as usize);
        let mut xs = Vec::with_capacity(8);

        let mut y = y0;
        while y <= y1 {
            let sy = y as f32 + 0.5;
            xs.clear();
            let n = bubble.contour.len();
            for i in 0..n {
                let a = bubble.contour[i];
                let b = bubble.contour[(i + 1) % n];
                let crosses = (a.y <= sy && b.y > sy) || (b.y <= sy && a.y > sy);
                if crosses {
                    let t = (sy - a.y) / (b.y - a.y);
                    xs.push(a.x + t * (b.x - a.x));
                }
            }
            if xs.len() >= 2 {
                xs.sort_by(f32::total_cmp);
                let mut best_pair: Option<(f32, f32)> = None;
                let mut best_score = f32::NEG_INFINITY;
                for pair in xs.as_chunks::<2>().0 {
                    let xl = pair[0];
                    let xr = pair[1];
                    if xr - xl < 8.0 {
                        continue;
                    }
                    let overlap = xr.min(safe.right()) - xl.max(safe.x);
                    let contains_cx = if xl <= cx && cx <= xr { 1000.0 } else { 0.0 };
                    let score = contains_cx + overlap;
                    if score > best_score {
                        best_score = score;
                        best_pair = Some((xl, xr));
                    }
                }
                if let Some((xl, xr)) = best_pair {
                    spans.push((sy, xl, xr));
                }
            }
            y += 2;
        }

        if spans.len() < 4 {
            None
        } else {
            Some(Self { spans })
        }
    }

    fn core_horizontal_bounds(&self, safe_rect: &Rect) -> (f32, f32) {
        let band_top = safe_rect.y + safe_rect.height * 0.22;
        let band_bot = safe_rect.bottom() - safe_rect.height * 0.22;
        let mut inner_l = f32::NEG_INFINITY;
        let mut inner_r = f32::INFINITY;
        let mut matched = false;
        for &(sy, xl, xr) in &self.spans {
            if sy >= band_top && sy <= band_bot {
                inner_l = inner_l.max(xl);
                inner_r = inner_r.min(xr);
                matched = true;
            }
        }
        if !matched || inner_r <= inner_l + 16.0 {
            return (safe_rect.x, safe_rect.right());
        }
        let w = inner_r - inner_l;
        let margin_x = (w * 0.045).clamp(2.0, 8.0);
        let eff_l = (inner_l + margin_x).min(safe_rect.x);
        let eff_r = (inner_r - margin_x).max(safe_rect.right());
        (eff_l, eff_r)
    }

    fn column_y_span(&self, col_cx: f32, half_w: f32, safe_rect: &Rect) -> (f32, f32) {
        let need_l = col_cx - half_w;
        let need_r = col_cx + half_w;
        let mut best_y0 = 0.0f32;
        let mut best_y1 = 0.0f32;
        let mut best_len = 0.0f32;

        let mut in_run = false;
        let mut run_y0 = 0.0f32;
        let mut run_y1 = 0.0f32;
        for &(sy, xl, xr) in &self.spans {
            let fits = (xl + 2.0) <= need_l && (xr - 2.0) >= need_r;
            if fits {
                if !in_run {
                    in_run = true;
                    run_y0 = sy;
                }
                run_y1 = sy;
            } else if in_run {
                let len = run_y1 - run_y0;
                let overlaps_safe = run_y1 >= safe_rect.y && run_y0 <= safe_rect.bottom();
                if overlaps_safe && len > best_len {
                    best_len = len;
                    best_y0 = run_y0;
                    best_y1 = run_y1;
                }
                in_run = false;
            }
        }
        if in_run {
            let len = run_y1 - run_y0;
            let overlaps_safe = run_y1 >= safe_rect.y && run_y0 <= safe_rect.bottom();
            if overlaps_safe && len > best_len {
                best_len = len;
                best_y0 = run_y0;
                best_y1 = run_y1;
            }
        }

        if best_len < 12.0 {
            return (safe_rect.y, safe_rect.height);
        }
        let margin_y = (best_len * 0.045).clamp(2.0, 8.0);
        let mut eff_y0 = best_y0 + margin_y;
        let mut eff_y1 = best_y1 - margin_y;
        if col_cx >= safe_rect.x + half_w * 0.4 && col_cx <= safe_rect.right() - half_w * 0.4 {
            eff_y0 = eff_y0.min(safe_rect.y);
            eff_y1 = eff_y1.max(safe_rect.bottom());
        }
        let eff_h = (eff_y1 - eff_y0).max(12.0);
        (eff_y0, eff_h)
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_vertical_bubble(
    canvas: &mut RgbaImage,
    bubble: &BubbleRegion,
    canvas_dims: (u32, u32),
    orig_char_px: Option<f32>,
    text: &str,
    font: FontRef<'_>,
    ctx: &mut ScaleContext,
    scale_mul: f32,
    palette: TextPalette,
) {
    let chars: Vec<char> = text.chars().filter(|&c| c != '\r').collect();
    if chars.is_empty() {
        return;
    }

    let box_rect = &bubble.safe_rect;
    let contour_profile = ContourProfile::from_bubble(bubble);
    let (avail_l, avail_r) = contour_profile
        .as_ref()
        .map_or((box_rect.x, box_rect.right()), |p| p.core_horizontal_bounds(box_rect));
    let avail_w = (avail_r - avail_l).max(box_rect.width);
    let avail_cx = (avail_l + avail_r) * 0.5;

    let base_font_size = choose_vertical_font_size(
        box_rect,
        avail_l,
        avail_w,
        avail_cx,
        contour_profile.as_ref(),
        canvas_dims,
        orig_char_px,
        &chars,
    );
    let cell_h_solve = (base_font_size * VERTICAL_CELL_H_FACTOR).max(12.0);
    let (_, center_h) = contour_profile
        .as_ref()
        .map_or((box_rect.y, box_rect.height), |p| {
            p.column_y_span(avail_cx, base_font_size * 0.45, box_rect)
        });
    let max_rows = ((center_h / cell_h_solve).floor() as usize).max(1);
    let columns = split_balanced_columns(&chars, max_rows);

    let font_size = base_font_size * scale_mul;
    let cell_h = (font_size * VERTICAL_CELL_H_FACTOR).max(12.0);
    let col_step = (font_size * VERTICAL_COL_STEP_FACTOR).max(13.0);

    let total_w = columns.len() as f32 * col_step;
    // Start centered horizontally inside usable contour width, reading right-to-left.
    let group_right = (avail_cx + total_w * 0.5).min(avail_r);

    for (col_idx, col_chars) in columns.iter().enumerate() {
        let col_cx = group_right - (col_idx as f32 + 0.5) * col_step;
        let (col_box_y, col_box_h) = contour_profile
            .as_ref()
            .map_or((box_rect.y, box_rect.height), |p| {
                p.column_y_span(col_cx, base_font_size * 0.45, box_rect)
            });
        let col_h = col_chars.len() as f32 * cell_h;
        let start_y = col_box_y + ((col_box_h - col_h).max(0.0)) * 0.5;

        for (row_idx, &ch) in col_chars.iter().enumerate() {
            let cy = start_y + (row_idx as f32 + 0.5) * cell_h;
            let mapped = map_vertical_char(ch);
            let rotate_90 = needs_vertical_rotation(mapped);
            let (dx, dy) = vertical_punct_offset(mapped, font_size);
            draw_glyph_centered(
                canvas,
                font,
                ctx,
                mapped,
                font_size,
                col_cx + dx,
                cy + dy,
                rotate_90,
                palette,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_horizontal_bubble(
    canvas: &mut RgbaImage,
    bubble: &BubbleRegion,
    canvas_dims: (u32, u32),
    orig_char_px: Option<f32>,
    text: &str,
    font: FontRef<'_>,
    ctx: &mut ScaleContext,
    scale_mul: f32,
    palette: TextPalette,
) {
    let chars: Vec<char> = text.chars().filter(|&c| c != '\r').collect();
    if chars.is_empty() {
        return;
    }

    let box_rect = &bubble.safe_rect;
    let contour_profile = ContourProfile::from_bubble(bubble);
    let (avail_l, avail_r) = contour_profile
        .as_ref()
        .map_or((box_rect.x, box_rect.right()), |p| p.core_horizontal_bounds(box_rect));
    let avail_w = (avail_r - avail_l).max(box_rect.width);

    let base_font_size =
        choose_horizontal_font_size(box_rect, avail_w, canvas_dims, orig_char_px, &chars);
    let char_step_solve = (base_font_size * HORIZONTAL_CHAR_STEP_FACTOR).max(11.0);
    let max_cols = ((avail_w / char_step_solve).floor() as usize).max(1);
    let lines = split_balanced_columns(&chars, max_cols);

    let font_size = base_font_size * scale_mul;
    let char_step = (font_size * HORIZONTAL_CHAR_STEP_FACTOR).max(11.0);
    let line_step = (font_size * HORIZONTAL_LINE_STEP_FACTOR).max(13.0);

    let total_h = lines.len() as f32 * line_step;
    let start_y = box_rect.y + ((box_rect.height - total_h).max(0.0)) * 0.5;

    for (line_idx, line_chars) in lines.iter().enumerate() {
        let cy = start_y + (line_idx as f32 + 0.5) * line_step;
        let line_w = line_chars.len() as f32 * char_step;
        let start_x = avail_l + ((avail_w - line_w).max(0.0)) * 0.5;

        for (col_idx, &ch) in line_chars.iter().enumerate() {
            let cx = start_x + (col_idx as f32 + 0.5) * char_step;
            draw_glyph_centered(canvas, font, ctx, ch, font_size, cx, cy, false, palette);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn choose_vertical_font_size(
    box_rect: &Rect,
    avail_l: f32,
    avail_w: f32,
    avail_cx: f32,
    contour: Option<&ContourProfile>,
    canvas_dims: (u32, u32),
    orig_char_px: Option<f32>,
    chars: &[char],
) -> f32 {
    let page_scale = (canvas_dims.0.min(canvas_dims.1) as f32 / 850.0).clamp(0.75, 4.0);
    let non_ws_count = chars.iter().filter(|c| !c.is_whitespace()).count().max(1);
    let core_h = contour.map_or(box_rect.height, |p| p.column_y_span(avail_cx, 10.0, box_rect).1);
    let geo_cap = (avail_w / VERTICAL_COL_STEP_FACTOR).min(core_h / VERTICAL_CELL_H_FACTOR);
    let max_size = match orig_char_px {
        Some(orig) => {
            let target_cap = (orig * 1.32).max(18.0 * page_scale);
            target_cap.min(geo_cap).clamp(13.0, 88.0 * page_scale)
        }
        None => {
            let factor = if non_ws_count <= 4 { 0.56 } else { 0.42 };
            (avail_w.min(core_h) * factor)
                .min(geo_cap)
                .clamp(16.0, 68.0 * page_scale)
        }
    };

    let avail_r = avail_l + avail_w;
    let mut size = max_size;
    while size > 11.0 {
        let cell_h = size * VERTICAL_CELL_H_FACTOR;
        let col_step = size * VERTICAL_COL_STEP_FACTOR;
        let (_, center_h) = contour.map_or((box_rect.y, box_rect.height), |p| {
            p.column_y_span(avail_cx, size * 0.45, box_rect)
        });
        let max_rows = ((center_h / cell_h).floor() as usize).max(1);
        let cols = split_balanced_columns(chars, max_rows);
        let total_w = cols.len() as f32 * col_step;
        if total_w <= avail_w * 1.03 {
            let group_right = (avail_cx + total_w * 0.5).min(avail_r);
            let all_cols_fit = cols.iter().enumerate().all(|(col_idx, col_chars)| {
                let col_cx = group_right - (col_idx as f32 + 0.5) * col_step;
                let (_, col_h) = contour.map_or((box_rect.y, box_rect.height), |p| {
                    p.column_y_span(col_cx, size * 0.45, box_rect)
                });
                (col_chars.len() as f32 * cell_h) <= col_h * 1.03
            });
            if all_cols_fit {
                return size;
            }
        }
        size -= 0.75;
    }
    11.0
}

fn choose_horizontal_font_size(
    box_rect: &Rect,
    avail_w: f32,
    canvas_dims: (u32, u32),
    orig_char_px: Option<f32>,
    chars: &[char],
) -> f32 {
    let page_scale = (canvas_dims.0.min(canvas_dims.1) as f32 / 850.0).clamp(0.75, 4.0);
    let non_ws_count = chars.iter().filter(|c| !c.is_whitespace()).count().max(1);
    let geo_cap = (box_rect.height / HORIZONTAL_LINE_STEP_FACTOR).min(avail_w / HORIZONTAL_CHAR_STEP_FACTOR);
    let max_size = match orig_char_px {
        Some(orig) => {
            let target_cap = (orig * 1.32).max(18.0 * page_scale);
            target_cap.min(geo_cap).clamp(13.0, 88.0 * page_scale)
        }
        None => {
            let factor = if non_ws_count <= 4 { 0.56 } else { 0.42 };
            (avail_w.min(box_rect.height) * factor)
                .min(geo_cap)
                .clamp(16.0, 68.0 * page_scale)
        }
    };

    let mut size = max_size;
    while size > 11.0 {
        let char_step = size * HORIZONTAL_CHAR_STEP_FACTOR;
        let line_step = size * HORIZONTAL_LINE_STEP_FACTOR;
        let max_cols = ((avail_w / char_step).floor() as usize).max(1);
        let lines = split_balanced_columns(chars, max_cols);
        let max_line_len = lines.iter().map(Vec::len).max().unwrap_or(0);
        if (lines.len() as f32 * line_step) <= box_rect.height * 1.03
            && (max_line_len as f32 * char_step) <= avail_w * 1.03
        {
            return size;
        }
        size -= 0.75;
    }
    11.0
}

fn split_balanced_columns(chars: &[char], max_per_col: usize) -> Vec<Vec<char>> {
    let max_per_col = max_per_col.max(1);
    let mut cols: Vec<Vec<char>> = Vec::new();

    for segment in chars.split(|&c| c == '\n') {
        if segment.is_empty() {
            continue;
        }
        if segment.len() <= max_per_col {
            cols.push(segment.to_vec());
            continue;
        }

        let mut start = 0usize;
        let seg_len = segment.len();
        while start < seg_len {
            let rem = seg_len - start;
            if rem <= max_per_col {
                cols.push(segment[start..seg_len].to_vec());
                break;
            }
            let remaining_cols = rem.div_ceil(max_per_col).max(2);
            let min_len = rem.saturating_sub((remaining_cols - 1) * max_per_col).max(1);
            let max_len = max_per_col.min(rem - 1);
            let ideal_len = rem.div_ceil(remaining_cols).clamp(min_len, max_len);

            let win_lo = ideal_len.saturating_sub(2).max(min_len);
            let win_hi = (ideal_len + 1).min(max_len);
            let mut chosen_len = None;
            let mut best_dist = usize::MAX;
            for cand in win_lo..=win_hi {
                let end = start + cand;
                if is_break_after_punct(segment[end - 1])
                    && (end >= seg_len || !is_trailing_punct(segment[end]))
                {
                    let dist = cand.abs_diff(ideal_len);
                    if dist < best_dist {
                        best_dist = dist;
                        chosen_len = Some(cand);
                    }
                }
            }

            let mut len = chosen_len.unwrap_or(ideal_len);
            while start + len < seg_len && is_trailing_punct(segment[start + len]) {
                len += 1;
            }
            if len == rem {
                cols.push(segment[start..seg_len].to_vec());
                break;
            }
            cols.push(segment[start..start + len].to_vec());
            start += len;
        }
    }

    if cols.is_empty() {
        cols.push(Vec::new());
    }
    cols
}

fn is_break_after_punct(ch: char) -> bool {
    matches!(
        ch,
        '，' | '。' | '、' | '！' | '？' | '：' | '；' | '…' | '—' | '!' | '?' | ',' | '.' | ' '
    )
}

fn is_trailing_punct(ch: char) -> bool {
    matches!(
        ch,
        '，' | '。'
            | '、'
            | '！'
            | '？'
            | '：'
            | '；'
            | '…'
            | '—'
            | '」'
            | '』'
            | '”'
            | '’'
            | '）'
            | '】'
            | '》'
            | '!'
            | '?'
            | ','
            | '.'
    )
}

fn map_vertical_char(ch: char) -> char {
    match ch {
        '(' => '︵',
        ')' => '︶',
        '（' => '︵',
        '）' => '︶',
        '[' | '【' => '︻',
        ']' | '】' => '︼',
        '「' | '“' => '﹁',
        '」' | '”' => '﹂',
        '『' | '‘' => '﹃',
        '』' | '’' => '﹄',
        '《' => '︽',
        '》' => '︾',
        '〈' => '︿',
        '〉' => '﹀',
        _ => ch,
    }
}

fn needs_vertical_rotation(ch: char) -> bool {
    matches!(ch, '—' | '…' | '~' | '～' | '-' | '─')
}

fn vertical_punct_offset(ch: char, font_size: f32) -> (f32, f32) {
    match ch {
        '，' | '。' | '、' => (font_size * 0.18, -font_size * 0.18),
        _ => (0.0, 0.0),
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_glyph_centered(
    canvas: &mut RgbaImage,
    font: FontRef<'_>,
    ctx: &mut ScaleContext,
    ch: char,
    size: f32,
    cx: f32,
    cy: f32,
    rotate_90: bool,
    palette: TextPalette,
) {
    if ch.is_whitespace() {
        return;
    }
    let gid = font.charmap().map(ch);
    let mut scaler = ctx.builder(font).size(size).build();
    let Some(img) = Render::new(&[Source::Outline]).render(&mut scaler, gid) else {
        return;
    };
    if img.content != Content::Mask || img.placement.width == 0 || img.placement.height == 0 {
        return;
    }

    let gw = img.placement.width as i32;
    let gh = img.placement.height as i32;
    let (draw_w, draw_h) = if rotate_90 { (gh, gw) } else { (gw, gh) };
    let origin_x = (cx - draw_w as f32 * 0.5).round() as i32;
    let origin_y = (cy - draw_h as f32 * 0.5).round() as i32;

    if palette.draw_halo {
        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                if dx * dx + dy * dy <= 5 {
                    blit_mask(
                        canvas,
                        &img.data,
                        gw,
                        gh,
                        origin_x + dx,
                        origin_y + dy,
                        rotate_90,
                        palette.halo,
                    );
                }
            }
        }
    }

    blit_mask(
        canvas,
        &img.data,
        gw,
        gh,
        origin_x,
        origin_y,
        rotate_90,
        palette.fg,
    );
}

#[allow(clippy::too_many_arguments)]
fn blit_mask(
    canvas: &mut RgbaImage,
    mask: &[u8],
    gw: i32,
    gh: i32,
    origin_x: i32,
    origin_y: i32,
    rotate_90: bool,
    rgb: [u8; 3],
) {
    let (cw, ch) = canvas.dimensions();
    for sy in 0..gh {
        for sx in 0..gw {
            let alpha = mask[(sy * gw + sx) as usize];
            if alpha == 0 {
                continue;
            }
            let (tx, ty) = if rotate_90 {
                (origin_x + (gh - 1 - sy), origin_y + sx)
            } else {
                (origin_x + sx, origin_y + sy)
            };
            if tx < 0 || ty < 0 || tx >= cw as i32 || ty >= ch as i32 {
                continue;
            }
            let dst = canvas.get_pixel_mut(tx as u32, ty as u32);
            let a = f32::from(alpha) / 255.0;
            let inv = 1.0 - a;
            let r = (f32::from(rgb[0]) * a + f32::from(dst[0]) * inv).round() as u8;
            let g = (f32::from(rgb[1]) * a + f32::from(dst[1]) * inv).round() as u8;
            let b = (f32::from(rgb[2]) * a + f32::from(dst[2]) * inv).round() as u8;
            *dst = Rgba([r, g, b, 255]);
        }
    }
}
