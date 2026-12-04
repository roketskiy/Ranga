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
use manga_core::Point;
use manga_core::Rect;
use manga_core::TextOrientation;
use swash::FontRef;
use swash::scale::Render;
use swash::scale::ScaleContext;
use swash::scale::Source;
use swash::scale::image::Content;
use swash::scale::image::Image;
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
    let canvas_dims = canvas.dimensions();
    let mut texts = Vec::new();

    for bubble in bubbles {
        let text = bubble.translated_zh.trim();
        if text.is_empty() || bubble.should_preserve_original() {
            continue;
        }
        texts.push(BubbleText::new(
            bubble,
            text,
            canvas_dims,
            font_ref,
            &mut ctx,
        ));
    }

    resolve_collisions(&mut texts, canvas_dims, font_ref, &mut ctx);

    for text in texts {
        let palette = choose_text_palette(&canvas, text.bubble);
        for glyph in text.layout.glyphs {
            glyph.draw(&mut canvas, palette);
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
const MIN_FONT_SIZE: f32 = 11.0;
const COLLISION_SCALE_STEP: f32 = 0.95;

fn resolve_collisions(
    texts: &mut [BubbleText<'_>],
    canvas_dims: (u32, u32),
    font: FontRef<'_>,
    ctx: &mut ScaleContext,
) {
    let page = Rect::new(0.0, 0.0, canvas_dims.0 as f32, canvas_dims.1 as f32);
    let mut candidates: Vec<Option<TextLayout>> = (0..texts.len()).map(|_| None).collect();
    let mut collisions = collision_pairs(texts, &candidates, &page);
    let mut affected = vec![false; texts.len()];
    let mut shrink = false;

    while !collisions.is_empty() {
        affected.fill(false);
        for &(left, right) in &collisions {
            affected[left] = true;
            affected[right] = true;
        }

        let mut size_changed = false;
        for (index, text) in texts.iter_mut().enumerate() {
            if !affected[index] {
                continue;
            }
            if shrink {
                if text.font_size <= MIN_FONT_SIZE {
                    continue;
                }
                text.font_size = (text.font_size * COLLISION_SCALE_STEP).max(MIN_FONT_SIZE);
                size_changed = true;
            }
            candidates[index] = text.try_relayout(shrink, font, ctx);
        }
        if shrink && !size_changed {
            break;
        }

        // Try both sides together. Discard moves that introduce a conflict with another bubble.
        loop {
            let next = collision_pairs(texts, &candidates, &page);
            let mut rejected = false;
            for &(left, right) in &next {
                if collisions.binary_search(&(left, right)).is_err() {
                    rejected |= candidates[left].take().is_some();
                    rejected |= candidates[right].take().is_some();
                }
            }
            if !rejected {
                collisions = next;
                break;
            }
        }

        for (text, candidate) in texts.iter_mut().zip(&mut candidates) {
            if let Some(layout) = candidate.take() {
                text.layout = layout;
            }
        }
        shrink = true;
    }
}

fn collision_pairs(
    texts: &[BubbleText<'_>],
    candidates: &[Option<TextLayout>],
    page: &Rect,
) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for (left, text) in texts.iter().enumerate() {
        if text.bubble.kind != BubbleKind::Speech {
            continue;
        }
        let layout = candidates[left].as_ref().unwrap_or(&text.layout);
        for (right, other) in texts.iter().enumerate().skip(left + 1) {
            if other.bubble.kind != BubbleKind::Speech {
                continue;
            }
            let other_layout = candidates[right].as_ref().unwrap_or(&other.layout);
            if layout.overlaps(other_layout, page) {
                pairs.push((left, right));
            }
        }
    }
    pairs
}

#[derive(Default)]
struct TextLayout {
    glyphs: Vec<PositionedGlyph>,
    bounds: Option<Rect>,
    occupied: Vec<Rect>,
}

impl TextLayout {
    fn finish_run(&mut self, first_glyph: usize, orientation: TextOrientation) {
        let Some(run) = self.glyphs[first_glyph..]
            .iter()
            .map(|glyph| glyph.bounds)
            .reduce(union)
        else {
            return;
        };
        if let Some(prev) = self.occupied.last() {
            // Between adjacent columns (or lines), shared rows (or columns) are also occupied.
            // This catches interleaving without filling the empty corners of the whole text block.
            let band = match orientation {
                TextOrientation::Vertical => Rect::new(
                    run.x.min(prev.x),
                    run.y.max(prev.y),
                    run.right().max(prev.right()) - run.x.min(prev.x),
                    run.bottom().min(prev.bottom()) - run.y.max(prev.y),
                ),
                TextOrientation::Horizontal => Rect::new(
                    run.x.max(prev.x),
                    run.y.min(prev.y),
                    run.right().min(prev.right()) - run.x.max(prev.x),
                    run.bottom().max(prev.bottom()) - run.y.min(prev.y),
                ),
            };
            if band.area() > 0.0 {
                self.occupied.push(band);
            }
        }
        self.occupied.push(run);
        self.bounds = Some(self.bounds.map_or(run, |bounds| union(bounds, run)));
    }

    fn overlaps(&self, other: &Self, page: &Rect) -> bool {
        let (Some(bounds), Some(other_bounds)) = (self.bounds, other.bounds) else {
            return false;
        };
        if bounds.intersection_area(&other_bounds) == 0.0 {
            return false;
        }
        self.occupied.iter().any(|left| {
            other.occupied.iter().any(|right| {
                left.x.max(right.x).max(page.x) < left.right().min(right.right()).min(page.right())
                    && left.y.max(right.y).max(page.y)
                        < left.bottom().min(right.bottom()).min(page.bottom())
            })
        })
    }
}

fn union(left: Rect, right: Rect) -> Rect {
    let x = left.x.min(right.x);
    let y = left.y.min(right.y);
    Rect::new(
        x,
        y,
        left.right().max(right.right()) - x,
        left.bottom().max(right.bottom()) - y,
    )
}

fn source_anchor(bubble: &BubbleRegion) -> Option<Point> {
    let bounds = bubble
        .lines
        .iter()
        .filter(|line| !line.is_furigana && line.bbox.width >= 6.0 && line.bbox.height >= 6.0)
        .map(|line| line.bbox)
        .filter(|line| {
            bubble.bbox.contains_center_of(line) || bubble.safe_rect.contains_center_of(line)
        })
        .reduce(union)?;
    Some(Point {
        x: bounds.center_x(),
        y: bounds.center_y(),
    })
}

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

    fn contains(&self, rect: &Rect) -> bool {
        let first = self.spans.partition_point(|span| span.0 < rect.y + 0.5);
        let mut last_y = rect.y - 1.5;
        for &(y, left, right) in &self.spans[first.saturating_sub(1)..] {
            if y - last_y > 2.0 || rect.x < left || rect.right() > right {
                return false;
            }
            if y >= rect.bottom() - 0.5 {
                return true;
            }
            last_y = y;
        }
        false
    }
}

struct BubbleText<'a> {
    bubble: &'a BubbleRegion,
    chars: Vec<char>,
    orientation: TextOrientation,
    contour: Option<ContourProfile>,
    avail_l: f32,
    avail_r: f32,
    base_font_size: f32,
    // The size being tried can be smaller than the last layout that fit the bubble.
    font_size: f32,
    layout: TextLayout,
}

impl<'a> BubbleText<'a> {
    fn new(
        bubble: &'a BubbleRegion,
        text: &str,
        canvas_dims: (u32, u32),
        font: FontRef<'_>,
        ctx: &mut ScaleContext,
    ) -> Self {
        let chars: Vec<char> = text.chars().filter(|&ch| ch != '\r').collect();
        let orientation = bubble
            .layout_override
            .unwrap_or_else(|| bubble.inferred_orientation());
        let scale_mul = bubble.font_scale_override.unwrap_or(1.0).clamp(0.4, 2.5);
        let contour = ContourProfile::from_bubble(bubble);
        let safe_rect = &bubble.safe_rect;
        let (avail_l, avail_r) = contour
            .as_ref()
            .map_or((safe_rect.x, safe_rect.right()), |p| {
                p.core_horizontal_bounds(safe_rect)
            });
        let avail_w = (avail_r - avail_l).max(safe_rect.width);
        let orig_char_px = estimate_source_char_size(bubble);
        let base_font_size = match orientation {
            TextOrientation::Vertical => choose_vertical_font_size(
                safe_rect,
                avail_l,
                avail_w,
                (avail_l + avail_r) * 0.5,
                contour.as_ref(),
                canvas_dims,
                orig_char_px,
                &chars,
            ),
            TextOrientation::Horizontal => {
                choose_horizontal_font_size(safe_rect, avail_w, canvas_dims, orig_char_px, &chars)
            }
        };
        let mut text = Self {
            bubble,
            chars,
            orientation,
            contour,
            avail_l,
            avail_r,
            base_font_size,
            font_size: base_font_size * scale_mul,
            layout: TextLayout::default(),
        };
        text.layout = text.layout_at(base_font_size, None, font, ctx);
        text
    }

    fn try_relayout(
        &self,
        shrink: bool,
        font: FontRef<'_>,
        ctx: &mut ScaleContext,
    ) -> Option<TextLayout> {
        let wrap_size = if shrink {
            self.base_font_size.min(self.font_size)
        } else {
            self.base_font_size
        };
        if let Some(anchor) = source_anchor(self.bubble) {
            let anchored = self.layout_at(wrap_size, Some(anchor), font, ctx);
            if self.fits(&anchored) {
                return Some(anchored);
            }
        }
        if shrink {
            let centered = self.layout_at(wrap_size, None, font, ctx);
            if self.fits(&centered) {
                return Some(centered);
            }
        }
        None
    }

    fn fits(&self, layout: &TextLayout) -> bool {
        let safe = &self.bubble.safe_rect;
        layout.glyphs.len() == self.layout.glyphs.len()
            && layout.glyphs.iter().all(|glyph| {
                let rect = &glyph.bounds;
                (rect.x >= safe.x
                    && rect.y >= safe.y
                    && rect.right() <= safe.right()
                    && rect.bottom() <= safe.bottom())
                    || self
                        .contour
                        .as_ref()
                        .is_some_and(|contour| contour.contains(rect))
            })
    }

    fn layout_at(
        &self,
        wrap_size: f32,
        anchor: Option<Point>,
        font: FontRef<'_>,
        ctx: &mut ScaleContext,
    ) -> TextLayout {
        match self.orientation {
            TextOrientation::Vertical => self.layout_vertical(wrap_size, anchor, font, ctx),
            TextOrientation::Horizontal => self.layout_horizontal(wrap_size, anchor, font, ctx),
        }
    }

    fn layout_vertical(
        &self,
        wrap_size: f32,
        anchor: Option<Point>,
        font: FontRef<'_>,
        ctx: &mut ScaleContext,
    ) -> TextLayout {
        let safe = &self.bubble.safe_rect;
        let avail_cx = (self.avail_l + self.avail_r) * 0.5;
        let cell_h_solve = (wrap_size * VERTICAL_CELL_H_FACTOR).max(12.0);
        let (_, center_h) = self.contour.as_ref().map_or((safe.y, safe.height), |p| {
            p.column_y_span(avail_cx, wrap_size * 0.45, safe)
        });
        let max_rows = ((center_h / cell_h_solve).floor() as usize).max(1);
        let columns = split_balanced_columns(&self.chars, max_rows);

        let font_size = self.font_size;
        let cell_h = (font_size * VERTICAL_CELL_H_FACTOR).max(12.0);
        let col_step = (font_size * VERTICAL_COL_STEP_FACTOR).max(13.0);
        let total_w = columns.len() as f32 * col_step;
        let group_right = anchor.map_or_else(
            || (avail_cx + total_w * 0.5).min(self.avail_r),
            |anchor| {
                (anchored_start(anchor.x, total_w, self.avail_l, self.avail_r - self.avail_l)
                    + total_w)
                    .min(self.avail_r)
            },
        );
        let half_glyph_width = wrap_size * 0.45;
        let mut layout = TextLayout::default();

        for (col_idx, col_chars) in columns.iter().enumerate() {
            let col_cx = group_right - (col_idx as f32 + 0.5) * col_step;
            let (col_box_y, col_box_h) = self.contour.as_ref().map_or((safe.y, safe.height), |p| {
                p.column_y_span(col_cx, half_glyph_width, safe)
            });
            let col_h = col_chars.len() as f32 * cell_h;
            let start_y = anchor.map_or_else(
                || col_box_y + ((col_box_h - col_h).max(0.0)) * 0.5,
                |anchor| anchored_start(anchor.y, col_h, col_box_y, col_box_h),
            );
            let first_glyph = layout.glyphs.len();

            for (row_idx, &ch) in col_chars.iter().enumerate() {
                let cy = start_y + (row_idx as f32 + 0.5) * cell_h;
                let mapped = map_vertical_char(ch);
                let (dx, dy) = vertical_punct_offset(mapped, font_size);
                layout.glyphs.extend(rasterize_glyph(
                    font,
                    ctx,
                    mapped,
                    font_size,
                    Point {
                        x: col_cx + dx,
                        y: cy + dy,
                    },
                    needs_vertical_rotation(mapped),
                ));
            }
            layout.finish_run(first_glyph, self.orientation);
        }
        layout
    }

    fn layout_horizontal(
        &self,
        wrap_size: f32,
        anchor: Option<Point>,
        font: FontRef<'_>,
        ctx: &mut ScaleContext,
    ) -> TextLayout {
        let safe = &self.bubble.safe_rect;
        let avail_w = (self.avail_r - self.avail_l).max(safe.width);
        let char_step_solve = (wrap_size * HORIZONTAL_CHAR_STEP_FACTOR).max(11.0);
        let max_cols = ((avail_w / char_step_solve).floor() as usize).max(1);
        let lines = split_balanced_columns(&self.chars, max_cols);

        let font_size = self.font_size;
        let char_step = (font_size * HORIZONTAL_CHAR_STEP_FACTOR).max(11.0);
        let line_step = (font_size * HORIZONTAL_LINE_STEP_FACTOR).max(13.0);
        let total_h = lines.len() as f32 * line_step;
        let start_y = anchor.map_or_else(
            || safe.y + ((safe.height - total_h).max(0.0)) * 0.5,
            |anchor| anchored_start(anchor.y, total_h, safe.y, safe.height),
        );
        let mut layout = TextLayout::default();

        for (line_idx, line_chars) in lines.iter().enumerate() {
            let cy = start_y + (line_idx as f32 + 0.5) * line_step;
            let line_w = line_chars.len() as f32 * char_step;
            let start_x = anchor.map_or_else(
                || self.avail_l + ((avail_w - line_w).max(0.0)) * 0.5,
                |anchor| anchored_start(anchor.x, line_w, self.avail_l, avail_w),
            );
            let first_glyph = layout.glyphs.len();

            for (col_idx, &ch) in line_chars.iter().enumerate() {
                let cx = start_x + (col_idx as f32 + 0.5) * char_step;
                layout.glyphs.extend(rasterize_glyph(
                    font,
                    ctx,
                    ch,
                    font_size,
                    Point { x: cx, y: cy },
                    false,
                ));
            }
            layout.finish_run(first_glyph, self.orientation);
        }
        layout
    }
}

fn anchored_start(center: f32, extent: f32, start: f32, available: f32) -> f32 {
    (center - extent * 0.5).clamp(start, start + (available - extent).max(0.0))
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
    let core_h = contour.map_or(box_rect.height, |p| {
        p.column_y_span(avail_cx, 10.0, box_rect).1
    });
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
    while size > MIN_FONT_SIZE {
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
    MIN_FONT_SIZE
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
    let geo_cap =
        (box_rect.height / HORIZONTAL_LINE_STEP_FACTOR).min(avail_w / HORIZONTAL_CHAR_STEP_FACTOR);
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
    while size > MIN_FONT_SIZE {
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
    MIN_FONT_SIZE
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
            let min_len = rem
                .saturating_sub((remaining_cols - 1) * max_per_col)
                .max(1);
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

struct PositionedGlyph {
    image: Image,
    bounds: Rect,
    rotate_90: bool,
}

fn rasterize_glyph(
    font: FontRef<'_>,
    ctx: &mut ScaleContext,
    ch: char,
    size: f32,
    center: Point,
    rotate_90: bool,
) -> Option<PositionedGlyph> {
    if ch.is_whitespace() {
        return None;
    }
    let gid = font.charmap().map(ch);
    let mut scaler = ctx.builder(font).size(size).build();
    let image = Render::new(&[Source::Outline]).render(&mut scaler, gid)?;
    let width = image.placement.width as f32;
    let height = image.placement.height as f32;
    if image.content != Content::Mask || width == 0.0 || height == 0.0 {
        return None;
    }
    let (draw_w, draw_h) = if rotate_90 {
        (height, width)
    } else {
        (width, height)
    };
    let origin_x = (center.x - draw_w * 0.5).round() as i32;
    let origin_y = (center.y - draw_h * 0.5).round() as i32;
    Some(PositionedGlyph {
        image,
        bounds: Rect::new(origin_x as f32, origin_y as f32, draw_w, draw_h),
        rotate_90,
    })
}

impl PositionedGlyph {
    fn draw(&self, canvas: &mut RgbaImage, palette: TextPalette) {
        if palette.draw_halo {
            for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    if dx * dx + dy * dy <= 5 {
                        self.blit_mask(canvas, dx, dy, palette.halo);
                    }
                }
            }
        }
        self.blit_mask(canvas, 0, 0, palette.fg);
    }

    fn blit_mask(&self, canvas: &mut RgbaImage, dx: i32, dy: i32, rgb: [u8; 3]) {
        let origin_x = self.bounds.x as i32 + dx;
        let origin_y = self.bounds.y as i32 + dy;
        let gw = self.image.placement.width as i32;
        let gh = self.image.placement.height as i32;
        let (cw, ch) = canvas.dimensions();
        for sy in 0..gh {
            for sx in 0..gw {
                let alpha = self.image.data[(sy * gw + sx) as usize];
                if alpha == 0 {
                    continue;
                }
                let (tx, ty) = if self.rotate_90 {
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
}
