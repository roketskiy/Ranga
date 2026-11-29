//! Bubble safe-area vertical/horizontal Chinese typesetting and RGBA compositing.

#![forbid(unsafe_code)]

use std::path::Path;
use std::path::PathBuf;

use image::DynamicImage;
use image::Rgba;
use image::RgbaImage;
use manga_core::BubbleKind;
use manga_core::BubbleRegion;
use manga_core::Rect;
use manga_core::TextOrientation;
use swash::FontRef;
use swash::scale::Render;
use swash::scale::ScaleContext;
use swash::scale::Source;
use swash::scale::image::Content;
use thiserror::Error;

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
    bytes: Vec<u8>,
    index: usize,
}

impl TypesetFont {
    /// Loads a CJK font from `explicit_path` or common OS font directories.
    pub fn load(explicit_path: Option<&Path>) -> Result<Self, TypesetError> {
        if let Some(path) = explicit_path
            && path.is_file()
        {
            let bytes = std::fs::read(path).map_err(|source| TypesetError::Io {
                path: path.to_path_buf(),
                source,
            })?;
            return Ok(Self { bytes, index: 0 });
        }

        let candidates = [
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\NotoSansSC-VF.ttf",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simsun.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/System/Library/Fonts/PingFang.ttc",
        ];

        for raw in candidates {
            let path = Path::new(raw);
            if path.is_file() {
                let bytes = std::fs::read(path).map_err(|source| TypesetError::Io {
                    path: path.to_path_buf(),
                    source,
                })?;
                if FontRef::from_index(&bytes, 0).is_some() {
                    return Ok(Self { bytes, index: 0 });
                }
            }
        }

        Err(TypesetError::FontNotFound(
            "Install Microsoft YaHei / SimHei / NotoSansSC or specify font_path".to_string(),
        ))
    }

    fn as_ref(&self) -> Option<FontRef<'_>> {
        FontRef::from_index(&self.bytes, self.index)
    }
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
        let orientation = bubble.layout_override.unwrap_or(
            if bubble.safe_rect.height >= bubble.safe_rect.width * 1.15 {
                TextOrientation::Vertical
            } else {
                TextOrientation::Horizontal
            },
        );
        let scale_mul = bubble.font_scale_override.unwrap_or(1.0).clamp(0.4, 2.5);
        let draw_halo = bubble.kind == BubbleKind::FreeText;

        match orientation {
            TextOrientation::Vertical => {
                draw_vertical_bubble(&mut canvas, &bubble.safe_rect, text, font_ref, &mut ctx, scale_mul, draw_halo);
            }
            TextOrientation::Horizontal => {
                draw_horizontal_bubble(&mut canvas, &bubble.safe_rect, text, font_ref, &mut ctx, scale_mul, draw_halo);
            }
        }
    }

    Ok(canvas)
}

fn draw_vertical_bubble(
    canvas: &mut RgbaImage,
    box_rect: &Rect,
    text: &str,
    font: FontRef<'_>,
    ctx: &mut ScaleContext,
    scale_mul: f32,
    draw_halo: bool,
) {
    let chars: Vec<char> = text.chars().filter(|&c| c != '\r').collect();
    if chars.is_empty() {
        return;
    }

    let font_size = choose_vertical_font_size(box_rect, &chars) * scale_mul;
    let cell_h = (font_size * 1.08).max(12.0);
    let col_step = (font_size * 1.24).max(14.0);
    let max_rows = ((box_rect.height / cell_h).floor() as usize).max(1);

    let columns = split_vertical_columns(&chars, max_rows);
    let total_w = columns.len() as f32 * col_step;
    // Start centered horizontally inside safe_rect, reading right-to-left.
    let group_right = (box_rect.center_x() + total_w * 0.5).min(box_rect.right());

    for (col_idx, col_chars) in columns.iter().enumerate() {
        let col_cx = group_right - (col_idx as f32 + 0.5) * col_step;
        let col_h = col_chars.len() as f32 * cell_h;
        let start_y = box_rect.y + ((box_rect.height - col_h).max(0.0)) * 0.5;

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
                draw_halo,
            );
        }
    }
}

fn draw_horizontal_bubble(
    canvas: &mut RgbaImage,
    box_rect: &Rect,
    text: &str,
    font: FontRef<'_>,
    ctx: &mut ScaleContext,
    scale_mul: f32,
    draw_halo: bool,
) {
    let chars: Vec<char> = text.chars().filter(|&c| c != '\r').collect();
    if chars.is_empty() {
        return;
    }

    let font_size = choose_horizontal_font_size(box_rect, &chars) * scale_mul;
    let char_step = (font_size * 1.04).max(11.0);
    let line_step = (font_size * 1.24).max(14.0);
    let max_cols = ((box_rect.width / char_step).floor() as usize).max(1);

    let lines = split_vertical_columns(&chars, max_cols);
    let total_h = lines.len() as f32 * line_step;
    let start_y = box_rect.y + ((box_rect.height - total_h).max(0.0)) * 0.5;

    for (line_idx, line_chars) in lines.iter().enumerate() {
        let cy = start_y + (line_idx as f32 + 0.5) * line_step;
        let line_w = line_chars.len() as f32 * char_step;
        let start_x = box_rect.x + ((box_rect.width - line_w).max(0.0)) * 0.5;

        for (col_idx, &ch) in line_chars.iter().enumerate() {
            let cx = start_x + (col_idx as f32 + 0.5) * char_step;
            draw_glyph_centered(canvas, font, ctx, ch, font_size, cx, cy, false, draw_halo);
        }
    }
}

fn choose_vertical_font_size(box_rect: &Rect, chars: &[char]) -> f32 {
    let max_size = (box_rect.width.min(box_rect.height) * 0.28).clamp(16.0, 34.0);
    let mut size = max_size;
    while size > 11.0 {
        let cell_h = size * 1.08;
        let col_step = size * 1.24;
        let max_rows = ((box_rect.height / cell_h).floor() as usize).max(1);
        let cols = split_vertical_columns(chars, max_rows);
        if (cols.len() as f32 * col_step) <= box_rect.width * 1.02 {
            return size;
        }
        size -= 1.5;
    }
    11.0
}

fn choose_horizontal_font_size(box_rect: &Rect, chars: &[char]) -> f32 {
    let max_size = (box_rect.width.min(box_rect.height) * 0.28).clamp(16.0, 34.0);
    let mut size = max_size;
    while size > 11.0 {
        let char_step = size * 1.04;
        let line_step = size * 1.24;
        let max_cols = ((box_rect.width / char_step).floor() as usize).max(1);
        let lines = split_vertical_columns(chars, max_cols);
        if (lines.len() as f32 * line_step) <= box_rect.height * 1.02 {
            return size;
        }
        size -= 1.5;
    }
    11.0
}

fn split_vertical_columns(chars: &[char], max_per_col: usize) -> Vec<Vec<char>> {
    let mut cols: Vec<Vec<char>> = Vec::new();
    let mut cur = Vec::new();
    for &ch in chars {
        if ch == '\n' {
            if !cur.is_empty() {
                cols.push(std::mem::take(&mut cur));
            }
            continue;
        }
        // Keep closing/pause punctuation attached to the end of the previous column/line.
        if cur.is_empty() && !cols.is_empty() && is_trailing_punct(ch) {
            if let Some(prev) = cols.last_mut() {
                prev.push(ch);
            }
            continue;
        }
        cur.push(ch);
        if cur.len() >= max_per_col {
            cols.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        cols.push(cur);
    }
    if cols.is_empty() {
        cols.push(Vec::new());
    }
    cols
}

fn is_trailing_punct(ch: char) -> bool {
    matches!(ch, '，' | '。' | '、' | '！' | '？' | '：' | '；' | '」' | '』' | '）' | '】' | '》' | '!' | '?' | ',' | '.')
}

fn map_vertical_char(ch: char) -> char {
    match ch {
        '(' => '︵',
        ')' => '︶',
        '（' => '︵',
        '）' => '︶',
        '[' | '【' => '︻',
        ']' | '】' => '︼',
        '「' => '﹁',
        '」' => '﹂',
        '『' => '﹃',
        '』' => '﹄',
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
    draw_halo: bool,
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

    if draw_halo {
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
                        [255, 255, 255],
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
        [18, 18, 22],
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
