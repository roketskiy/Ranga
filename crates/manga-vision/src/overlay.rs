//! Diagnostic overlay renderer showing detected bubbles, safe typesetting boxes, and text lines.

use image::DynamicImage;
use image::Rgba;
use image::RgbaImage;
use manga_core::BubbleKind;
use manga_core::BubbleRegion;
use manga_core::Rect;

/// Renders a visual inspection RGBA image with bubble masks, safe boxes, and text line boxes.
#[must_use]
pub fn render_detection_overlay(image: &DynamicImage, regions: &[BubbleRegion]) -> RgbaImage {
    let mut rgba = image.to_rgba8();

    for region in regions {
        let bubble_color = match region.kind {
            BubbleKind::Speech => Rgba([32, 180, 255, 255]),
            BubbleKind::FreeText => Rgba([255, 110, 64, 255]),
        };
        draw_rect_outline(&mut rgba, &region.bbox, bubble_color, 3);
        if region.kind == BubbleKind::Speech {
            draw_rect_outline(&mut rgba, &region.safe_rect, Rgba([40, 210, 120, 255]), 2);
        }
        for line in &region.lines {
            let line_color = if line.is_furigana {
                Rgba([240, 70, 90, 255])
            } else {
                Rgba([255, 195, 30, 255])
            };
            draw_rect_outline(&mut rgba, &line.bbox, line_color, 2);
        }
    }

    rgba
}

fn draw_rect_outline(img: &mut RgbaImage, rect: &Rect, color: Rgba<u8>, thickness: i32) {
    let (w, h) = img.dimensions();
    let x0 = (rect.x.floor() as i32).clamp(0, w.saturating_sub(1) as i32);
    let y0 = (rect.y.floor() as i32).clamp(0, h.saturating_sub(1) as i32);
    let x1 = (rect.right().ceil() as i32).clamp(0, w.saturating_sub(1) as i32);
    let y1 = (rect.bottom().ceil() as i32).clamp(0, h.saturating_sub(1) as i32);

    for t in 0..thickness {
        let top = (y0 + t).min(y1);
        let bottom = (y1 - t).max(y0);
        let left = (x0 + t).min(x1);
        let right = (x1 - t).max(x0);

        for x in left..=right {
            img.put_pixel(x as u32, top as u32, color);
            img.put_pixel(x as u32, bottom as u32, color);
        }
        for y in top..=bottom {
            img.put_pixel(left as u32, y as u32, color);
            img.put_pixel(right as u32, y as u32, color);
        }
    }
}
