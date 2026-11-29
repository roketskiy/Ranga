//! Stage 4: Dual-mode text removal (clean interior solid fill + LaMa neural inpainting).

use image::DynamicImage;
use image::Rgb;
use image::RgbImage;
use manga_core::BubbleRegion;
use manga_core::InpaintMode;
use ndarray::Array4;
use ort::environment::Environment;
use ort::value::Tensor;

use crate::PageMaskSet;
use crate::VisionError;
use crate::runtime::ModelPaths;
use crate::runtime::build_session;

/// Removes detected Japanese text from `image` into an inpainted RGB image.
pub fn inpaint_page(
    env: &Environment,
    models: &ModelPaths,
    image: &DynamicImage,
    regions: &[BubbleRegion],
    masks: &PageMaskSet,
    enable_lama: bool,
    lama_pad: i32,
) -> Result<RgbImage, VisionError> {
    let mut lama_session = if enable_lama && models.lama_inpaint.is_file() {
        Some(build_session(env, &models.lama_inpaint)?)
    } else {
        None
    };
    inpaint_page_with_session(lama_session.as_mut(), image, regions, masks, lama_pad)
}

/// Removes detected Japanese text using an optional preloaded LaMa session.
pub fn inpaint_page_with_session(
    lama_session: Option<&mut ort::session::Session>,
    image: &DynamicImage,
    regions: &[BubbleRegion],
    masks: &PageMaskSet,
    lama_pad: i32,
) -> Result<RgbImage, VisionError> {
    let mut canvas = image.to_rgb8();
    let (img_w, img_h) = canvas.dimensions();

    let mut lama_regions: Vec<&BubbleRegion> = Vec::new();
    for region in regions {
        match region.inpaint_mode {
            InpaintMode::BubbleSolidFill { rgba } => {
                paint_solid_bubble(&mut canvas, region, masks.bubble_masks.get(&region.id), rgba);
            }
            InpaintMode::LamaInpaint => {
                lama_regions.push(region);
            }
        }
    }

    if !lama_regions.is_empty()
        && let Some(session) = lama_session
    {
        for region in lama_regions {
            run_lama_crop(
                session,
                &mut canvas,
                region,
                masks.bubble_masks.get(&region.id),
                img_w,
                img_h,
                lama_pad,
            )?;
        }
    } else {
        for region in lama_regions {
            paint_solid_bubble(
                &mut canvas,
                region,
                masks.bubble_masks.get(&region.id),
                [255, 255, 255, 255],
            );
        }
    }

    Ok(canvas)
}

fn paint_solid_bubble(
    canvas: &mut RgbImage,
    region: &BubbleRegion,
    mask: Option<&crate::BubbleMask>,
    rgba: [u8; 4],
) {
    let (img_w, img_h) = canvas.dimensions();
    let fill = Rgb([rgba[0], rgba[1], rgba[2]]);
    let pad = 4i32;
    let tight_pad = 2i32;
    let region_inner_x0 = (region.bbox.x + 4.0).floor().max(0.0) as u32;
    let region_inner_y0 = (region.bbox.y + 4.0).floor().max(0.0) as u32;
    let region_inner_x1 = (region.bbox.right() - 4.0).ceil().clamp(0.0, img_w as f32) as u32;
    let region_inner_y1 = (region.bbox.bottom() - 4.0).ceil().clamp(0.0, img_h as f32) as u32;

    for line in &region.lines {
        let x0 = (line.bbox.x.floor() as i32 - pad).max(0) as u32;
        let y0 = (line.bbox.y.floor() as i32 - pad).max(0) as u32;
        let x1 = (line.bbox.right().ceil() as i32 + pad).min(img_w as i32) as u32;
        let y1 = (line.bbox.bottom().ceil() as i32 + pad).min(img_h as i32) as u32;

        let tx0 = (line.bbox.x.floor() as i32 - tight_pad).max(0) as u32;
        let ty0 = (line.bbox.y.floor() as i32 - tight_pad).max(0) as u32;
        let tx1 = (line.bbox.right().ceil() as i32 + tight_pad).min(img_w as i32) as u32;
        let ty1 = (line.bbox.bottom().ceil() as i32 + tight_pad).min(img_h as i32) as u32;

        for py in y0..y1 {
            for px in x0..x1 {
                let in_mask = mask.is_none_or(|m| m.contains(px, py));
                let in_tight_region = px >= tx0
                    && px < tx1
                    && py >= ty0
                    && py < ty1
                    && px >= region_inner_x0
                    && px < region_inner_x1
                    && py >= region_inner_y0
                    && py < region_inner_y1;
                if !in_mask && !in_tight_region {
                    continue;
                }
                canvas.put_pixel(px, py, fill);
            }
        }
    }
}

fn run_lama_crop(
    session: &mut ort::session::Session,
    canvas: &mut RgbImage,
    region: &BubbleRegion,
    bubble_mask: Option<&crate::BubbleMask>,
    img_w: u32,
    img_h: u32,
    lama_pad: i32,
) -> Result<(), VisionError> {
    let context_pad = 48i32;
    let x0 = (region.bbox.x.floor() as i32 - context_pad).max(0) as u32;
    let y0 = (region.bbox.y.floor() as i32 - context_pad).max(0) as u32;
    let x1 = (region.bbox.right().ceil() as i32 + context_pad).min(img_w as i32) as u32;
    let y1 = (region.bbox.bottom().ceil() as i32 + context_pad).min(img_h as i32) as u32;
    let crop_w = x1.saturating_sub(x0).max(8);
    let crop_h = y1.saturating_sub(y0).max(8);

    // LaMa FFC downsamples 3x, so dimensions must be multiples of 8.
    let pad_w = crop_w.div_ceil(8) * 8;
    let pad_h = crop_h.div_ceil(8) * 8;

    let mut img_tensor = Array4::<f32>::zeros((1, 3, pad_h as usize, pad_w as usize));
    let mut mask_tensor = Array4::<f32>::zeros((1, 1, pad_h as usize, pad_w as usize));

    for py in 0..pad_h {
        let sy = (y0 + py.min(crop_h - 1)).min(img_h - 1);
        for px in 0..pad_w {
            let sx = (x0 + px.min(crop_w - 1)).min(img_w - 1);
            let Rgb([r, g, b]) = *canvas.get_pixel(sx, sy);
            img_tensor[[0, 0, py as usize, px as usize]] = f32::from(r) / 255.0;
            img_tensor[[0, 1, py as usize, px as usize]] = f32::from(g) / 255.0;
            img_tensor[[0, 2, py as usize, px as usize]] = f32::from(b) / 255.0;
        }
    }

    let line_pad = lama_pad.max(1) as f32;
    for line in &region.lines {
        let lx0 = ((line.bbox.x - line_pad).floor() as i32 - x0 as i32).max(0) as u32;
        let ly0 = ((line.bbox.y - line_pad).floor() as i32 - y0 as i32).max(0) as u32;
        let lx1 = ((line.bbox.right() + line_pad).ceil() as i32 - x0 as i32).min(crop_w as i32) as u32;
        let ly1 = ((line.bbox.bottom() + line_pad).ceil() as i32 - y0 as i32).min(crop_h as i32) as u32;
        for py in ly0..ly1 {
            for px in lx0..lx1 {
                if region.kind == manga_core::BubbleKind::Speech
                    && let Some(m) = bubble_mask
                    && !m.contains(x0 + px, y0 + py)
                {
                    continue;
                }
                mask_tensor[[0, 0, py as usize, px as usize]] = 1.0;
            }
        }
    }

    let img_val = Tensor::from_array(img_tensor)?;
    let mask_val = Tensor::from_array(mask_tensor.clone())?;
    let outputs = session.run(ort::inputs!["image" => img_val, "mask" => mask_val])?;
    let out = outputs["inpainted"].try_extract_array::<f32>()?;

    for py in 0..crop_h {
        for px in 0..crop_w {
            if mask_tensor[[0, 0, py as usize, px as usize]] <= 0.5 {
                continue;
            }
            let r = (out[[0, 0, py as usize, px as usize]].clamp(0.0, 1.0) * 255.0).round() as u8;
            let g = (out[[0, 1, py as usize, px as usize]].clamp(0.0, 1.0) * 255.0).round() as u8;
            let b = (out[[0, 2, py as usize, px as usize]].clamp(0.0, 1.0) * 255.0).round() as u8;
            canvas.put_pixel(x0 + px, y0 + py, Rgb([r, g, b]));
        }
    }

    Ok(())
}
