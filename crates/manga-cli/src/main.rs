//! CLI entrypoint and independent per-stage test interfaces for Ranga.

#![forbid(unsafe_code)]

use std::path::Path;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use manga_core::ArchiveFormat;
use manga_core::PageDocument;
use manga_core::PageStage;
use manga_core::PipelineConfig;
use manga_core::ProjectState;
use manga_core::TranslationBackend;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("archive-roundtrip") => cmd_archive_roundtrip(&args[2..]),
        Some("translate") => cmd_translate(&args[2..]),
        Some("export") => cmd_export(&args[2..]),
        Some("stage-bubbles") => cmd_stage_bubbles(&args[2..]),
        Some("stage-textloc") => cmd_stage_textloc(&args[2..]),
        Some("stage-ocr") => cmd_stage_ocr(&args[2..]),
        Some("stage-inpaint") => cmd_stage_inpaint(&args[2..]),
        Some("stage-translate") => cmd_stage_translate(&args[2..]),
        Some("stage-typeset") => cmd_stage_typeset(&args[2..]),
        Some("deps-check") => cmd_deps_check(&args[2..]),
        Some("deps-install") => cmd_deps_install(&args[2..]),
        _ => {
            print_usage();
            Ok(())
        }
    }
}

fn print_usage() {
    println!("ranga-cli 命令行与分阶段测试接口:");
    println!("  archive-roundtrip <input> <output>");
    println!(
        "  translate <input.(png|dir|zip|cbz)> <output.(dir|zip|cbz)> [remote_openai_base_url] [--quality smart|high|compact|lossless]"
    );
    println!(
        "  export <project.json> <output.(dir|zip|cbz)> [--quality smart|high|compact|lossless]"
    );
    println!("  stage-bubbles <image|page.json> <out_dir> [--thresh 0.45] [--no-yolo-seg]");
    println!("  stage-textloc <page.json|image> <out_dir> [--thresh 0.2] [--furigana-ratio 0.52]");
    println!("  stage-ocr <page.json|image> <out_dir>");
    println!("  stage-inpaint <page.json|image> <out_dir> [--no-lama] [--pad 6]");
    println!(
        "  stage-translate <page.json> <out_dir> [--backend local|remote] [--url URL] [--key KEY] [--model MODEL]"
    );
    println!("  stage-typeset <page.json> <out_dir> [--scale 1.0] [--font PATH]");
    println!("  deps-check [--models-dir DIR] [--flavor cuda|dml] [--no-translation]");
    println!(
        "  deps-install [--models-dir DIR] [--flavor cuda|dml] [--no-translation] [--hf-mirror] [--proxy URL]"
    );
}

fn cmd_archive_roundtrip(args: &[String]) -> anyhow::Result<()> {
    let input = PathBuf::from(
        args.first()
            .ok_or_else(|| anyhow::anyhow!("missing input path"))?,
    );
    let output = PathBuf::from(
        args.get(1)
            .ok_or_else(|| anyhow::anyhow!("missing output path"))?,
    );
    let work_dir = manga_core::resolve_project_root()
        .join("artifacts")
        .join("cli-work");
    let pages = manga_core::import_source(&input, &work_dir)?;
    let fmt = ArchiveFormat::from_output_path(&output);
    let written = manga_core::export_pages(&pages, &output, fmt)?;
    println!(
        "Imported {} pages, exported {} pages to {}",
        pages.len(),
        written,
        output.display()
    );
    Ok(())
}

fn parse_quality(args: &[String]) -> anyhow::Result<manga_core::ExportQuality> {
    use manga_core::ExportQuality;
    match args {
        [] => Ok(ExportQuality::default()),
        [flag, value] if flag == "--quality" => match value.as_str() {
            "smart" => Ok(ExportQuality::Smart),
            "high" => Ok(ExportQuality::High),
            "compact" => Ok(ExportQuality::Compact),
            "lossless" => Ok(ExportQuality::Lossless),
            _ => anyhow::bail!("未知导出画质：{value}"),
        },
        _ => anyhow::bail!("请使用 --quality smart|high|compact|lossless"),
    }
}

fn cmd_export(args: &[String]) -> anyhow::Result<()> {
    let [input, output, flags @ ..] = args else {
        anyhow::bail!("export <project.json> <output> [--quality smart|high|compact|lossless]");
    };
    let quality = parse_quality(flags)?;
    let project = manga_core::ProjectState::load_from_file(std::path::Path::new(input))?;
    let output = PathBuf::from(output);
    let fmt = ArchiveFormat::from_output_path(&output);
    let written =
        manga_core::export_pages_with_quality(&project.pages, &output, fmt, quality, |_| {})?;
    println!("Exported {written} pages to {}", output.display());
    Ok(())
}

fn cmd_translate(args: &[String]) -> anyhow::Result<()> {
    let input = PathBuf::from(
        args.first()
            .ok_or_else(|| anyhow::anyhow!("missing input path"))?,
    );
    let output = PathBuf::from(
        args.get(1)
            .ok_or_else(|| anyhow::anyhow!("missing output path"))?,
    );
    let remote_url = args.get(2).filter(|s| !s.starts_with("--")).cloned();
    let quality = parse_quality(&args[2 + usize::from(remote_url.is_some())..])?;
    let remote_key = std::env::var("RANGA_OPENAI_API_KEY").unwrap_or_default();
    let remote_model =
        std::env::var("RANGA_OPENAI_MODEL").unwrap_or_else(|_| "gpt-4o-mini".to_string());

    let stem = input
        .file_stem()
        .map_or_else(|| "manga".to_string(), |s| s.to_string_lossy().into_owned());
    let work_dir = manga_core::resolve_project_root()
        .join("artifacts")
        .join(format!("work_{stem}"));
    let pages = manga_core::import_source(&input, &work_dir.join("source"))?;
    let mut config = PipelineConfig {
        work_dir: work_dir.clone(),
        ..PipelineConfig::default()
    };
    if let Some(url) = remote_url {
        config.backend = TranslationBackend::RemoteOpenAi {
            base_url: url,
            api_key: remote_key,
            model: remote_model,
            temperature: 0.7,
        };
    }

    let mut project = ProjectState {
        title: input
            .file_stem()
            .map_or_else(|| "manga".to_string(), |s| s.to_string_lossy().into_owned()),
        input_path: Some(input),
        pages,
        config,
    };

    let cancel = AtomicBool::new(false);
    manga_pipeline::run_full_pipeline(&mut project, &cancel, |ev| {
        println!(
            "[Page {}/{}] {} (bubbles: {})",
            ev.page_index + 1,
            ev.total_pages,
            ev.stage.label_zh(),
            ev.page_snapshot.bubbles.len()
        );
    })?;

    project.save_to_file(&work_dir.join("project.json"))?;
    let fmt = ArchiveFormat::from_output_path(&output);
    let written =
        manga_core::export_pages_with_quality(&project.pages, &output, fmt, quality, |_| {})?;
    println!(
        "Exported {written} translated pages to {}",
        output.display()
    );
    print_page_summary(&project.pages);
    Ok(())
}

fn cmd_stage_bubbles(args: &[String]) -> anyhow::Result<()> {
    let (input, out_dir, flags) = parse_io_and_flags(args)?;
    let mut page = load_or_init_page(&input)?;
    let mut config = stage_config(&out_dir);
    if let Some(v) = flag_f32(&flags, "--thresh") {
        config.bubble_score_thresh = v;
    }
    if has_flag(&flags, "--no-yolo-seg") {
        config.use_yolo_bubble_seg = false;
    }

    let _rgba = manga_pipeline::stage_bubbles(&mut page, &config)?;
    let out_json = out_dir.join("stage1_bubbles.json");
    save_page_json(&page, &out_json)?;
    println!(
        "[Stage 1 气泡识别] 检测到 {} 个区域 -> JSON: {} | 叠加图: {}",
        page.bubbles.len(),
        out_json.display(),
        page.overlay_image_path
            .as_deref()
            .unwrap_or(Path::new("-"))
            .display()
    );
    for b in &page.bubbles {
        println!(
            "  #{} [{:?}] bbox=({:.0},{:.0},{:.0}x{:.0}) safe=({:.0},{:.0},{:.0}x{:.0}) mode={:?}",
            b.reading_order + 1,
            b.kind,
            b.bbox.x,
            b.bbox.y,
            b.bbox.width,
            b.bbox.height,
            b.safe_rect.x,
            b.safe_rect.y,
            b.safe_rect.width,
            b.safe_rect.height,
            b.inpaint_mode
        );
    }
    Ok(())
}

fn cmd_stage_textloc(args: &[String]) -> anyhow::Result<()> {
    let (input, out_dir, flags) = parse_io_and_flags(args)?;
    let mut page = load_or_init_page(&input)?;
    let mut config = stage_config(&out_dir);
    if let Some(v) = flag_f32(&flags, "--thresh") {
        config.text_det_thresh = v;
    }
    if let Some(v) = flag_f32(&flags, "--furigana-ratio") {
        config.furigana_width_ratio = v;
    }

    let _rgba = manga_pipeline::stage_text_loc(&mut page, &config)?;
    let out_json = out_dir.join("stage2_textloc.json");
    save_page_json(&page, &out_json)?;
    let total_lines: usize = page.bubbles.iter().map(|b| b.lines.len()).sum();
    let furigana_lines: usize = page
        .bubbles
        .iter()
        .flat_map(|b| &b.lines)
        .filter(|l| l.is_furigana)
        .count();
    println!(
        "[Stage 2 文字定位] 气泡 {} 个，文字行 {} 条（注音过滤 {} 条）-> JSON: {} | 叠加图: {}",
        page.bubbles.len(),
        total_lines,
        furigana_lines,
        out_json.display(),
        page.overlay_image_path
            .as_deref()
            .unwrap_or(Path::new("-"))
            .display()
    );
    for region in &page.bubbles {
        for line in &region.lines {
            let angle = line
                .angle_degrees
                .map_or_else(|| "未知".to_string(), |value| format!("{value:.1}°"));
            println!(
                "  区域 #{} 文字行 #{} [{:?}] 倾斜角: {angle}",
                region.id, line.id, line.orientation
            );
        }
    }
    Ok(())
}

fn cmd_stage_ocr(args: &[String]) -> anyhow::Result<()> {
    let (input, out_dir, _flags) = parse_io_and_flags(args)?;
    let mut page = load_or_init_page(&input)?;
    let config = stage_config(&out_dir);

    manga_pipeline::stage_ocr(&mut page, &config)?;
    let out_json = out_dir.join("stage3_ocr.json");
    save_page_json(&page, &out_json)?;
    println!(
        "[Stage 3 PaddleOCR-VL-manga] 识别完成 -> JSON: {}",
        out_json.display()
    );
    for b in &page.bubbles {
        println!(
            "  #{} [{:?}] JA={:?}",
            b.reading_order + 1,
            b.kind,
            b.source_ja
        );
    }
    Ok(())
}

fn cmd_stage_inpaint(args: &[String]) -> anyhow::Result<()> {
    let (input, out_dir, flags) = parse_io_and_flags(args)?;
    let mut page = load_or_init_page(&input)?;
    let mut config = stage_config(&out_dir);
    if has_flag(&flags, "--no-lama") {
        config.enable_lama_inpainting = false;
    }
    if let Some(v) = flag_i32(&flags, "--pad") {
        config.lama_mask_pad = v;
    }

    let _rgba = manga_pipeline::stage_inpaint(&mut page, &config)?;
    let out_json = out_dir.join("stage4_inpaint.json");
    save_page_json(&page, &out_json)?;
    println!(
        "[Stage 4 去字修补] 完成 -> JSON: {} | 底图: {}",
        out_json.display(),
        page.inpainted_image_path
            .as_deref()
            .unwrap_or(Path::new("-"))
            .display()
    );
    Ok(())
}

fn cmd_stage_translate(args: &[String]) -> anyhow::Result<()> {
    let (input, out_dir, flags) = parse_io_and_flags(args)?;
    let mut page = load_or_init_page(&input)?;
    let mut config = stage_config(&out_dir);

    if flag_str(&flags, "--backend").as_deref() == Some("remote") {
        let base_url = flag_str(&flags, "--url")
            .ok_or_else(|| anyhow::anyhow!("--backend remote requires --url"))?;
        let api_key = flag_str(&flags, "--key")
            .or_else(|| std::env::var("RANGA_OPENAI_API_KEY").ok())
            .unwrap_or_default();
        let model = flag_str(&flags, "--model").unwrap_or_else(|| "gpt-4o-mini".to_string());
        config.backend = TranslationBackend::RemoteOpenAi {
            base_url,
            api_key,
            model,
            temperature: 0.7,
        };
    }

    let _summary = manga_pipeline::stage_translate(&mut page, &config, None)?;
    let out_json = out_dir.join("stage5_translated.json");
    save_page_json(&page, &out_json)?;
    println!("[Stage 5 翻译] 完成 -> JSON: {}", out_json.display());
    for b in &page.bubbles {
        println!(
            "  #{} JA={:?} -> ZH={:?}",
            b.reading_order + 1,
            b.source_ja,
            b.translated_zh
        );
    }
    Ok(())
}

fn cmd_stage_typeset(args: &[String]) -> anyhow::Result<()> {
    let (input, out_dir, flags) = parse_io_and_flags(args)?;
    let mut page = load_or_init_page(&input)?;
    let mut config = stage_config(&out_dir);
    if let Some(scale) = flag_f32(&flags, "--scale") {
        config.default_font_scale = scale;
    }
    if let Some(font) = flag_str(&flags, "--font") {
        config.font_path = Some(PathBuf::from(font));
    }

    let _rgba = manga_pipeline::stage_typeset(&mut page, &config)?;
    let out_json = out_dir.join("stage6_typeset.json");
    save_page_json(&page, &out_json)?;
    println!(
        "[Stage 6 嵌字渲染] 完成 -> JSON: {} | 成图: {}",
        out_json.display(),
        page.rendered_image_path
            .as_deref()
            .unwrap_or(Path::new("-"))
            .display()
    );
    Ok(())
}

fn parse_io_and_flags(args: &[String]) -> anyhow::Result<(PathBuf, PathBuf, Vec<String>)> {
    let input = PathBuf::from(
        args.first()
            .ok_or_else(|| anyhow::anyhow!("missing input path"))?,
    );
    let out_dir = PathBuf::from(
        args.get(1)
            .ok_or_else(|| anyhow::anyhow!("missing out_dir path"))?,
    );
    std::fs::create_dir_all(&out_dir)?;
    let flags = args.get(2..).map(<[String]>::to_vec).unwrap_or_default();
    Ok((input, out_dir, flags))
}

fn load_or_init_page(input: &Path) -> anyhow::Result<PageDocument> {
    if input
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
    {
        let raw = std::fs::read_to_string(input)?;
        let doc: PageDocument = serde_json::from_str(&raw)?;
        return Ok(doc);
    }
    let (width, height) = image::image_dimensions(input)?;
    let name = input.file_name().map_or_else(
        || "page.png".to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    Ok(PageDocument {
        index: 0,
        name,
        width,
        height,
        stage: PageStage::Pending,
        source_image_path: input.to_path_buf(),
        ..PageDocument::default()
    })
}

fn save_page_json(page: &PageDocument, path: &Path) -> anyhow::Result<()> {
    let json = serde_json::to_string_pretty(page)?;
    std::fs::write(path, json)?;
    Ok(())
}

fn stage_config(out_dir: &Path) -> PipelineConfig {
    PipelineConfig {
        work_dir: out_dir.to_path_buf(),
        ..PipelineConfig::default()
    }
}

fn has_flag(flags: &[String], name: &str) -> bool {
    flags.iter().any(|f| f == name)
}

fn flag_str(flags: &[String], name: &str) -> Option<String> {
    flags
        .windows(2)
        .find(|pair| pair[0] == name)
        .map(|pair| pair[1].clone())
}

fn flag_f32(flags: &[String], name: &str) -> Option<f32> {
    flag_str(flags, name).and_then(|s| s.parse::<f32>().ok())
}

fn flag_i32(flags: &[String], name: &str) -> Option<i32> {
    flag_str(flags, name).and_then(|s| s.parse::<i32>().ok())
}

fn print_page_summary(pages: &[PageDocument]) {
    for page in pages {
        println!("--- Page {} ({}) ---", page.index + 1, page.name);
        for b in &page.bubbles {
            println!(
                "  #{} [{:?}] JA: {:?} -> ZH: {:?}",
                b.reading_order + 1,
                b.kind,
                b.source_ja,
                b.translated_zh
            );
        }
    }
}

fn parse_deps_opts(args: &[String]) -> (PathBuf, Option<manga_vision::deps::RuntimeFlavor>, bool) {
    let models_dir = flag_str(args, "--models-dir")
        .map(PathBuf::from)
        .unwrap_or_else(manga_core::resolve_default_models_dir);
    let flavor = flag_str(args, "--flavor").and_then(|v| match v.to_ascii_lowercase().as_str() {
        "cuda" => Some(manga_vision::deps::RuntimeFlavor::Cuda),
        "dml" | "directml" | "vulkan" => Some(manga_vision::deps::RuntimeFlavor::DirectMlVulkan),
        _ => None,
    });
    let include_translation = !has_flag(args, "--no-translation");
    (models_dir, flavor, include_translation)
}

fn cmd_deps_check(args: &[String]) -> anyhow::Result<()> {
    let (models_dir, flavor_override, include_translation) = parse_deps_opts(args);
    let report =
        manga_vision::deps::inspect_dependencies(&models_dir, flavor_override, include_translation);
    let needs_setup = manga_vision::deps::needs_initial_setup(&models_dir);
    let default_tr = manga_vision::deps::should_default_include_translation(&models_dir);
    println!(
        "models_dir={} recommended={:?} required_ready={} needs_setup={} default_include_translation={} nvidia_cuda={} vulkan={} vc_redist={}",
        report.models_dir.display(),
        report.recommended_flavor,
        report.required_ready(),
        needs_setup,
        default_tr,
        report.gpu.has_nvidia_cuda_driver,
        report.gpu.has_vulkan_driver,
        report.gpu.has_vc_redist
    );
    for item in &report.items {
        println!(
            "  [{:?}] {} ({}) -> {} ({}/{})",
            item.id,
            item.name,
            item.target_rel_path,
            item.status.label_zh(),
            item.downloaded_bytes,
            item.total_bytes
        );
    }
    Ok(())
}

fn cmd_deps_install(args: &[String]) -> anyhow::Result<()> {
    let (models_dir, flavor_override, include_translation) = parse_deps_opts(args);
    let initial =
        manga_vision::deps::inspect_dependencies(&models_dir, flavor_override, include_translation);
    let flavor = flavor_override.unwrap_or(initial.recommended_flavor);
    let hf_policy = if has_flag(args, "--hf-mirror") {
        manga_vision::deps::HfSourcePolicy::PreferMirror
    } else {
        manga_vision::deps::HfSourcePolicy::OfficialWithMirrorFallback
    };
    let proxy = match flag_str(args, "--proxy") {
        Some(p) if p.trim().is_empty() => None,
        Some(p) => Some(p),
        None => PipelineConfig::default().proxy_url,
    };
    let cancel = AtomicBool::new(false);
    let mut last_status: std::collections::HashMap<manga_vision::deps::DependencyId, String> =
        std::collections::HashMap::new();

    manga_vision::deps::download_dependencies(
        &models_dir,
        flavor,
        include_translation,
        hf_policy,
        proxy.as_deref(),
        &cancel,
        |ev| {
            let tag = format!(
                "{:?}:{}:{}",
                ev.id,
                ev.status.label_zh(),
                ev.active_source.as_deref().unwrap_or("")
            );
            let changed = last_status.get(&ev.id).is_none_or(|prev| prev != &tag)
                || matches!(
                    ev.status,
                    manga_vision::deps::DepItemStatus::Done
                        | manga_vision::deps::DepItemStatus::Extracting
                        | manga_vision::deps::DepItemStatus::Failed(_)
                );
            if changed {
                last_status.insert(ev.id, tag);
                println!(
                    "[{:?}] {} ({}/{}) source={}",
                    ev.id,
                    ev.status.label_zh(),
                    ev.downloaded_bytes,
                    ev.total_bytes,
                    ev.active_source.as_deref().unwrap_or("-")
                );
            }
        },
    )?;

    let final_report =
        manga_vision::deps::inspect_dependencies(&models_dir, Some(flavor), include_translation);
    println!(
        "DONE required_ready={} all_selected_ready={}",
        final_report.required_ready(),
        final_report.all_selected_ready()
    );
    Ok(())
}
