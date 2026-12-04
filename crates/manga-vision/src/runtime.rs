//! ONNX Runtime dynamic library discovery, GPU execution provider setup, and HuggingFace model fetcher.

use std::path::Path;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;

use ort::environment::Environment;
use ort::ep;
use ort::ep::ExecutionProvider;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;

use crate::VisionError;
use crate::deps::DependencyId;
use crate::deps::HfSourcePolicy;
use crate::deps::ensure_hf_model;
use crate::deps::model_rel_path;

/// Resolved local paths for every vision model file.
#[derive(Clone, Debug)]
pub struct ModelPaths {
    pub models_dir: PathBuf,
    pub bubble_det: PathBuf,
    pub bubble_seg: PathBuf,
    pub ppocr_det: PathBuf,
    pub ocr_vlm_model: PathBuf,
    pub ocr_vlm_mmproj: PathBuf,
    pub lama_inpaint: PathBuf,
}

impl ModelPaths {
    /// Builds expected paths under `models_dir` from the single dependency catalog.
    #[must_use]
    pub fn under(models_dir: &Path) -> Self {
        Self {
            models_dir: models_dir.to_path_buf(),
            bubble_det: models_dir.join(model_rel_path(DependencyId::BubbleDet)),
            bubble_seg: models_dir.join(model_rel_path(DependencyId::BubbleSeg)),
            ppocr_det: models_dir.join(model_rel_path(DependencyId::PpocrDet)),
            ocr_vlm_model: models_dir.join(model_rel_path(DependencyId::OcrVlmModel)),
            ocr_vlm_mmproj: models_dir.join(model_rel_path(DependencyId::OcrVlmMmproj)),
            lama_inpaint: models_dir.join(model_rel_path(DependencyId::LamaInpaint)),
        }
    }
}

/// Ensures all required vision models exist under `models_dir` and match manifest expectations.
pub fn ensure_models(
    models_dir: &Path,
    proxy_url: Option<&str>,
) -> Result<ModelPaths, VisionError> {
    std::fs::create_dir_all(models_dir).map_err(|source| VisionError::Io {
        path: models_dir.to_path_buf(),
        source,
    })?;
    let cancel = AtomicBool::new(false);
    for id in [
        DependencyId::BubbleDet,
        DependencyId::BubbleSeg,
        DependencyId::PpocrDet,
        DependencyId::OcrVlmModel,
        DependencyId::OcrVlmMmproj,
        DependencyId::LamaInpaint,
    ] {
        ensure_hf_model(
            id,
            models_dir,
            HfSourcePolicy::OfficialWithMirrorFallback,
            proxy_url,
            &cancel,
        )?;
    }
    Ok(ModelPaths::under(models_dir))
}

static CACHED_ORT_ENV: Mutex<Option<Environment>> = Mutex::new(None);

/// Discovers `onnxruntime.dll` (or shared library) and initializes the ONNX Runtime environment once per process.
pub fn init_ort_env(models_dir: &Path) -> Result<Environment, VisionError> {
    let mut guard = CACHED_ORT_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(existing) = guard.as_ref() {
        return Ok(existing.clone());
    }
    let dylib = find_ort_dylib(models_dir)?;
    #[cfg(target_os = "windows")]
    if let Some(dir) = dylib.parent()
        && dir.join("onnxruntime_providers_cuda.dll").is_file()
        && dir.join("cudnn64_9.dll").is_file()
    {
        // cuDNN loads additional DLLs by name, outside the provider's directory search.
        for name in ["nvrtc-builtins64_129.dll", "nvrtc64_120_0.dll"] {
            let path = dir.join(name);
            if path.is_file() {
                ort::util::preload_dylib(&path)
                    .map_err(|err| VisionError::Provider(format!("{}: {err}", path.display())))?;
            }
        }
        ep::cuda::preload_dylibs(None, Some(dir))?;
        for name in ["cudnn_engines_tensor_ir64_9.dll", "cudnn_ext64_9.dll"] {
            let path = dir.join(name);
            if path.is_file() {
                ort::util::preload_dylib(&path)
                    .map_err(|err| VisionError::Provider(format!("{}: {err}", path.display())))?;
            }
        }
    }
    let env = ort::init_from(&dylib)?.with_name("ranga-vision").build()?;
    eprintln!("ONNX Runtime: {}", dylib.display());
    *guard = Some(env.clone());
    Ok(env)
}

/// Builds a GPU-only ONNX session using CUDA or DirectML (no silent CPU fallback).
/// Set `RANGA_ORT_EP` to `cuda` or `directml` to require a specific GPU provider.
pub fn build_session(env: &Environment, model_path: &Path) -> Result<Session, VisionError> {
    let preference = std::env::var("RANGA_ORT_EP").unwrap_or_else(|_| "auto".to_string());
    if !matches!(preference.as_str(), "auto" | "cuda" | "directml") {
        return Err(VisionError::Provider(format!(
            "GPU execution provider is required (got RANGA_ORT_EP={preference}; expected auto, cuda or directml)"
        )));
    }
    let model = model_path
        .file_name()
        .unwrap_or(model_path.as_os_str())
        .to_string_lossy();
    let new_builder = || -> Result<_, VisionError> {
        Ok(Session::builder(env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(ort::Error::from)?
            .with_intra_threads(4)
            .map_err(ort::Error::from)?
            .with_log_id(&model)
            .map_err(ort::Error::from)?)
    };

    let gpu_providers = [
        (
            "cuda",
            ep::CUDA::is_available as fn() -> ort::Result<bool>,
            ep::CUDA::default()
                .with_arena_extend_strategy(ep::ArenaExtendStrategy::SameAsRequested)
                .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Heuristic)
                .build(),
        ),
        (
            "directml",
            ep::DirectML::is_available,
            ep::DirectML::default()
                .with_performance_preference(ep::directml::PerformancePreference::HighPerformance)
                .build(),
        ),
    ];
    let mut failures: Vec<String> = Vec::new();
    for (name, is_available, provider) in gpu_providers {
        if preference != "auto" && preference != name {
            continue;
        }
        if !is_available()? {
            failures.push(format!("{name}: unavailable in ONNX Runtime"));
            continue;
        }
        let mut builder = new_builder()?;
        if name == "directml" {
            builder = builder
                .with_memory_pattern(false)
                .map_err(ort::Error::from)?;
        }
        match provider.register(&mut builder) {
            Ok(()) => {
                let session = builder.commit_from_file(model_path)?;
                eprintln!("ONNX Runtime [{model}]: {} (GPU required)", provider.name());
                return Ok(session);
            }
            Err(err) => {
                failures.push(format!("{name}: {err}"));
            }
        }
    }

    Err(VisionError::Provider(format!(
        "{model}: GPU execution provider required, CPU fallback is disabled ({})",
        failures.join("; ")
    )))
}

fn find_ort_dylib(models_dir: &Path) -> Result<PathBuf, VisionError> {
    #[cfg(target_os = "windows")]
    let lib_name = "onnxruntime.dll";
    #[cfg(target_os = "linux")]
    let lib_name = "libonnxruntime.so";
    #[cfg(target_os = "macos")]
    let lib_name = "libonnxruntime.dylib";

    if let Some(env_path) = std::env::var_os("ORT_DYLIB_PATH") {
        let candidate = PathBuf::from(env_path);
        if candidate.is_file() {
            return Ok(candidate);
        }
        return Err(VisionError::RuntimeNotFound(format!(
            "ORT_DYLIB_PATH does not point to a file: {}",
            candidate.display()
        )));
    }

    let mut candidates = vec![
        models_dir.join("runtime").join(lib_name),
        models_dir.join(lib_name),
    ];
    #[cfg(target_os = "windows")]
    if std::env::var("RANGA_ORT_EP").as_deref() != Ok("directml") {
        candidates.insert(0, models_dir.join("runtime").join("cuda").join(lib_name));
    }
    if let Ok(exe) = std::env::current_exe() {
        for dir in exe.ancestors().skip(1).take(4) {
            #[cfg(target_os = "windows")]
            if std::env::var("RANGA_ORT_EP").as_deref() != Ok("directml") {
                candidates.push(
                    dir.join("models")
                        .join("runtime")
                        .join("cuda")
                        .join(lib_name),
                );
            }
            candidates.push(dir.join("models").join("runtime").join(lib_name));
            candidates.push(dir.join("runtime").join(lib_name));
            candidates.push(dir.join(lib_name));
        }
    }

    #[cfg(target_os = "windows")]
    {
        candidates.push(PathBuf::from(
            r"E:\Python312\Lib\site-packages\onnxruntime\capi\onnxruntime.dll",
        ));
        candidates.push(PathBuf::from(
            r"C:\Python312\Lib\site-packages\onnxruntime\capi\onnxruntime.dll",
        ));
    }

    for path in candidates {
        if path.is_file() {
            return Ok(path);
        }
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;

        let mut python = std::process::Command::new("python");
        python.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        if let Ok(output) = python
            .args([
                "-c",
                "import onnxruntime, os; print(os.path.join(os.path.dirname(onnxruntime.__file__), 'capi', 'onnxruntime.dll'))",
            ])
            .output()
            && output.status.success()
        {
            let path = PathBuf::from(String::from_utf8_lossy(&output.stdout).trim());
            if path.is_file() {
                return Ok(path);
            }
        }
    }

    Err(VisionError::RuntimeNotFound(format!(
        "Could not locate {lib_name}; set ORT_DYLIB_PATH or place it under {}/runtime/{lib_name}",
        models_dir.display()
    )))
}
