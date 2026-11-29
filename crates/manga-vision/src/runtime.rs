//! ONNX Runtime dynamic library discovery, GPU execution provider setup, and HuggingFace model fetcher.

use std::io::Read;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Duration;

use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;

use crate::VisionError;

/// Resolved local paths for every vision ONNX model and dictionary file.
#[derive(Clone, Debug)]
pub struct ModelPaths {
    pub bubble_det: PathBuf,
    pub bubble_seg: PathBuf,
    pub ppocr_det: PathBuf,
    pub ppocr_cls: PathBuf,
    pub ppocr_rec: PathBuf,
    pub ppocr_dict: PathBuf,
    pub lama_inpaint: PathBuf,
}

impl ModelPaths {
    /// Builds expected paths under `models_dir`.
    #[must_use]
    pub fn under(models_dir: &Path) -> Self {
        Self {
            bubble_det: models_dir.join("bubble-det.onnx"),
            bubble_seg: models_dir.join("bubble-seg.onnx"),
            ppocr_det: models_dir.join("ppocrv5-server-det.onnx"),
            ppocr_cls: models_dir.join("ppocrv5-cls.onnx"),
            ppocr_rec: models_dir.join("ppocrv5-server-rec.onnx"),
            ppocr_dict: models_dir.join("ppocrv5_dict.txt"),
            lama_inpaint: models_dir.join("lama-manga-dynamic.onnx"),
        }
    }
}

/// Ensures all required vision models exist under `models_dir`, downloading missing files.
pub fn ensure_models(models_dir: &Path, proxy_url: Option<&str>) -> Result<ModelPaths, VisionError> {
    std::fs::create_dir_all(models_dir).map_err(|source| VisionError::Io {
        path: models_dir.to_path_buf(),
        source,
    })?;
    let paths = ModelPaths::under(models_dir);
    let specs: [(&Path, &str); 7] = [
        (
            &paths.bubble_det,
            "https://huggingface.co/ogkalu/comic-text-and-bubble-detector/resolve/main/detector_int8.onnx",
        ),
        (
            &paths.bubble_seg,
            "https://huggingface.co/NeuronCState/manga109-segmentation-bubble-onnx/resolve/main/best.onnx",
        ),
        (
            &paths.ppocr_det,
            "https://huggingface.co/bukuroo/PPOCRv5-ONNX/resolve/main/ppocrv5-server-det.onnx",
        ),
        (
            &paths.ppocr_cls,
            "https://huggingface.co/bukuroo/PPOCRv5-ONNX/resolve/main/ppocrv5-cls.onnx",
        ),
        (
            &paths.ppocr_rec,
            "https://huggingface.co/bukuroo/PPOCRv5-ONNX/resolve/main/ppocrv5-server-rec.onnx",
        ),
        (
            &paths.ppocr_dict,
            "https://huggingface.co/bukuroo/PPOCRv5-ONNX/resolve/main/ppocrv5_dict.txt",
        ),
        (
            &paths.lama_inpaint,
            "https://huggingface.co/ogkalu/lama-manga-onnx-dynamic/resolve/main/lama-manga-dynamic.onnx",
        ),
    ];

    for (dest, url) in specs {
        if !dest.exists() {
            download_file(url, dest, proxy_url)?;
        }
    }
    Ok(paths)
}

fn download_file(url: &str, dest: &Path, proxy_url: Option<&str>) -> Result<(), VisionError> {
    let mut builder = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(300)));
    if let Some(proxy_str) = proxy_url.filter(|s| !s.trim().is_empty()) {
        let proxy = ureq::Proxy::new(proxy_str)
            .map_err(|err| VisionError::Download(format!("Invalid proxy URL {proxy_str}: {err}")))?;
        builder = builder.proxy(Some(proxy));
    }
    let agent: ureq::Agent = builder.build().into();
    let resp = agent
        .get(url)
        .call()
        .map_err(|err| VisionError::Download(format!("GET {url}: {err}")))?;

    let tmp = dest.with_extension("download.tmp");
    let mut reader = resp.into_body().into_reader();
    let mut file = std::fs::File::create(&tmp).map_err(|source| VisionError::Io {
        path: tmp.clone(),
        source,
    })?;
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|err| VisionError::Download(format!("Read {url}: {err}")))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n]).map_err(|source| VisionError::Io {
            path: tmp.clone(),
            source,
        })?;
    }
    file.flush().map_err(|source| VisionError::Io {
        path: tmp.clone(),
        source,
    })?;
    drop(file);
    std::fs::rename(&tmp, dest).map_err(|source| VisionError::Io {
        path: dest.to_path_buf(),
        source,
    })?;
    Ok(())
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
    let env = ort::init_from(&dylib)?
        .with_name("ranga-vision")
        .with_execution_providers([
            ep::CUDA::default().build(),
            ep::DirectML::default().build(),
            ep::CPU::default().build(),
        ])
        .build()?;
    *guard = Some(env.clone());
    Ok(env)
}

/// Builds an ONNX session with CUDA, DirectML, and CPU fallback order.
pub fn build_session(env: &Environment, model_path: &Path) -> Result<Session, VisionError> {
    let session = Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| VisionError::Shape(e.to_string()))?
        .with_intra_threads(4)
        .map_err(|e| VisionError::Shape(e.to_string()))?
        .with_execution_providers([
            ep::CUDA::default().build(),
            ep::DirectML::default().build(),
            ep::CPU::default().build(),
        ])
        .map_err(|e| VisionError::Shape(e.to_string()))?
        .commit_from_file(model_path)?;
    Ok(session)
}

fn find_ort_dylib(models_dir: &Path) -> Result<PathBuf, VisionError> {
    #[cfg(target_os = "windows")]
    let lib_name = "onnxruntime.dll";
    #[cfg(target_os = "linux")]
    let lib_name = "libonnxruntime.so";
    #[cfg(target_os = "macos")]
    let lib_name = "libonnxruntime.dylib";

    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
        let candidate = PathBuf::from(&env_path);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }

    let mut candidates = vec![
        models_dir.join("runtime").join(lib_name),
        models_dir.join(lib_name),
    ];
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join(lib_name));
        candidates.push(dir.join("runtime").join(lib_name));
    }

    #[cfg(target_os = "windows")]
    {
        candidates.push(PathBuf::from(
            r"E:\Python312\Lib\site-packages\onnxruntime\capi\onnxruntime.dll",
        ));
        candidates.push(PathBuf::from(
            r"C:\Python312\Lib\site-packages\onnxruntime\capi\onnxruntime.dll",
        ));
        if let Ok(output) = std::process::Command::new("python")
            .args([
                "-c",
                "import onnxruntime, os; print(os.path.join(os.path.dirname(onnxruntime.__file__), 'capi', 'onnxruntime.dll'))",
            ])
            .output()
            && output.status.success()
        {
            let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !text.is_empty() {
                candidates.push(PathBuf::from(text));
            }
        }
    }

    for path in &candidates {
        if path.is_file() {
            return Ok(path.clone());
        }
    }

    Err(VisionError::RuntimeNotFound(format!(
        "Could not locate {lib_name}; set ORT_DYLIB_PATH or place it under {}/runtime/{lib_name}",
        models_dir.display()
    )))
}
