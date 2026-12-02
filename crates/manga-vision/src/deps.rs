//! Runtime and model dependency inspection, multi-source resumable downloading, and archive extraction.

use std::fs::File;
use std::fs::OpenOptions;
use std::io::Read;
use std::io::Seek;
use std::io::SeekFrom;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use zip::ZipArchive;

use crate::VisionError;
use crate::runtime::ModelPaths;

/// Hardware acceleration flavor for ONNX Runtime and `llama-server`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeFlavor {
    /// NVIDIA CUDA 12.9 + cuDNN 9 + ONNX Runtime GPU + llama.cpp CUDA.
    Cuda,
    /// Cross-vendor DirectML (ONNX Runtime) + Vulkan (`llama-server`).
    DirectMlVulkan,
}

impl RuntimeFlavor {
    /// Human-readable Chinese label for UI selectors.
    #[must_use]
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Cuda => "CUDA 12 加速（推荐 N 卡）",
            Self::DirectMlVulkan => "DirectML + Vulkan（通用显卡）",
        }
    }
}

/// Source selection policy for HuggingFace model weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HfSourcePolicy {
    /// Try official `huggingface.co` first, automatically switching to `hf-mirror.com` on failure.
    OfficialWithMirrorFallback,
    /// Try `hf-mirror.com` first, falling back to `huggingface.co` if needed.
    PreferMirror,
}

impl HfSourcePolicy {
    /// All selectable HuggingFace source policies.
    pub const ALL: [Self; 2] = [Self::OfficialWithMirrorFallback, Self::PreferMirror];

    /// Human-readable Chinese label for the setup UI.
    #[must_use]
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::OfficialWithMirrorFallback => "官方优先（失败切 HF 镜像）",
            Self::PreferMirror => "优先 HF 镜像（hf-mirror.com）",
        }
    }
}

/// Logical dependency group shown in the setup checklist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DependencyCategory {
    CudaRuntime,
    Framework,
    VisionModels,
    TranslationModel,
}

impl DependencyCategory {
    /// Human-readable Chinese group heading.
    #[must_use]
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::CudaRuntime => "CUDA 运行库",
            Self::Framework => "模型推理框架",
            Self::VisionModels => "视觉与 OCR 模型权重",
            Self::TranslationModel => "本地翻译模型（可选）",
        }
    }
}

/// Unique identifier for every managed dependency unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DependencyId {
    CudaRuntime,
    Cudnn9,
    OrtCuda,
    LlamaCuda,
    OrtDirectMl,
    LlamaVulkan,
    BubbleDet,
    BubbleSeg,
    PpocrDet,
    OcrVlmModel,
    OcrVlmMmproj,
    LamaInpaint,
    HyMt3Translate,
}

/// Lifecycle state of one dependency item.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DepItemStatus {
    Present,
    Missing,
    Skipped,
    Downloading,
    Extracting,
    Done,
    Failed(String),
}

impl DepItemStatus {
    /// Returns whether this item is satisfied without further download.
    #[must_use]
    pub fn is_satisfied(&self) -> bool {
        matches!(self, Self::Present | Self::Skipped | Self::Done)
    }

    /// Short Chinese status text for UI badges.
    #[must_use]
    pub fn label_zh(&self) -> &'static str {
        match self {
            Self::Present => "已就绪",
            Self::Missing => "缺失",
            Self::Skipped => "已跳过",
            Self::Downloading => "下载中",
            Self::Extracting => "解压中",
            Self::Done => "已完成",
            Self::Failed(_) => "失败",
        }
    }
}

/// Detected host GPU and system runtime capabilities.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SystemGpuInfo {
    pub has_nvidia_cuda_driver: bool,
    pub has_vulkan_driver: bool,
    pub has_vc_redist: bool,
}

/// Inspectable and updatable status of a single dependency item.
#[derive(Clone, Debug)]
pub struct DepItemState {
    pub id: DependencyId,
    pub category: DependencyCategory,
    pub name: &'static str,
    pub description: &'static str,
    pub target_rel_path: &'static str,
    pub optional: bool,
    pub expected_bytes: u64,
    pub status: DepItemStatus,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub speed_bps: u64,
    pub active_source: Option<String>,
}

/// Complete dependency inspection snapshot for `models_dir`.
#[derive(Clone, Debug)]
pub struct DependencyReport {
    pub models_dir: PathBuf,
    pub gpu: SystemGpuInfo,
    pub recommended_flavor: RuntimeFlavor,
    pub items: Vec<DepItemState>,
}

impl DependencyReport {
    /// Returns whether all required (non-optional) dependencies are ready.
    #[must_use]
    pub fn required_ready(&self) -> bool {
        self.items
            .iter()
            .filter(|item| !item.optional)
            .all(|item| item.status.is_satisfied())
    }

    /// Returns whether every selected item (including selected optional translation) is ready.
    #[must_use]
    pub fn all_selected_ready(&self) -> bool {
        self.items.iter().all(|item| item.status.is_satisfied())
    }

    /// Computes total missing/remaining bytes and downloaded bytes across active items.
    #[must_use]
    pub fn aggregate_progress(&self) -> (u64, u64) {
        let mut done: u64 = 0;
        let mut total: u64 = 0;
        for item in &self.items {
            if matches!(item.status, DepItemStatus::Skipped) {
                continue;
            }
            let item_total = item.total_bytes.max(item.expected_bytes);
            total = total.saturating_add(item_total);
            let item_done = match item.status {
                DepItemStatus::Present | DepItemStatus::Done => item_total,
                DepItemStatus::Downloading | DepItemStatus::Extracting => {
                    item.downloaded_bytes.min(item_total)
                }
                DepItemStatus::Missing | DepItemStatus::Failed(_) | DepItemStatus::Skipped => {
                    item.downloaded_bytes.min(item_total)
                }
            };
            done = done.saturating_add(item_done);
        }
        (done, total)
    }
}

/// Real-time per-item download progress update emitted during installation.
#[derive(Clone, Debug)]
pub struct DepProgressEvent {
    pub id: DependencyId,
    pub status: DepItemStatus,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub speed_bps: u64,
    pub active_source: Option<String>,
}

#[derive(Clone, Copy)]
enum ArchiveExtractKind {
    CudaWheel,
    OrtGpuWheel,
    OrtDirectMlWheel,
    LlamaCudaZip,
    LlamaVulkanZip,
}

struct WheelSpec {
    filename: &'static str,
    url: &'static str,
    expected_bytes: u64,
    kind: ArchiveExtractKind,
}

struct HfModelSpec {
    id: DependencyId,
    name: &'static str,
    description: &'static str,
    rel_path: &'static str,
    url: &'static str,
    expected_bytes: u64,
    optional: bool,
}

const CUDA_RUNTIME_WHEELS: [WheelSpec; 4] = [
    WheelSpec {
        filename: "nvidia_cuda_runtime_cu12-12.9.79-py3-none-win_amd64.whl",
        url: "https://files.pythonhosted.org/packages/59/df/e7c3a360be4f7b93cee39271b792669baeb3846c58a4df6dfcf187a7ffab/nvidia_cuda_runtime_cu12-12.9.79-py3-none-win_amd64.whl",
        expected_bytes: 3_591_604,
        kind: ArchiveExtractKind::CudaWheel,
    },
    WheelSpec {
        filename: "nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl",
        url: "https://files.pythonhosted.org/packages/20/e2/fc9a0e985249d873150276d5afb02e39a66817fedbf1a385724393e505ed/nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl",
        expected_bytes: 553_162_896,
        kind: ArchiveExtractKind::CudaWheel,
    },
    WheelSpec {
        filename: "nvidia_cufft_cu12-11.4.1.4-py3-none-win_amd64.whl",
        url: "https://files.pythonhosted.org/packages/20/ee/29955203338515b940bd4f60ffdbc073428f25ef9bfbce44c9a066aedc5c/nvidia_cufft_cu12-11.4.1.4-py3-none-win_amd64.whl",
        expected_bytes: 200_067_309,
        kind: ArchiveExtractKind::CudaWheel,
    },
    WheelSpec {
        filename: "nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-win_amd64.whl",
        url: "https://files.pythonhosted.org/packages/52/de/823919be3b9d0ccbf1f784035423c5f18f4267fb0123558d58b813c6ec86/nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-win_amd64.whl",
        expected_bytes: 76_408_187,
        kind: ArchiveExtractKind::CudaWheel,
    },
];

const CUDNN_WHEEL: WheelSpec = WheelSpec {
    filename: "nvidia_cudnn_cu12-9.23.2.1-py3-none-win_amd64.whl",
    url: "https://files.pythonhosted.org/packages/9b/93/b37f3a0fe29b1ae3bbb42c22cc25cb152971bb400a589cade336bdf5f4f3/nvidia_cudnn_cu12-9.23.2.1-py3-none-win_amd64.whl",
    expected_bytes: 689_997_647,
    kind: ArchiveExtractKind::CudaWheel,
};

const ORT_CUDA_WHEEL: WheelSpec = WheelSpec {
    filename: "onnxruntime_gpu-1.26.0-cp311-cp311-win_amd64.whl",
    url: "https://files.pythonhosted.org/packages/ef/26/a417b7a1cdbbf56a389bfcd399255be23f30e5721e3e519472fe8dde9c99/onnxruntime_gpu-1.26.0-cp311-cp311-win_amd64.whl",
    expected_bytes: 226_539_455,
    kind: ArchiveExtractKind::OrtGpuWheel,
};

const ORT_DML_WHEEL: WheelSpec = WheelSpec {
    filename: "onnxruntime_directml-1.24.4-cp311-cp311-win_amd64.whl",
    url: "https://files.pythonhosted.org/packages/be/90/99566dc6398028e7691a5b12720fd85f757a0901818b84599d28abb3f085/onnxruntime_directml-1.24.4-cp311-cp311-win_amd64.whl",
    expected_bytes: 25_106_000,
    kind: ArchiveExtractKind::OrtDirectMlWheel,
};

const LLAMA_CUDA_ZIP: WheelSpec = WheelSpec {
    filename: "llama-b12843-bin-win-cuda-12.4-x64.zip",
    url: "https://github.com/ggml-org/llama.cpp/releases/download/b12843/llama-b12843-bin-win-cuda-12.4-x64.zip",
    expected_bytes: 371_649_992,
    kind: ArchiveExtractKind::LlamaCudaZip,
};

const LLAMA_VULKAN_ZIP: WheelSpec = WheelSpec {
    filename: "llama-b12843-bin-win-vulkan-x64.zip",
    url: "https://github.com/ggml-org/llama.cpp/releases/download/b12843/llama-b12843-bin-win-vulkan-x64.zip",
    expected_bytes: 39_399_534,
    kind: ArchiveExtractKind::LlamaVulkanZip,
};

const HF_MODEL_SPECS: [HfModelSpec; 7] = [
    HfModelSpec {
        id: DependencyId::BubbleDet,
        name: "气泡检测模型 (RT-DETR)",
        description: "识别漫画对话框与框外文本区域",
        rel_path: "bubble-det.onnx",
        url: "https://huggingface.co/ogkalu/comic-text-and-bubble-detector/resolve/main/detector.onnx",
        expected_bytes: 168_481_531,
        optional: false,
    },
    HfModelSpec {
        id: DependencyId::BubbleSeg,
        name: "气泡轮廓分割模型 (YOLO-Seg)",
        description: "提取气泡内部掩膜与安全排版框",
        rel_path: "bubble-seg.onnx",
        url: "https://huggingface.co/NeuronCState/manga109-segmentation-bubble-onnx/resolve/main/best.onnx",
        expected_bytes: 12_509_314,
        optional: false,
    },
    HfModelSpec {
        id: DependencyId::PpocrDet,
        name: "文字行定位模型 (PP-OCRv6)",
        description: "定位精细文字行并分离注音假名",
        rel_path: "ppocrv6-manga-det.onnx",
        url: "https://huggingface.co/Kellenok/PP-OCRv6_manga/resolve/d65838996a00ef6b1c73ca3a700d7a8c5fbbef8a/det/manga_det.onnx",
        expected_bytes: 1_816_958,
        optional: false,
    },
    HfModelSpec {
        id: DependencyId::OcrVlmModel,
        name: "日漫 OCR 主模型 (PaddleOCR-VL)",
        description: "高精度识别日漫竖排与横排日文",
        rel_path: "PaddleOCR-VL-1.6-manga-v6.gguf",
        url: "https://huggingface.co/SkyGazerZ/PaddleOCR-VL-1.6-manga-v6-GGUF/resolve/main/PaddleOCR-VL-1.6-manga-v6.gguf",
        expected_bytes: 935_768_384,
        optional: false,
    },
    HfModelSpec {
        id: DependencyId::OcrVlmMmproj,
        name: "OCR 视觉编码器 (mmproj)",
        description: "配套 PaddleOCR-VL 的视觉投影权重",
        rel_path: "PaddleOCR-VL-1.6-manga-v6-mmproj.gguf",
        url: "https://huggingface.co/SkyGazerZ/PaddleOCR-VL-1.6-manga-v6-GGUF/resolve/main/PaddleOCR-VL-1.6-manga-v6-mmproj.gguf",
        expected_bytes: 881_770_208,
        optional: false,
    },
    HfModelSpec {
        id: DependencyId::LamaInpaint,
        name: "背景去字修补模型 (LaMa)",
        description: "修复网点或复杂背景下的擦除区域",
        rel_path: "lama-manga-dynamic.onnx",
        url: "https://huggingface.co/ogkalu/lama-manga-onnx-dynamic/resolve/main/lama-manga-dynamic.onnx",
        expected_bytes: 206_291_843,
        optional: false,
    },
    HfModelSpec {
        id: DependencyId::HyMt3Translate,
        name: "本地翻译模型 (Hy-MT3-1.8B)",
        description: "离线日译中大模型（若仅使用远程 OpenAI 接口可跳过）",
        rel_path: "Hy-MT3-1.8B-Q8_0.gguf",
        url: "https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q8_0.gguf",
        expected_bytes: 1_908_528_448,
        optional: true,
    },
];

/// Probes Windows system DLLs to detect GPU driver and VC++ runtime presence.
#[must_use]
pub fn detect_system_gpu() -> SystemGpuInfo {
    #[cfg(target_os = "windows")]
    {
        let sys32 = Path::new(r"C:\Windows\System32");
        SystemGpuInfo {
            has_nvidia_cuda_driver: sys32.join("nvcuda.dll").is_file(),
            has_vulkan_driver: sys32.join("vulkan-1.dll").is_file(),
            has_vc_redist: sys32.join("vcruntime140.dll").is_file()
                && sys32.join("msvcp140.dll").is_file(),
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        SystemGpuInfo {
            has_nvidia_cuda_driver: false,
            has_vulkan_driver: true,
            has_vc_redist: true,
        }
    }
}

/// Checks if a complete runtime + inference binary pair already exists under `models_dir`.
#[must_use]
pub fn has_any_ready_runtime(models_dir: &Path) -> Option<RuntimeFlavor> {
    if is_cuda_runtime_ready(models_dir)
        && is_cudnn9_ready(models_dir)
        && is_ort_cuda_ready(models_dir)
        && is_llama_cuda_ready(models_dir)
    {
        return Some(RuntimeFlavor::Cuda);
    }
    if is_ort_directml_ready(models_dir) && is_llama_vulkan_ready(models_dir) {
        return Some(RuntimeFlavor::DirectMlVulkan);
    }
    None
}

/// Returns `true` when any required runtime framework or vision/OCR model is missing.
#[must_use]
pub fn needs_initial_setup(models_dir: &Path) -> bool {
    if has_any_ready_runtime(models_dir).is_none() {
        return true;
    }
    let paths = ModelPaths::under(models_dir);
    ![
        &paths.bubble_det,
        &paths.bubble_seg,
        &paths.ppocr_det,
        &paths.ocr_vlm_model,
        &paths.ocr_vlm_mmproj,
        &paths.lama_inpaint,
    ]
    .into_iter()
    .all(|p| p.is_file())
}

/// Inspects `models_dir` and returns the full dependency checklist for `flavor_override`.
#[must_use]
pub fn inspect_dependencies(
    models_dir: &Path,
    flavor_override: Option<RuntimeFlavor>,
    include_translation: bool,
) -> DependencyReport {
    let gpu = detect_system_gpu();
    let recommended_flavor = flavor_override.unwrap_or_else(|| {
        if let Some(ready) = has_any_ready_runtime(models_dir) {
            ready
        } else if gpu.has_nvidia_cuda_driver {
            RuntimeFlavor::Cuda
        } else {
            RuntimeFlavor::DirectMlVulkan
        }
    });

    let mut items = Vec::new();
    match recommended_flavor {
        RuntimeFlavor::Cuda => {
            items.push(make_item(
                DependencyId::CudaRuntime,
                DependencyCategory::CudaRuntime,
                "CUDA 12.9 基础与数学库",
                "cudart / cuBLAS / cuFFT / NVRTC 动态库（免装全局 CUDA）",
                "models/runtime/cuda",
                false,
                CUDA_RUNTIME_WHEELS.iter().map(|w| w.expected_bytes).sum(),
                is_cuda_runtime_ready(models_dir),
            ));
            items.push(make_item(
                DependencyId::Cudnn9,
                DependencyCategory::CudaRuntime,
                "cuDNN 9 深度加速库",
                "ONNX Runtime CUDA 卷积与推理核心",
                "models/runtime/cuda",
                false,
                CUDNN_WHEEL.expected_bytes,
                is_cudnn9_ready(models_dir),
            ));
            items.push(make_item(
                DependencyId::OrtCuda,
                DependencyCategory::Framework,
                "ONNX Runtime GPU (1.26.0)",
                "气泡检测、文字定位与 LaMa 去字推理框架",
                "models/runtime/cuda",
                false,
                ORT_CUDA_WHEEL.expected_bytes,
                is_ort_cuda_ready(models_dir),
            ));
            items.push(make_item(
                DependencyId::LlamaCuda,
                DependencyCategory::Framework,
                "llama.cpp CUDA 服务端 (b12843)",
                "驱动 PaddleOCR-VL 识别与本地翻译的推理服务",
                "models/llama-cuda",
                false,
                LLAMA_CUDA_ZIP.expected_bytes,
                is_llama_cuda_ready(models_dir),
            ));
        }
        RuntimeFlavor::DirectMlVulkan => {
            items.push(make_item(
                DependencyId::OrtDirectMl,
                DependencyCategory::Framework,
                "ONNX Runtime DirectML (1.24.4)",
                "通过 DirectX 12 运行气泡检测、定位与去字模型",
                "models/runtime",
                false,
                ORT_DML_WHEEL.expected_bytes,
                is_ort_directml_ready(models_dir),
            ));
            items.push(make_item(
                DependencyId::LlamaVulkan,
                DependencyCategory::Framework,
                "llama.cpp Vulkan 服务端 (b12843)",
                "通过 Vulkan 驱动 PaddleOCR-VL 与本地翻译",
                "models/llama",
                false,
                LLAMA_VULKAN_ZIP.expected_bytes,
                is_llama_vulkan_ready(models_dir),
            ));
        }
    }

    for spec in &HF_MODEL_SPECS {
        let dest = models_dir.join(spec.rel_path);
        let ready = dest.is_file() && file_len(&dest) > 0;
        let status = if ready {
            DepItemStatus::Present
        } else if spec.optional && !include_translation {
            DepItemStatus::Skipped
        } else {
            DepItemStatus::Missing
        };
        let downloaded_bytes = if ready {
            spec.expected_bytes
        } else {
            partial_tmp_len(&dest).min(spec.expected_bytes)
        };
        items.push(DepItemState {
            id: spec.id,
            category: if spec.optional {
                DependencyCategory::TranslationModel
            } else {
                DependencyCategory::VisionModels
            },
            name: spec.name,
            description: spec.description,
            target_rel_path: spec.rel_path,
            optional: spec.optional,
            expected_bytes: spec.expected_bytes,
            status,
            downloaded_bytes,
            total_bytes: spec.expected_bytes,
            speed_bps: 0,
            active_source: None,
        });
    }

    DependencyReport {
        models_dir: models_dir.to_path_buf(),
        gpu,
        recommended_flavor,
        items,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_item(
    id: DependencyId,
    category: DependencyCategory,
    name: &'static str,
    description: &'static str,
    target_rel_path: &'static str,
    optional: bool,
    expected_bytes: u64,
    ready: bool,
) -> DepItemState {
    DepItemState {
        id,
        category,
        name,
        description,
        target_rel_path,
        optional,
        expected_bytes,
        status: if ready {
            DepItemStatus::Present
        } else {
            DepItemStatus::Missing
        },
        downloaded_bytes: if ready { expected_bytes } else { 0 },
        total_bytes: expected_bytes,
        speed_bps: 0,
        active_source: None,
    }
}

/// Downloads and unpacks all missing selected dependencies into `models_dir`.
pub fn download_dependencies<F>(
    models_dir: &Path,
    flavor: RuntimeFlavor,
    include_translation: bool,
    hf_policy: HfSourcePolicy,
    proxy_url: Option<&str>,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<(), VisionError>
where
    F: FnMut(DepProgressEvent),
{
    std::fs::create_dir_all(models_dir).map_err(|source| VisionError::Io {
        path: models_dir.to_path_buf(),
        source,
    })?;
    let cache_dir = models_dir.join(".downloads");
    std::fs::create_dir_all(&cache_dir).map_err(|source| VisionError::Io {
        path: cache_dir.clone(),
        source,
    })?;

    let report = inspect_dependencies(models_dir, Some(flavor), include_translation);
    let mut first_err: Option<VisionError> = None;

    for item in &report.items {
        if cancel.load(Ordering::Relaxed) {
            return Err(VisionError::Cancelled);
        }
        if item.status.is_satisfied() {
            continue;
        }
        let res = match item.id {
            DependencyId::CudaRuntime => install_wheel_group(
                item.id,
                &CUDA_RUNTIME_WHEELS,
                models_dir,
                &cache_dir,
                proxy_url,
                cancel,
                &mut on_progress,
            ),
            DependencyId::Cudnn9 => install_wheel_group(
                item.id,
                &[CUDNN_WHEEL],
                models_dir,
                &cache_dir,
                proxy_url,
                cancel,
                &mut on_progress,
            ),
            DependencyId::OrtCuda => install_wheel_group(
                item.id,
                &[ORT_CUDA_WHEEL],
                models_dir,
                &cache_dir,
                proxy_url,
                cancel,
                &mut on_progress,
            ),
            DependencyId::LlamaCuda => install_wheel_group(
                item.id,
                &[LLAMA_CUDA_ZIP],
                models_dir,
                &cache_dir,
                proxy_url,
                cancel,
                &mut on_progress,
            ),
            DependencyId::OrtDirectMl => install_wheel_group(
                item.id,
                &[ORT_DML_WHEEL],
                models_dir,
                &cache_dir,
                proxy_url,
                cancel,
                &mut on_progress,
            ),
            DependencyId::LlamaVulkan => install_wheel_group(
                item.id,
                &[LLAMA_VULKAN_ZIP],
                models_dir,
                &cache_dir,
                proxy_url,
                cancel,
                &mut on_progress,
            ),
            DependencyId::BubbleDet
            | DependencyId::BubbleSeg
            | DependencyId::PpocrDet
            | DependencyId::OcrVlmModel
            | DependencyId::OcrVlmMmproj
            | DependencyId::LamaInpaint
            | DependencyId::HyMt3Translate => {
                let spec = HF_MODEL_SPECS
                    .iter()
                    .find(|s| s.id == item.id)
                    .ok_or_else(|| VisionError::Download("Unknown model id".to_string()))?;
                install_hf_model(spec, models_dir, hf_policy, proxy_url, cancel, &mut on_progress)
            }
        };

        if let Err(err) = res {
            if matches!(err, VisionError::Cancelled) {
                return Err(err);
            }
            on_progress(DepProgressEvent {
                id: item.id,
                status: DepItemStatus::Failed(err.to_string()),
                downloaded_bytes: 0,
                total_bytes: item.expected_bytes,
                speed_bps: 0,
                active_source: None,
            });
            if first_err.is_none() {
                first_err = Some(err);
            }
        }
    }

    if flavor == RuntimeFlavor::Cuda {
        drop(link_shared_cuda_dlls(models_dir));
    }
    if cache_dir.is_dir() && std::fs::read_dir(&cache_dir).is_ok_and(|mut d| d.next().is_none()) {
        drop(std::fs::remove_dir(&cache_dir));
    }

    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Downloads a HuggingFace file with automatic `hf-mirror.com` fallback and HTTP Range resume.
pub fn download_hf_file(
    url: &str,
    dest: &Path,
    expected_bytes: Option<u64>,
    hf_policy: HfSourcePolicy,
    proxy_url: Option<&str>,
    cancel: &AtomicBool,
    mut on_chunk: impl FnMut(u64, u64, u64, &str),
) -> Result<(), VisionError> {
    let candidates = build_hf_candidates(url, hf_policy, proxy_url);
    let mut errors = Vec::new();
    for (label, candidate_url, candidate_proxy) in candidates {
        if cancel.load(Ordering::Relaxed) {
            return Err(VisionError::Cancelled);
        }
        match download_resumable(
            &candidate_url,
            dest,
            expected_bytes,
            candidate_proxy.as_deref(),
            cancel,
            |done, total, speed| on_chunk(done, total, speed, label),
        ) {
            Ok(()) => return Ok(()),
            Err(VisionError::Cancelled) => return Err(VisionError::Cancelled),
            Err(err) => errors.push(format!("{label}: {err}")),
        }
    }
    Err(VisionError::Download(errors.join(" | ")))
}

fn install_hf_model<F>(
    spec: &HfModelSpec,
    models_dir: &Path,
    hf_policy: HfSourcePolicy,
    proxy_url: Option<&str>,
    cancel: &AtomicBool,
    on_progress: &mut F,
) -> Result<(), VisionError>
where
    F: FnMut(DepProgressEvent),
{
    let dest = models_dir.join(spec.rel_path);
    download_hf_file(
        spec.url,
        &dest,
        Some(spec.expected_bytes),
        hf_policy,
        proxy_url,
        cancel,
        |done, total, speed, source_label| {
            on_progress(DepProgressEvent {
                id: spec.id,
                status: DepItemStatus::Downloading,
                downloaded_bytes: done,
                total_bytes: total.max(spec.expected_bytes),
                speed_bps: speed,
                active_source: Some(source_label.to_string()),
            });
        },
    )?;

    on_progress(DepProgressEvent {
        id: spec.id,
        status: DepItemStatus::Done,
        downloaded_bytes: spec.expected_bytes,
        total_bytes: spec.expected_bytes,
        speed_bps: 0,
        active_source: None,
    });
    Ok(())
}

fn install_wheel_group<F>(
    id: DependencyId,
    specs: &[WheelSpec],
    models_dir: &Path,
    cache_dir: &Path,
    proxy_url: Option<&str>,
    cancel: &AtomicBool,
    on_progress: &mut F,
) -> Result<(), VisionError>
where
    F: FnMut(DepProgressEvent),
{
    let group_total: u64 = specs.iter().map(|s| s.expected_bytes).sum();
    let mut completed_prefix: u64 = 0;

    for spec in specs {
        if cancel.load(Ordering::Relaxed) {
            return Err(VisionError::Cancelled);
        }
        let archive_path = cache_dir.join(spec.filename);
        let candidates = build_package_candidates(spec.url, proxy_url);
        let mut errors = Vec::new();
        let mut downloaded = false;

        for (label, candidate_url, candidate_proxy) in candidates {
            if cancel.load(Ordering::Relaxed) {
                return Err(VisionError::Cancelled);
            }
            let parallel_workers = if spec.expected_bytes >= PARALLEL_THRESHOLD_BYTES {
                if is_pypi_url(&candidate_url) && candidate_proxy.is_none() {
                    6
                } else {
                    1
                }
            } else {
                1
            };
            match download_resumable_with_workers(
                &candidate_url,
                &archive_path,
                Some(spec.expected_bytes),
                candidate_proxy.as_deref(),
                parallel_workers,
                cancel,
                |done, _total, speed| {
                    on_progress(DepProgressEvent {
                        id,
                        status: DepItemStatus::Downloading,
                        downloaded_bytes: completed_prefix.saturating_add(done),
                        total_bytes: group_total,
                        speed_bps: speed,
                        active_source: Some(label.to_string()),
                    });
                },
            ) {
                Ok(()) => {
                    downloaded = true;
                    break;
                }
                Err(VisionError::Cancelled) => return Err(VisionError::Cancelled),
                Err(err) => errors.push(format!("{label}: {err}")),
            }
        }

        if !downloaded {
            return Err(VisionError::Download(errors.join(" | ")));
        }

        completed_prefix = completed_prefix.saturating_add(spec.expected_bytes);
        on_progress(DepProgressEvent {
            id,
            status: DepItemStatus::Extracting,
            downloaded_bytes: completed_prefix,
            total_bytes: group_total,
            speed_bps: 0,
            active_source: Some(format!("解压 {}", spec.filename)),
        });

        extract_archive(spec.kind, spec.filename, &archive_path, models_dir)?;
        drop(std::fs::remove_file(&archive_path));
    }

    if matches!(id, DependencyId::CudaRuntime | DependencyId::LlamaCuda) {
        link_shared_cuda_dlls(models_dir)?;
    }

    on_progress(DepProgressEvent {
        id,
        status: DepItemStatus::Done,
        downloaded_bytes: group_total,
        total_bytes: group_total,
        speed_bps: 0,
        active_source: None,
    });
    Ok(())
}

fn build_hf_candidates(
    url: &str,
    policy: HfSourcePolicy,
    proxy_url: Option<&str>,
) -> Vec<(&'static str, String, Option<String>)> {
    let mirror_url = url.replacen("https://huggingface.co/", "https://hf-mirror.com/", 1);
    let official_url = url.to_string();
    let proxy = proxy_url.map(str::trim).filter(|s| !s.is_empty()).map(ToString::to_string);

    let mut official = Vec::new();
    if let Some(ref p) = proxy {
        official.push(("HF 官方源 (代理)", official_url.clone(), Some(p.clone())));
    }
    official.push(("HF 官方源 (直连)", official_url, None));

    let mut mirror = vec![("HF 镜像源 (直连)", mirror_url.clone(), None)];
    if let Some(p) = proxy {
        mirror.push(("HF 镜像源 (代理)", mirror_url, Some(p)));
    }

    match policy {
        HfSourcePolicy::OfficialWithMirrorFallback => {
            official.extend(mirror);
            official
        }
        HfSourcePolicy::PreferMirror => {
            mirror.extend(official);
            mirror
        }
    }
}

const PARALLEL_THRESHOLD_BYTES: u64 = 8 * 1024 * 1024;
const PARALLEL_CHUNK_BYTES: u64 = 2 * 1024 * 1024;

fn is_pypi_url(url: &str) -> bool {
    url.starts_with("https://mirrors.cloud.tencent.com/pypi/")
        || url.starts_with("https://repo.huaweicloud.com/repository/pypi/")
        || url.starts_with("https://pypi.tuna.tsinghua.edu.cn/")
        || url.starts_with("https://files.pythonhosted.org/")
}

fn user_agent_for_url(url: &str) -> &'static str {
    if is_pypi_url(url) {
        "pip/24.3"
    } else {
        "Ranga/0.1"
    }
}

fn build_package_candidates(
    url: &str,
    proxy_url: Option<&str>,
) -> Vec<(&'static str, String, Option<String>)> {
    let proxy = proxy_url.map(str::trim).filter(|s| !s.is_empty()).map(ToString::to_string);
    if url.starts_with("https://files.pythonhosted.org/packages/") {
        let tencent_url = url.replacen(
            "https://files.pythonhosted.org/packages/",
            "https://mirrors.cloud.tencent.com/pypi/packages/",
            1,
        );
        let huawei_url = url.replacen(
            "https://files.pythonhosted.org/packages/",
            "https://repo.huaweicloud.com/repository/pypi/packages/",
            1,
        );
        let tuna_url = url.replacen(
            "https://files.pythonhosted.org/packages/",
            "https://pypi.tuna.tsinghua.edu.cn/packages/",
            1,
        );
        let mut direct_candidates = vec![
            ("PyPI 腾讯云镜像", tencent_url.clone(), None),
            ("PyPI 华为云镜像", huawei_url, None),
            ("PyPI 清华镜像", tuna_url, None),
            ("PyPI 官方源 (直连)", url.to_string(), None),
        ];
        rank_candidates_by_speed(&mut direct_candidates);
        if let Some(ref p) = proxy {
            direct_candidates.push(("PyPI 腾讯云镜像 (代理)", tencent_url, Some(p.clone())));
            direct_candidates.push(("PyPI 官方源 (代理)", url.to_string(), Some(p.clone())));
        }
        return direct_candidates;
    }

    let mut out = Vec::new();
    if let Some(ref p) = proxy {
        out.push(("GitHub 官方源 (代理)", url.to_string(), Some(p.clone())));
    }
    out.push(("GitHub 官方源 (直连)", url.to_string(), None));
    if url.starts_with("https://github.com/") {
        let gh_mirror = format!("https://gh-proxy.com/{url}");
        out.push(("GitHub 镜像源 (直连)", gh_mirror.clone(), None));
        if let Some(p) = proxy {
            out.push(("GitHub 镜像源 (代理)", gh_mirror, Some(p)));
        }
    }
    out
}

type PackageCandidate = (&'static str, String, Option<String>);

fn rank_candidates_by_speed(candidates: &mut [PackageCandidate]) {
    let mut ranked: Vec<(usize, Duration, PackageCandidate)> = std::thread::scope(|scope| {
        let handles: Vec<_> = candidates
            .iter()
            .map(|(_, url, proxy)| {
                let url = url.clone();
                let proxy = proxy.clone();
                scope.spawn(move || probe_candidate_latency(&url, proxy.as_deref()))
            })
            .collect();
        handles
            .into_iter()
            .enumerate()
            .map(|(idx, h)| {
                let dur = h.join().unwrap_or(None).unwrap_or(Duration::from_secs(60));
                (idx, dur, candidates[idx].clone())
            })
            .collect()
    });
    ranked.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    for (slot, (_, _, item)) in candidates.iter_mut().zip(ranked) {
        *slot = item;
    }
}

fn probe_candidate_latency(url: &str, proxy_url: Option<&str>) -> Option<Duration> {
    let agent = build_http_agent(proxy_url, 3, 4)?;
    let started = Instant::now();
    let resp = agent
        .get(url)
        .header("User-Agent", user_agent_for_url(url))
        .header("Range", "bytes=0-131071")
        .call()
        .ok()?;
    let status = resp.status().as_u16();
    if status != 200 && status != 206 {
        return None;
    }
    let mut reader = resp.into_body().into_reader();
    let mut buf = [0u8; 32 * 1024];
    let mut read_total = 0usize;
    while read_total < 131_072 {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => read_total = read_total.saturating_add(n),
            Err(_) => return None,
        }
    }
    (read_total >= 4096).then(|| started.elapsed())
}

fn build_http_agent(
    proxy_url: Option<&str>,
    connect_secs: u64,
    read_secs: u64,
) -> Option<ureq::Agent> {
    let mut builder = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(connect_secs)))
        .timeout_recv_response(Some(Duration::from_secs(read_secs + 5)))
        .timeout_per_read(Some(Duration::from_secs(read_secs)))
        .http_status_as_error(false);
    if let Some(proxy_str) = proxy_url.filter(|s| !s.trim().is_empty()) {
        let proxy = ureq::Proxy::new(proxy_str).ok()?;
        builder = builder.proxy(Some(proxy));
    }
    Some(builder.build().into())
}

fn download_resumable(
    url: &str,
    dest: &Path,
    expected_bytes: Option<u64>,
    proxy_url: Option<&str>,
    cancel: &AtomicBool,
    on_progress: impl FnMut(u64, u64, u64),
) -> Result<(), VisionError> {
    download_resumable_with_workers(url, dest, expected_bytes, proxy_url, 1, cancel, on_progress)
}

fn download_resumable_with_workers(
    url: &str,
    dest: &Path,
    expected_bytes: Option<u64>,
    proxy_url: Option<&str>,
    parallel_workers: usize,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(u64, u64, u64),
) -> Result<(), VisionError> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|source| VisionError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    if dest.is_file()
        && expected_bytes.is_none_or(|exp| file_len(dest) == exp)
        && file_len(dest) > 0
    {
        let len = file_len(dest);
        on_progress(len, len, 0);
        return Ok(());
    }

    let tmp = download_tmp_path(dest);
    let bitmap_path = append_suffix(dest, ".download.bitmap");
    let use_parallel = parallel_workers > 1
        && expected_bytes.is_some_and(|exp| exp >= PARALLEL_THRESHOLD_BYTES)
        && (!tmp.exists() || bitmap_path.is_file());

    if use_parallel && let Some(total) = expected_bytes {
        let target = ChunkDownloadTarget {
            url,
            dest,
            tmp: &tmp,
            bitmap_path: &bitmap_path,
            total_bytes: total,
            proxy_url,
            workers: parallel_workers,
        };
        match download_chunked_resumable(target, cancel, &mut on_progress) {
            Ok(()) => return Ok(()),
            Err(VisionError::Cancelled) => return Err(VisionError::Cancelled),
            Err(err) => {
                // Keep partial `.download.tmp` + `.download.bitmap` if any chunks succeeded
                // so the next candidate mirror resumes without discarding completed chunks.
                if bitmap_path.is_file() {
                    return Err(err);
                }
            }
        }
    }

    let mut existing = file_len(&tmp);
    if let Some(exp) = expected_bytes
        && existing > exp
    {
        drop(std::fs::remove_file(&tmp));
        existing = 0;
    }

    let mut builder = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(20)))
        .timeout_per_read(Some(Duration::from_secs(30)))
        .http_status_as_error(false);
    if let Some(proxy_str) = proxy_url.filter(|s| !s.trim().is_empty()) {
        let proxy = ureq::Proxy::new(proxy_str)
            .map_err(|err| VisionError::Download(format!("Invalid proxy URL {proxy_str}: {err}")))?;
        builder = builder.proxy(Some(proxy));
    }
    let agent: ureq::Agent = builder.build().into();

    let mut req = agent.get(url).header("User-Agent", user_agent_for_url(url));
    if existing > 0 {
        req = req.header("Range", &format!("bytes={existing}-"));
    }
    let resp = req
        .call()
        .map_err(|err| VisionError::Download(format!("GET {url}: {err}")))?;

    let status = resp.status().as_u16();
    if status == 416 {
        drop(std::fs::remove_file(&tmp));
        return download_resumable(url, dest, expected_bytes, proxy_url, cancel, on_progress);
    }
    if status != 200 && status != 206 {
        return Err(VisionError::Download(format!("HTTP {status} from {url}")));
    }

    let content_len = resp
        .headers()
        .get("Content-Length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok());

    let (mut file, mut downloaded, total_bytes) = if status == 206 && existing > 0 {
        let f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&tmp)
            .map_err(|source| VisionError::Io {
                path: tmp.clone(),
                source,
            })?;
        let total = expected_bytes
            .or_else(|| content_len.map(|rem| existing.saturating_add(rem)))
            .unwrap_or(0);
        (f, existing, total)
    } else {
        let f = File::create(&tmp).map_err(|source| VisionError::Io {
            path: tmp.clone(),
            source,
        })?;
        let total = expected_bytes.or(content_len).unwrap_or(0);
        (f, 0, total)
    };

    let mut reader = resp.into_body().into_reader();
    let mut buf = [0u8; 128 * 1024];
    let started_at = Instant::now();
    let initial_bytes = downloaded;
    let mut last_emit = Instant::now();
    let mut bytes_since_emit: u64 = 0;

    on_progress(downloaded, total_bytes, 0);

    loop {
        if cancel.load(Ordering::Relaxed) {
            drop(file.flush());
            return Err(VisionError::Cancelled);
        }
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
        downloaded = downloaded.saturating_add(n as u64);
        bytes_since_emit = bytes_since_emit.saturating_add(n as u64);

        if last_emit.elapsed() >= Duration::from_millis(80) || bytes_since_emit >= 256 * 1024 {
            let secs = started_at.elapsed().as_secs_f64().max(0.05);
            let speed = ((downloaded.saturating_sub(initial_bytes)) as f64 / secs) as u64;
            on_progress(downloaded, total_bytes.max(downloaded), speed);
            last_emit = Instant::now();
            bytes_since_emit = 0;
        }
    }

    file.flush().map_err(|source| VisionError::Io {
        path: tmp.clone(),
        source,
    })?;
    drop(file);

    if let Some(exp) = expected_bytes
        && downloaded != exp
    {
        drop(std::fs::remove_file(&tmp));
        return Err(VisionError::Download(format!(
            "Size mismatch for {}: expected {} bytes, got {}",
            dest.display(),
            exp,
            downloaded
        )));
    }
    if dest.exists() {
        drop(std::fs::remove_file(dest));
    }
    std::fs::rename(&tmp, dest).map_err(|source| VisionError::Io {
        path: dest.to_path_buf(),
        source,
    })?;
    on_progress(downloaded, total_bytes.max(downloaded), 0);
    Ok(())
}

struct ChunkDownloadTarget<'a> {
    url: &'a str,
    dest: &'a Path,
    tmp: &'a Path,
    bitmap_path: &'a Path,
    total_bytes: u64,
    proxy_url: Option<&'a str>,
    workers: usize,
}

fn download_chunked_resumable(
    target: ChunkDownloadTarget<'_>,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(u64, u64, u64),
) -> Result<(), VisionError> {
    let ChunkDownloadTarget {
        url,
        dest,
        tmp,
        bitmap_path,
        total_bytes,
        proxy_url,
        workers,
    } = target;
    let num_chunks = total_bytes.div_ceil(PARALLEL_CHUNK_BYTES) as usize;
    if num_chunks == 0 {
        return Err(VisionError::Download("Empty target size".to_string()));
    }

    // Confirm HTTP 206 Range support before allocating chunks.
    let probe_agent = build_http_agent(proxy_url, 12, 15).ok_or_else(|| {
        VisionError::Download(format!("Invalid proxy configuration for {url}"))
    })?;
    let probe_resp = probe_agent
        .get(url)
        .header("User-Agent", user_agent_for_url(url))
        .header("Range", "bytes=0-0")
        .call()
        .map_err(|err| VisionError::Download(format!("GET {url}: {err}")))?;
    if probe_resp.status().as_u16() != 206 {
        return Err(VisionError::Download(format!(
            "HTTP {} (no Range 206 support)",
            probe_resp.status().as_u16()
        )));
    }
    drop(probe_resp);

    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(tmp)
        .map_err(|source| VisionError::Io {
            path: tmp.to_path_buf(),
            source,
        })?;
    file.set_len(total_bytes).map_err(|source| VisionError::Io {
        path: tmp.to_path_buf(),
        source,
    })?;

    let bitmap = match std::fs::read(bitmap_path) {
        Ok(bytes) if bytes.len() == num_chunks && file_len(tmp) == total_bytes => bytes,
        _ => vec![0u8; num_chunks],
    };
    std::fs::write(bitmap_path, &bitmap).map_err(|source| VisionError::Io {
        path: bitmap_path.to_path_buf(),
        source,
    })?;

    let already_done: u64 = bitmap
        .iter()
        .enumerate()
        .filter(|&(_, &done)| done == 1)
        .map(|(idx, _)| chunk_bounds(idx, total_bytes).1)
        .sum();
    on_progress(already_done, total_bytes, 0);

    if already_done == total_bytes {
        drop(file);
        drop(std::fs::remove_file(bitmap_path));
        if dest.exists() {
            drop(std::fs::remove_file(dest));
        }
        std::fs::rename(tmp, dest).map_err(|source| VisionError::Io {
            path: dest.to_path_buf(),
            source,
        })?;
        on_progress(total_bytes, total_bytes, 0);
        return Ok(());
    }

    let pending_indices: Vec<usize> = bitmap
        .iter()
        .enumerate()
        .filter_map(|(idx, &done)| (done != 1).then_some(idx))
        .collect();
    let cursor = AtomicUsize::new(0);
    let stream_bytes = AtomicU64::new(already_done);
    let stop_early = AtomicBool::new(false);
    let started_at = Instant::now();
    let writer = Mutex::new((file, bitmap));
    let first_err: Mutex<Option<VisionError>> = Mutex::new(None);

    let worker_count = workers.min(pending_indices.len()).max(1);
    std::thread::scope(|scope| {
        for _ in 0..worker_count {
            scope.spawn(|| {
                let Some(agent) = build_http_agent(proxy_url, 15, 25) else {
                    stop_early.store(true, Ordering::Relaxed);
                    return;
                };
                loop {
                    if cancel.load(Ordering::Relaxed) || stop_early.load(Ordering::Relaxed) {
                        return;
                    }
                    let pos = cursor.fetch_add(1, Ordering::Relaxed);
                    let Some(&chunk_idx) = pending_indices.get(pos) else {
                        return;
                    };
                    let (start, chunk_len) = chunk_bounds(chunk_idx, total_bytes);
                    match fetch_chunk_with_retry(
                        &agent,
                        url,
                        start,
                        chunk_len,
                        cancel,
                        &stop_early,
                        &stream_bytes,
                    ) {
                        Ok(buf) => {
                            let mut guard = writer.lock().unwrap_or_else(|e| e.into_inner());
                            if let Err(err) = guard.0.seek(SeekFrom::Start(start)) {
                                set_first_error(&first_err, VisionError::Io {
                                    path: tmp.to_path_buf(),
                                    source: err,
                                });
                                stop_early.store(true, Ordering::Relaxed);
                                return;
                            }
                            if let Err(err) = guard.0.write_all(&buf) {
                                set_first_error(&first_err, VisionError::Io {
                                    path: tmp.to_path_buf(),
                                    source: err,
                                });
                                stop_early.store(true, Ordering::Relaxed);
                                return;
                            }
                            guard.1[chunk_idx] = 1;
                            drop(std::fs::write(bitmap_path, &guard.1));
                        }
                        Err(err) => {
                            set_first_error(&first_err, err);
                            stop_early.store(true, Ordering::Relaxed);
                            return;
                        }
                    }
                }
            });
        }

        // Poll atomic stream progress cleanly on the coordinator thread so `on_progress` stays `!Sync`-safe.
        let mut last_reported = already_done;
        while !cancel.load(Ordering::Relaxed) && !stop_early.load(Ordering::Relaxed) {
            let cur = stream_bytes.load(Ordering::Relaxed).min(total_bytes);
            if cur > last_reported {
                let secs = started_at.elapsed().as_secs_f64().max(0.05);
                let speed = ((cur.saturating_sub(already_done)) as f64 / secs) as u64;
                on_progress(cur, total_bytes, speed);
                last_reported = cur;
            }
            if cur >= total_bytes || cursor.load(Ordering::Relaxed) >= pending_indices.len() {
                let completed_all = {
                    let guard = writer.lock().unwrap_or_else(|e| e.into_inner());
                    guard.1.iter().all(|&b| b == 1)
                };
                if completed_all {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(80));
        }
    });

    if cancel.load(Ordering::Relaxed) {
        return Err(VisionError::Cancelled);
    }

    let (mut file, final_bitmap) = writer
        .into_inner()
        .unwrap_or_else(|e| e.into_inner());
    file.flush().map_err(|source| VisionError::Io {
        path: tmp.to_path_buf(),
        source,
    })?;
    drop(file);

    if !final_bitmap.iter().all(|&b| b == 1) {
        if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(err);
        }
        return Err(VisionError::Download(format!("Incomplete chunked transfer from {url}")));
    }

    drop(std::fs::remove_file(bitmap_path));
    if dest.exists() {
        drop(std::fs::remove_file(dest));
    }
    std::fs::rename(tmp, dest).map_err(|source| VisionError::Io {
        path: dest.to_path_buf(),
        source,
    })?;
    let secs = started_at.elapsed().as_secs_f64().max(0.05);
    let avg_speed = ((total_bytes.saturating_sub(already_done)) as f64 / secs) as u64;
    on_progress(total_bytes, total_bytes, avg_speed);
    Ok(())
}

fn chunk_bounds(idx: usize, total_bytes: u64) -> (u64, u64) {
    let start = (idx as u64).saturating_mul(PARALLEL_CHUNK_BYTES);
    let end = start.saturating_add(PARALLEL_CHUNK_BYTES).min(total_bytes);
    (start, end.saturating_sub(start))
}

fn fetch_chunk_with_retry(
    agent: &ureq::Agent,
    url: &str,
    start: u64,
    chunk_len: u64,
    cancel: &AtomicBool,
    stop_early: &AtomicBool,
    stream_bytes: &AtomicU64,
) -> Result<Vec<u8>, VisionError> {
    let end = start.saturating_add(chunk_len).saturating_sub(1);
    let range_hdr = format!("bytes={start}-{end}");
    let mut last_err = None;
    for _attempt in 0..2 {
        if cancel.load(Ordering::Relaxed) || stop_early.load(Ordering::Relaxed) {
            return Err(VisionError::Cancelled);
        }
        match fetch_single_chunk(agent, url, &range_hdr, chunk_len, cancel, stop_early, stream_bytes) {
            Ok(buf) => return Ok(buf),
            Err((VisionError::Cancelled, added)) => {
                if added > 0 {
                    stream_bytes.fetch_sub(added, Ordering::Relaxed);
                }
                return Err(VisionError::Cancelled);
            }
            Err((err, added)) => {
                if added > 0 {
                    stream_bytes.fetch_sub(added, Ordering::Relaxed);
                }
                last_err = Some(err);
            }
        }
    }
    Err(last_err.unwrap_or_else(|| VisionError::Download(format!("Failed chunk {start}-{end}"))))
}

fn set_first_error(slot: &Mutex<Option<VisionError>>, err: VisionError) {
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Some(err);
    }
}

fn fetch_single_chunk(
    agent: &ureq::Agent,
    url: &str,
    range_hdr: &str,
    expected_len: u64,
    cancel: &AtomicBool,
    stop_early: &AtomicBool,
    stream_bytes: &AtomicU64,
) -> Result<Vec<u8>, (VisionError, u64)> {
    let resp = agent
        .get(url)
        .header("User-Agent", user_agent_for_url(url))
        .header("Range", range_hdr)
        .call()
        .map_err(|err| (VisionError::Download(format!("GET {url}: {err}")), 0))?;
    let status = resp.status().as_u16();
    if status != 206 {
        return Err((
            VisionError::Download(format!("HTTP {status} for {range_hdr} from {url}")),
            0,
        ));
    }

    let mut out = Vec::with_capacity(expected_len as usize);
    let mut reader = resp.into_body().into_reader();
    let mut buf = [0u8; 64 * 1024];
    let mut added: u64 = 0;

    loop {
        if cancel.load(Ordering::Relaxed) || stop_early.load(Ordering::Relaxed) {
            return Err((VisionError::Download("Aborted chunk".to_string()), added));
        }
        let n = reader
            .read(&mut buf)
            .map_err(|err| (VisionError::Download(format!("Read {url}: {err}")), added))?;
        if n == 0 {
            break;
        }
        out.extend_from_slice(&buf[..n]);
        let inc = n as u64;
        added = added.saturating_add(inc);
        stream_bytes.fetch_add(inc, Ordering::Relaxed);
    }

    if out.len() as u64 != expected_len {
        return Err((
            VisionError::Download(format!(
                "Chunk size mismatch ({} vs expected {}) from {url}",
                out.len(),
                expected_len
            )),
            added,
        ));
    }
    Ok(out)
}

fn extract_archive(
    kind: ArchiveExtractKind,
    archive_name: &str,
    archive_path: &Path,
    models_dir: &Path,
) -> Result<(), VisionError> {
    let file = File::open(archive_path).map_err(|source| VisionError::Io {
        path: archive_path.to_path_buf(),
        source,
    })?;
    let mut zip = ZipArchive::new(file)
        .map_err(|err| VisionError::Download(format!("Invalid archive {archive_name}: {err}")))?;

    let target_dir = match kind {
        ArchiveExtractKind::CudaWheel | ArchiveExtractKind::OrtGpuWheel => {
            models_dir.join("runtime").join("cuda")
        }
        ArchiveExtractKind::OrtDirectMlWheel => models_dir.join("runtime"),
        ArchiveExtractKind::LlamaCudaZip => models_dir.join("llama-cuda"),
        ArchiveExtractKind::LlamaVulkanZip => models_dir.join("llama"),
    };
    std::fs::create_dir_all(&target_dir).map_err(|source| VisionError::Io {
        path: target_dir.clone(),
        source,
    })?;

    let wheel_prefix = archive_name.split('-').next().unwrap_or("pkg");
    for i in 0..zip.len() {
        let mut entry = zip
            .by_index(i)
            .map_err(|err| VisionError::Download(format!("Zip entry {archive_name}: {err}")))?;
        if entry.is_dir() {
            continue;
        }
        let raw_name = entry
            .name()
            .map_err(|err| VisionError::Download(format!("Zip entry name {archive_name}: {err}")))?
            .replace('\\', "/");
        let base_name = raw_name.rsplit('/').next().unwrap_or("");
        if base_name.is_empty() {
            continue;
        }

        let out_name: Option<String> = match kind {
            ArchiveExtractKind::CudaWheel => {
                if base_name.ends_with(".dll") {
                    Some(base_name.to_string())
                } else if base_name.to_ascii_lowercase().contains("license") {
                    Some(format!("LICENSE-{wheel_prefix}-{base_name}"))
                } else {
                    None
                }
            }
            ArchiveExtractKind::OrtGpuWheel => match base_name {
                "onnxruntime.dll"
                | "onnxruntime_providers_cuda.dll"
                | "onnxruntime_providers_shared.dll" => Some(base_name.to_string()),
                "LICENSE" => Some("LICENSE-onnxruntime".to_string()),
                "ThirdPartyNotices.txt" => Some("ThirdPartyNotices-onnxruntime.txt".to_string()),
                _ => None,
            },
            ArchiveExtractKind::OrtDirectMlWheel => match base_name {
                "DirectML.dll" | "onnxruntime.dll" | "onnxruntime_providers_shared.dll" => {
                    Some(base_name.to_string())
                }
                _ => None,
            },
            ArchiveExtractKind::LlamaCudaZip | ArchiveExtractKind::LlamaVulkanZip => {
                if base_name.starts_with("ggml")
                    || base_name.starts_with("LICENSE")
                    || matches!(
                        base_name,
                        "llama-server.exe"
                            | "llama-server-impl.dll"
                            | "llama.dll"
                            | "llama-common.dll"
                            | "mtmd.dll"
                            | "libomp.dll"
                    )
                {
                    Some(base_name.to_string())
                } else {
                    None
                }
            }
        };

        let Some(dest_name) = out_name else {
            continue;
        };
        let dest = target_dir.join(dest_name);
        let expected_entry_size = entry.size();
        if dest.is_file() && file_len(&dest) == expected_entry_size {
            continue;
        }
        let tmp = append_suffix(&dest, ".extract.tmp");
        let mut out = File::create(&tmp).map_err(|source| VisionError::Io {
            path: tmp.clone(),
            source,
        })?;
        std::io::copy(&mut entry, &mut out).map_err(|source| VisionError::Io {
            path: tmp.clone(),
            source,
        })?;
        out.flush().map_err(|source| VisionError::Io {
            path: tmp.clone(),
            source,
        })?;
        drop(out);
        if dest.exists() {
            drop(std::fs::remove_file(&dest));
        }
        std::fs::rename(&tmp, &dest).map_err(|source| VisionError::Io {
            path: dest,
            source,
        })?;
    }

    Ok(())
}

fn link_shared_cuda_dlls(models_dir: &Path) -> Result<(), VisionError> {
    let cuda_dir = models_dir.join("runtime").join("cuda");
    let llama_dir = models_dir.join("llama-cuda");
    if !cuda_dir.is_dir() || !llama_dir.is_dir() {
        return Ok(());
    }
    for name in ["cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"] {
        let src = cuda_dir.join(name);
        let dst = llama_dir.join(name);
        if src.is_file() && !dst.is_file() && std::fs::hard_link(&src, &dst).is_err() {
            std::fs::copy(&src, &dst).map_err(|source| VisionError::Io {
                path: dst,
                source,
            })?;
        }
    }
    Ok(())
}

fn is_cuda_runtime_ready(models_dir: &Path) -> bool {
    let dir = models_dir.join("runtime").join("cuda");
    [
        "cudart64_12.dll",
        "cublas64_12.dll",
        "cublasLt64_12.dll",
        "cufft64_11.dll",
        "nvrtc64_120_0.dll",
        "nvrtc-builtins64_129.dll",
    ]
    .into_iter()
    .all(|name| dir.join(name).is_file())
}

fn is_cudnn9_ready(models_dir: &Path) -> bool {
    let dir = models_dir.join("runtime").join("cuda");
    [
        "cudnn64_9.dll",
        "cudnn_ops64_9.dll",
        "cudnn_cnn64_9.dll",
        "cudnn_engines_tensor_ir64_9.dll",
        "cudnn_ext64_9.dll",
    ]
    .into_iter()
    .all(|name| dir.join(name).is_file())
}

fn is_ort_cuda_ready(models_dir: &Path) -> bool {
    let dir = models_dir.join("runtime").join("cuda");
    [
        "onnxruntime.dll",
        "onnxruntime_providers_cuda.dll",
        "onnxruntime_providers_shared.dll",
    ]
    .into_iter()
    .all(|name| dir.join(name).is_file())
}

fn is_llama_cuda_ready(models_dir: &Path) -> bool {
    let dir = models_dir.join("llama-cuda");
    [
        "llama-server.exe",
        "ggml-cuda.dll",
        "llama.dll",
        "mtmd.dll",
        "cudart64_12.dll",
        "cublas64_12.dll",
        "cublasLt64_12.dll",
    ]
    .into_iter()
    .all(|name| dir.join(name).is_file())
}

fn is_ort_directml_ready(models_dir: &Path) -> bool {
    let dir = models_dir.join("runtime");
    [
        "onnxruntime.dll",
        "DirectML.dll",
        "onnxruntime_providers_shared.dll",
    ]
    .into_iter()
    .all(|name| dir.join(name).is_file())
}

fn is_llama_vulkan_ready(models_dir: &Path) -> bool {
    let dir = models_dir.join("llama");
    ["llama-server.exe", "ggml-vulkan.dll", "llama.dll", "mtmd.dll"]
        .into_iter()
        .all(|name| dir.join(name).is_file())
}

fn download_tmp_path(dest: &Path) -> PathBuf {
    append_suffix(dest, ".download.tmp")
}

fn append_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn file_len(path: &Path) -> u64 {
    std::fs::metadata(path).map_or(0, |m| m.len())
}

fn partial_tmp_len(dest: &Path) -> u64 {
    file_len(&download_tmp_path(dest))
}
