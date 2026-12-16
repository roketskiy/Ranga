# Ranga

[English](README.md) | [简体中文](README.zh-CN.md)

Ranga is a native Windows desktop workbench and CLI tool that translates Japanese manga into Chinese. It runs in pure safe Rust (`#![forbid(unsafe_code)]`) on top of `anomalyco/rune`, dynamic-loaded ONNX Runtime, and `llama-server`, with no Python runtime or system CUDA Toolkit required.

![Ranga desktop workbench showing a translated 20-page chapter with Chinese typesetting and per-bubble proofreading](assets/screenshots/workbench-translated.png)

*Main workbench after finishing a 20-page `.zip` chapter (`1m09.1s`): page queue on the left, Chinese-typeset preview (`实时`) in the center, and per-bubble OCR and translation editor (`气泡校对`) on the right.*

## Core capabilities

- **Automated 6-stage pipeline.** Ranga detects speech bubbles, locates text lines, separates furigana, recognizes Japanese manga text, inpaints backgrounds, translates text, and composites Chinese typesetting back onto each page.
- **No pre-installed AI runtime.** The lightweight installer ships only the application binaries. On first launch, a built-in setup screen detects your GPU driver and downloads missing CUDA, DirectML, Vulkan, and model weights into the `models` folder next to the executable.
- **Mirror fallback for downloads.** Built-in dependency downloads probe fast domestic PyPI CDNs (`mirrors.cloud.tencent.com`, `repo.huaweicloud.com`, `pypi.tuna.tsinghua.edu.cn`) directly even when a proxy is configured, download large wheels across 6 parallel HTTP Range streams, and fall back to `hf-mirror.com` and `gh-proxy.com` with resume support.
- **Dual translation engines.** You can run offline translation with `Hy-MT3-1.8B` on your GPU or connect to any remote OpenAI-compatible ChatCompletions endpoint with custom glossary entries.
- **Interactive proofreading.** You can inspect live stage previews (`BestResult`, `Final`, `Inpainted`, `Overlay`, `Original`, `SplitCompare`), edit translated text per bubble, toggle vertical or horizontal orientation, and re-render a single page.
- **Atomic updates that keep models.** Managed installs write `install.json` and swap only the application binaries on update, moving your existing `models` folder atomically across versions.

## System and performance requirements

### Hardware and OS requirements

| Component | Requirement |
| :--- | :--- |
| Operating system | Windows 10 or Windows 11 (64-bit) |
| GPU (required) | NVIDIA GPU with CUDA driver (`nvcuda.dll`), or DirectX 12 and Vulkan GPU (`vulkan-1.dll`). CPU-only execution is blocked by design with no fallback |
| VRAM | 6 GB or more recommended for full offline mode (verified on RTX 4050 Laptop 6 GB); 4 GB minimum when skipping local `Hy-MT3-1.8B` for remote API translation |
| System memory | 16 GB RAM recommended for multi-page image buffers and VLM/LLM sessions (8 GB minimum) |
| Visual C++ runtime | Microsoft Visual C++ 2015-2022 Redistributable (x64), installed on demand by the setup program if missing |
| Disk space | About 5.46 GiB download (around 6.1 GB extracted) for CUDA runtime, frameworks, and all models including `Hy-MT3-1.8B`, or 1.76 GiB download for DirectML and Vulkan without `Hy-MT3-1.8B` |

### Runtime memory design and measured speed

- **Two-pass VRAM management.** Ranga executes Pass 1 (vision detection, `PaddleOCR-VL` with `-ngl 99 --mmproj-offload -c 4096`, and `LaMa`) and releases those sessions before loading Pass 2 (`Hy-MT3-1.8B` with `-ngl 99 -c 2048 -np 4`, reserving around 1,815 MiB on CUDA).
- **No silent CPU fallback.** ONNX sessions enforce CUDA or DirectML, and `llama-server` checks for a CUDA or Vulkan device at launch (`crates/manga-vision/src/runtime.rs`, `crates/manga-vision/src/ocr.rs`, `crates/manga-translate/src/llama_server.rs`).
- **Measured reference throughput.** On an NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB VRAM) processing 5 test pages from `test/tt.cbz` (55 regions, 53 translated bubbles, cold model load through `.cbz` export), historical Release CLI baselines finished in 40.17 s median with DirectML and 48.19 s with CUDA (recorded before the `PaddleOCR-VL` OCR upgrade, compared against 149.61 s on an older CPU fallback build).

![Per-stage and per-page timing breakdown in Ranga](assets/screenshots/workbench-timing-analysis.png)

*Built-in **用时分析** view showing per-stage totals (bubble detection, text localization, manga OCR, inpainting, translation, and typesetting) alongside per-page timings during a 20-page run.*

## Quick start

1. Download `Ranga-v0.1.0-...-win64-Setup.exe` (or the portable `.zip` archive) from your release artifacts.
2. Run the installer. By default it installs into `%LOCALAPPDATA%\Programs\Ranga` without administrator privileges and adds shortcuts and an Apps & features uninstall entry.
3. Open **Ranga**. On first launch without local models, the setup screen lists missing components based on your GPU.
4. Select **CUDA 12** or **DirectML + Vulkan**, keep or disable the optional 1.78 GB `Hy-MT3-1.8B` local translation model if you use a remote OpenAI endpoint, and select **一键下载缺失依赖**.
5. Click **进入工作台**, drop PNG, JPEG, WebP, BMP, GIF, folder, `.zip`, or `.cbz` inputs into the window, and start the pipeline.
6. Choose **设置 → 常规 → 导出画质** for CBZ, ZIP and folder exports. Smart (default) uses JPEG 92 for ordinary monochrome pages and 95 for color or a long edge of at least 2000 pixels. High uses 95 and Compact uses 85. Rendered pages with transparency use PNG; Smart and High also preserve monochrome PNG line art. Lossless preserves every rendered pixel. Unmodified originals are copied directly.

With the project and its rendered files available, re-export without translating again:

`manga-cli export project.json output.cbz [--quality smart|high|compact|lossless]`

| Drop zone before import | Imported 20-page `.zip` archive |
| :---: | :---: |
| ![Empty Ranga drop zone waiting for manga input](assets/screenshots/workbench-empty.png) | ![Ranga workbench after importing a 20-page zip archive](assets/screenshots/workbench-imported.png) |

## Translation pipeline

| Stage | Purpose | Model and engine |
| :--- | :--- | :--- |
| 1. Bubble detection | Locate speech bubbles and external text regions, and extract bubble masks | `bubble-det.onnx` (RT-DETR) and `bubble-seg.onnx` (YOLO-Seg) via ONNX Runtime |
| 2. Text line location | Find text lines and estimate their skew, filtering small furigana by width ratio | `ppocrv6-medium-det.onnx` (PP-OCRv6 medium) via ONNX Runtime |
| 3. Manga OCR | Recognize vertical and horizontal Japanese manga text | `PaddleOCR-VL-1.8-manga-ft-Q8_0.gguf` and `mmproj` via `llama-server` |
| 4. Inpainting | Erase original Japanese text with adaptive fill or neural inpainting | `lama-manga-dynamic.onnx` (LaMa) via ONNX Runtime |
| 5. Translation | Translate extracted text to Chinese using one active engine | Local `Hy-MT3-1.8B-Q8_0.gguf` via `llama-server` or remote OpenAI API |
| 6. Typesetting and export | Render Chinese vertical or horizontal text into bubble safe boxes and pack output | Embedded `LXGWMarkerGothic-Regular.ttf` via `swash` and `skrifa` |

Each text line in the page JSON contains a rotated `polygon` and `angle_degrees`: clockwise skew relative to the nearest horizontal or vertical axis. The angle is `null` when the line shape is ambiguous. Inpainting and typesetting still use axis-aligned bounds and do not rotate translated text.

![Live bubble and text-line detection overlay during pipeline execution](assets/screenshots/workbench-detection-overlay.png)

*Live stage preview mid-run (`文字已定位`, page 17 of 20) displaying detected speech bubbles and text-line bounding boxes overlaid on the source page.*

## Desktop controls and CLI reference

The desktop workbench supports keyboard shortcuts to toggle side panes and close active overlays:

- Press `Esc` to close the settings screen or open dropdown menus on the setup screen.
- Press the Rune sidebar shortcut to toggle the page list panel, or `Ctrl+Alt+I` (`Cmd+Alt+I` on macOS) to toggle the bubble inspector panel.
- Open **设置 -> 常规 -> 打开下载向导** at any time to re-verify or fetch skipped dependencies.

You can also run the full pipeline or individual stages from `manga-cli.exe`.

```text
manga-cli.exe archive-roundtrip <input> <output>
manga-cli.exe translate <input.(png|dir|zip|cbz)> <output.(dir|zip|cbz)> [remote_openai_base_url]
manga-cli.exe stage-bubbles <image|page.json> <out_dir> [--thresh 0.45] [--no-yolo-seg]
manga-cli.exe stage-textloc <page.json|image> <out_dir> [--thresh 0.2] [--furigana-ratio 0.52]
manga-cli.exe stage-ocr <page.json|image> <out_dir>
manga-cli.exe stage-inpaint <page.json|image> <out_dir> [--no-lama] [--pad 6]
manga-cli.exe stage-translate <page.json> <out_dir> [--backend local|remote] [--url URL] [--key KEY] [--model MODEL]
manga-cli.exe stage-typeset <page.json> <out_dir> [--scale 1.0] [--font PATH]
manga-cli.exe deps-check [--models-dir DIR] [--flavor cuda|dml] [--no-translation]
manga-cli.exe deps-install [--models-dir DIR] [--flavor cuda|dml] [--no-translation] [--hf-mirror] [--proxy URL]
```

## Runtime and model directory layout

Both the desktop app and the CLI anchor `models/` next to the executable (unless overridden by `RANGA_MODELS_DIR`). When running from a Cargo `target/debug` or `target/release` directory during development, Ranga walks up to locate the repository `models/` folder.

Ranga downloads CUDA 12.9 and cuDNN 9 from NVIDIA's official Windows `.whl` packages on PyPI (or the `pypi.tuna.tsinghua.edu.cn` mirror) and extracts only the required DLLs as plain ZIP archives. It does not require Python, administrator permissions, or a 3+ GB system CUDA Toolkit installation.

```text
<app-dir>/
├── Ranga.exe
├── manga-cli.exe
├── uninstall.exe
├── install.json
└── models/
	├── runtime/
	│   ├── cuda/                  # CUDA 12.9, cuDNN 9, and ONNX Runtime GPU DLLs
	│   └── onnxruntime.dll        # DirectML runtime DLLs when using DirectML
	├── llama-cuda/                # llama-server.exe (CUDA build)
	├── llama/                     # llama-server.exe (Vulkan build)
	├── bubble-det.onnx
	├── bubble-seg.onnx
├── ppocrv6-medium-det.onnx
	├── PaddleOCR-VL-1.8-manga-ft-Q8_0.gguf
	├── PaddleOCR-VL-1.8-manga-ft-mmproj-BF16.gguf
	├── lama-manga-dynamic.onnx
	└── Hy-MT3-1.8B-Q8_0.gguf      # Optional local translation model
```

## Building from source

### Prerequisites

- Rust toolchain supporting edition 2024 (`rustc` and `cargo`).
- `cargo-gc` (`cargo gc` is required by [AGENTS.md](AGENTS.md) so stale `target/` build artifacts are cleaned automatically).
- PowerShell 7 (`pwsh`) on Windows to run the setup and release packaging scripts.

### Workspace architecture

| Crate | Role |
| :--- | :--- |
| `crates/manga-core` | Domain models (`ProjectState`, `PageDocument`, `BubbleRegion`), root resolution, and ZIP and CBZ archive handling |
| `crates/manga-vision` | ONNX Runtime and `llama-server` discovery, GPU vision stages, and multi-source dependency downloader |
| `crates/manga-translate` | Local `Hy-MT3-1.8B` (`llama-server`) and remote OpenAI ChatCompletions translation backends |
| `crates/manga-typeset` | Vertical and horizontal Chinese layout engine and bundled `LXGWMarkerGothic-Regular.ttf` renderer |
| `crates/manga-pipeline` | 6-stage end-to-end orchestration, single-stage runners, and progress/timing reporting |
| `crates/manga-install` | Installation receipts, VC++ redistributable provisioning, Windows shortcuts, and atomic folder swap updater |
| `crates/manga-setup` | Lightweight Windows installer and uninstaller GUI built with static CRT |
| `crates/manga-ui` | Desktop workbench built on `anomalyco/rune` |
| `crates/manga-cli` | Command-line batch translator, stage runner, and dependency manager |

### Common commands

Run clippy checks across the workspace:

```powershell
cargo gc clippy --all-targets -- -D warnings
```

Run the desktop workbench or CLI in Debug mode:

```powershell
cargo gc run -p manga-ui
cargo gc run -p manga-cli -- deps-check
```

Build a Debug installer package for local verification:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_setup.ps1 -OutDir dist -SetupName Ranga-Setup-Debug.exe -StaticCrt
```

Build the Release binaries, smoke-check them, and package both the portable `.zip` and the static-CRT `Setup.exe`:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_release.ps1 -Bundle none -Zip
```

Pass `-Bundle dml` or `-Bundle full` instead of `-Bundle none` if you want to embed local `models/` runtimes and weights into the portable Release archive.

For automated GitHub Actions CI checks and tag-triggered Releases (`v*` tags built with `RANGA_UPDATE_REPO` and `SHA256SUMS.txt`), use `scripts/release.ps1` and see [docs/RELEASING.md](docs/RELEASING.md).

## Acknowledgments and license

This project uses the following open-source frameworks and pre-trained models:

- Desktop UI built with [anomalyco/rune](https://github.com/anomalyco/rune).
- ONNX execution via [ort](https://github.com/pykeio/ort) and VLM/LLM inference via [llama.cpp](https://github.com/ggml-org/llama.cpp).
- Detection, segmentation, OCR, inpainting, and translation models from `ogkalu/comic-text-and-bubble-detector`, `NeuronCState/manga109-segmentation-bubble-onnx`, `Kellenok/PP-OCRv6_manga`, `rroke/PaddleOCR-VL-1.8-manga-ft-GGUF` (converted from `sorryhyun/paddleocr-vl-1.8-manga-ft`), `ogkalu/lama-manga-onnx-dynamic`, and `tencent/Hy-MT3-1.8B-GGUF`.
- Default typesetting font `LXGWMarkerGothic-Regular.ttf` bundled in `crates/manga-typeset/assets`.

Licensed under the Apache License, Version 2.0. See [Cargo.toml](Cargo.toml).
