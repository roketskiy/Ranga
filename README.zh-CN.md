# Ranga

[English](README.md) | [简体中文](README.zh-CN.md)

Ranga 是一个基于 Rust 编写的 Windows 原生日本漫画自动翻译工作台与命令行工具。桌面端基于 `anomalyco/rune` 渲染，推理侧通过动态加载的 ONNX Runtime 与 `llama-server` 运行本地模型，无需安装 Python 环境或全局 CUDA Toolkit。

![Ranga 桌面工作台主界面：左侧页面队列、中间中文嵌字实时预览、右侧逐气泡校对栏](assets/screenshots/workbench-translated.png)

*完成 20 页 `.zip` 漫画处理（用时 `1m09.1s`）后的主工作台：左侧为页面队列，中间为中文嵌字 `实时` 预览，右侧为逐气泡原文对照与校对栏。*

## 核心特性

- **六阶段自动翻译流水线。** 自动完成气泡识别与分割、文字行定位与假名过滤、日文漫画 OCR 识别、背景擦除修补、中文翻译以及气泡内竖排或横排嵌字合成。
- **轻量化安装包与首次启动依赖向导。** 安装包只包含主程序与命令行工具。首次打开软件时，启动页会检测本机显卡驱动并一键下载缺失的 CUDA、DirectML 与 Vulkan 运行库以及 AI 模型权重到主程序同级 `models` 目录。
- **多源测速切换与并发续传。** 下载 CUDA 与推理框架轮子包时，即使开启本地代理也会先并发测速直连国内 PyPI 镜像（`mirrors.cloud.tencent.com`、华为云与清华大学镜像）并启用 6 线程分片下载；HuggingFace 与 GitHub 下载则支持自动切换 `hf-mirror.com` 与 `gh-proxy.com` 及断点续传。
- **本地与远程双翻译引擎。** 支持下载 `Hy-MT3-1.8B` 本地离线翻译模型，也可以跳过本地翻译模型，直接接入任意兼容 OpenAI ChatCompletions 的远程接口并配置术语表。
- **实时分层预览与逐气泡校对。** 支持切换 `实时`、`译图`、`去字`、`定位`、`原图`、`对比` 六种画布视图，在右侧校对栏修改单个气泡的中文译文或切换横竖排方向并单独重绘。
- **支持保留模型的原子更新与卸载。** 通过安装器安装的版本会在目录写入 `install.json`，后续更新通过同盘文件夹原子切换替换程序文件并保留已下载的 `models` 目录，卸载时也默认保留模型文件。

## 运行环境与性能要求

### 硬件与系统要求

| 项目 | 要求 |
| :--- | :--- |
| 操作系统 | Windows 10 或 Windows 11（64 位） |
| 显卡（必需） | 支持 CUDA 驱动（`nvcuda.dll`）的 NVIDIA 显卡，或支持 DirectX 12 与 Vulkan（`vulkan-1.dll`）的显卡；推理阶段强制要求 GPU，不回退纯 CPU 运行 |
| 显存 | 全套离线流程（含本地 `PaddleOCR-VL` 与 `Hy-MT3-1.8B`）推荐 6 GB 及以上显存（已于 RTX 4050 6 GB 实测）；若改用远程 OpenAI 接口并跳过本地翻译模型，最低约 4 GB 显存即可运行 |
| 系统内存 | 推荐 16 GB 及以上内存用于多页图像缓存与模型加载（最低 8 GB） |
| VC++ 运行库 | Microsoft Visual C++ 2015-2022 Redistributable (x64)，若本机缺失则由安装程序在安装阶段自动下载补装 |
| 磁盘空间 | 下载总计 5.46 GiB（解压后约 6.1 GB，含 CUDA 运行库、推理框架与全套模型）；若改用 DirectML 与 Vulkan 并跳过本地翻译模型，下载总计 1.76 GiB |

### 显存调度与实测速度参考

- **两阶段显存释放机制。** 流水线先运行第一阶段视觉与 OCR 模型（`PaddleOCR-VL` 以 `-ngl 99 --mmproj-offload -c 4096` 全层加载至 GPU），待视觉阶段完成并释放显存后，再在第二阶段拉起本地 `Hy-MT3-1.8B`（`-ngl 99 -c 2048 -np 4`，CUDA 实测模型缓冲区约 1,815 MiB）。
- **无纯 CPU 静默降级。** ONNX Runtime 会严格校验 CUDA 或 DirectML 提供程序可用性，`llama-server` 启动前也会校验 CUDA 或 Vulkan 显卡设备列表（见 `crates/manga-vision/src/runtime.rs`、`ocr.rs` 与 `crates/manga-translate/src/llama_server.rs`），无可用 GPU 时会明确报错提示。
- **参考实测耗时。** 在 NVIDIA GeForce RTX 4050 Laptop GPU（6,141 MiB 显存）上对 `test/tt.cbz` 5 页样本（共 55 个区域、53 条译文，计入冷启动模型加载与导出 `.cbz`）进行 Release CLI 实测，切换 `PaddleOCR-VL` 前的历史基线端到端耗时为 DirectML 中位数 40.17 秒、CUDA 默认配置 48.19 秒（早期纯 CPU 回退基线为 149.61 秒）。

![Ranga 内置端到端耗时分析面板](assets/screenshots/workbench-timing-analysis.png)

*内置 **用时分析** 视图：实时统计 6 个阶段的累计耗时与占比，以及 20 页漫画逐页分阶段耗时明细。*

## 快速开始

1. 获取发行产物中的安装程序 `Ranga-v0.1.0-...-win64-Setup.exe`（或绿色便携压缩包 `.zip`）。
2. 双击运行安装程序。程序默认安装至当前用户目录 `%LOCALAPPDATA%\Programs\Ranga`，不需要管理员权限，并会自动注册快捷方式与系统卸载入口。
3. 打开 **Ranga**。如果同级 `models` 目录尚无模型或运行库，软件会自动进入居中的依赖下载欢迎页。
4. 按本机显卡选择 **CUDA 12 加速** 或 **DirectML + Vulkan**；若仅用远程 OpenAI 翻译，可关闭 **下载本地翻译模型（Hy-MT3-1.8B）** 开关以节省空间；点击 **一键下载缺失依赖**。
5. 依赖准备就绪后点击 **进入工作台**，将 PNG、JPEG、WebP、BMP、GIF 图片、文件夹、`.zip` 或 `.cbz` 漫画压缩包拖入窗口即可开始翻译。
6. 在 **设置 → 常规 → 导出画质** 选择智能（默认）、高画质、极致压缩或无损。CBZ、ZIP 和图片目录共用此设置。智能模式对普通黑白页使用 JPG 92，长边达到 2000 像素或彩页使用 JPG 95；高画质用 JPG 95，极致压缩用 JPG 85。带透明像素的成图保留 PNG，智能和高画质也会保留黑白线稿 PNG。无损模式保留修改后页面的每个像素。未改动的原页直接复制。

保留工程文件和成品图片后，可直接重新导出，无需重复翻译：

`manga-cli export project.json output.cbz [--quality smart|high|compact|lossless]`

| 导入前拖放引导页 | 导入 20 页 `.zip` 压缩包后 |
| :---: | :---: |
| ![Ranga 等待导入漫画的初始工作台](assets/screenshots/workbench-empty.png) | ![Ranga 导入 20 页 zip 漫画包后的页面队列](assets/screenshots/workbench-imported.png) |

## 六阶段处理流程

| 阶段 | 功能说明 | 使用模型与引擎 |
| :--- | :--- | :--- |
| 1. 气泡检测与分割 | 识别对话气泡与框外文本区域，提取气泡精确轮廓掩膜 | `bubble-det.onnx` (RT-DETR) 与 `bubble-seg.onnx` (YOLO-Seg)，经由 ONNX Runtime 运行 |
| 2. 文字行定位 | 定位文字行并估计倾斜角度，按宽度阈值过滤注音假名 | `ppocrv6-medium-det.onnx` (PP-OCRv6 medium)，经由 ONNX Runtime 运行 |
| 3. 日漫 OCR | 识别竖排与横排日文漫画文本内容 | `PaddleOCR-VL-1.8-manga-ft-Q8_0.gguf` 与配套 `mmproj`，经由 `llama-server` 运行 |
| 4. 背景擦除修补 | 擦除原始日文，按气泡特征自适应纯色填充或神经网络修补网点背景 | `lama-manga-dynamic.onnx` (LaMa)，经由 ONNX Runtime 运行 |
| 5. 日译中翻译 | 通过单一选定引擎将日文译为中文并应用术语表替换 | 本地 `Hy-MT3-1.8B-Q8_0.gguf` (`llama-server`) 或远程 OpenAI API |
| 6. 竖横排嵌字与导出 | 在气泡安全框内自适应排版中文，合成图像并导出目标格式 | 内嵌字体 `LXGWMarkerGothic-Regular.ttf`，经由 `swash` 与 `skrifa` 渲染 |

文字定位结果在页面 JSON 的每个文字行中记录旋转框 `polygon` 和倾斜角度 `angle_degrees`。角度相对最近的横轴或竖轴，顺时针为正；形状不足以可靠判断时为 `null`。现有去字和嵌字仍使用水平包围框，不会根据角度旋转译文。

![流水线运行中的气泡与文字行定位实时叠加预览](assets/screenshots/workbench-detection-overlay.png)

*流水线运行中（第 17/20 页 `文字已定位`）的 `实时` 画布叠加预览：显示识别出的对话气泡框与文字行定位框。*

## 桌面端操作与命令行用法

桌面端支持常用快捷键与工具入口：

- 按 `Esc` 关闭设置窗口，或收起依赖准备页中已打开的下拉菜单。
- 使用 Rune 侧边栏快捷键切换页面列表显示，或按 `Ctrl+Alt+I` 切换右侧气泡校对栏。
- 随时在 **设置 -> 常规 -> 打开下载向导** 中复检本地模型完整性或补充下载跳过的组件。

命令行工具 `manga-cli.exe` 支持完整批量翻译与单阶段独立调试：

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

## 目录结构说明

打包后的桌面端与命令行工具默认将 `models/` 固定在可执行文件同级目录（可通过环境变量 `RANGA_MODELS_DIR` 覆盖）。在源码仓库下通过 `cargo gc run` 从 `target/debug` 或 `target/release` 启动时，程序会自动向上查找仓库根目录的 `models/`。

CUDA 12.9 与 cuDNN 9 运行库直接从 PyPI 上的 NVIDIA 官方 Windows `.whl` 包（或清华 `pypi.tuna.tsinghua.edu.cn` 镜像）下载，并将其视作标准 ZIP 压缩包直接解出所需的动态库 DLL。这样既无需安装 Python，也无需下载超过 3 GB、需要管理员权限的完整 CUDA Toolkit 安装包。

```text
<安装目录>/
├── Ranga.exe
├── manga-cli.exe
├── uninstall.exe
├── install.json
└── models/
	├── runtime/
	│   ├── cuda/                  # CUDA 12.9、cuDNN 9 与 ONNX Runtime GPU 动态库
	│   └── onnxruntime.dll        # DirectML 模式下的 ONNX Runtime 动态库
	├── llama-cuda/                # llama-server.exe (CUDA 加速版本)
	├── llama/                     # llama-server.exe (Vulkan 通用版本)
	├── bubble-det.onnx
	├── bubble-seg.onnx
├── ppocrv6-medium-det.onnx
	├── PaddleOCR-VL-1.8-manga-ft-Q8_0.gguf
	├── PaddleOCR-VL-1.8-manga-ft-mmproj-BF16.gguf
	├── lama-manga-dynamic.onnx
	└── Hy-MT3-1.8B-Q8_0.gguf      # 可选本地翻译模型
```

## 从源码构建

### 构建准备

- 支持 Rust 2024 edition 的工具链（`rustc` 与 `cargo`）。
- 按 [AGENTS.md](AGENTS.md) 规范，所有 Cargo 命令统一通过 `cargo gc` 执行，以避免 `target/` 目录膨胀。
- Windows 下执行打包脚本需具备 PowerShell 7 (`pwsh`) 与 Python 3（用于生成 ZIP64 压缩包）。

### 工作区模块结构

| Crate | 职责说明 |
| :--- | :--- |
| `crates/manga-core` | 核心领域模型（工程状态、页面文档、气泡结构）、根目录解析及 ZIP 与 CBZ 压缩包读写 |
| `crates/manga-vision` | ONNX Runtime 与 `llama-server` 发现、视觉推理阶段及多源依赖下载管理 |
| `crates/manga-translate` | `Hy-MT3-1.8B` (`llama-server`) 本地翻译与远程 OpenAI ChatCompletions 双引擎 |
| `crates/manga-typeset` | 竖排与横排中文自适应排版及内嵌 `LXGWMarkerGothic-Regular.ttf` 字体渲染 |
| `crates/manga-pipeline` | 六阶段全自动流水线调度、单阶段测试入口与分阶段耗时统计 |
| `crates/manga-install` | 安装回执 `install.json`、VC++ 运行库补装、快捷方式注册及同卷原子更新引擎 |
| `crates/manga-setup` | 静态链接 CRT 的 Mac 风格轻量安装程序与卸载向导 |
| `crates/manga-ui` | 基于 `anomalyco/rune` 的桌面工作台界面与依赖下载引导页 |
| `crates/manga-cli` | 命令行批量翻译、分阶段调试与依赖检查安装入口 |

### 常用开发与打包命令

检查全工作区代码与 Clippy 规范：

```powershell
cargo gc clippy --all-targets -- -D warnings
```

运行 Debug 版桌面工作台或命令行依赖检查：

```powershell
cargo gc run -p manga-ui
cargo gc run -p manga-cli -- deps-check
```

构建用于本地测试的 Debug 静态安装器：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_setup.ps1 -OutDir dist -SetupName Ranga-Setup-Debug.exe -StaticCrt
```

执行完整 Release 编译、冒烟测试并打包便携 `.zip` 与单文件 `Setup.exe`：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_release.ps1 -Bundle none -Zip
```

如需在便携包中一并打入本地已下载的 `models/` 文件，可将 `-Bundle none` 替换为 `-Bundle dml`（不含 CUDA）或 `-Bundle full`。

关于配套的 GitHub Actions 持续集成、标签自动发版流程（`v*` 标签自动注入 `RANGA_UPDATE_REPO` 并产出 `Setup.exe`、便携 `.zip` 与 `SHA256SUMS.txt`）及 `scripts/release.ps1` 用法，请参阅 [docs/RELEASING.md](docs/RELEASING.md)。

## 致谢与开源协议

本项目基于以下开源框架与公开模型构建：

- 桌面图形界面基于 [anomalyco/rune](https://github.com/anomalyco/rune)。
- 模型推理基于 [ort](https://github.com/pykeio/ort) 与 [llama.cpp](https://github.com/ggml-org/llama.cpp)。
- 视觉与翻译模型权重来自 `ogkalu/comic-text-and-bubble-detector`、`NeuronCState/manga109-segmentation-bubble-onnx`、`Kellenok/PP-OCRv6_manga`、`rroke/PaddleOCR-VL-1.8-manga-ft-GGUF`（转换自 `sorryhyun/paddleocr-vl-1.8-manga-ft`）、`ogkalu/lama-manga-onnx-dynamic` 与 `tencent/Hy-MT3-1.8B-GGUF`。
- 嵌字默认字体使用 `crates/manga-typeset/assets` 中内嵌的 `LXGWMarkerGothic-Regular.ttf`。

本项目采用 Apache License 2.0 开源协议，详见 [Cargo.toml](Cargo.toml)。
