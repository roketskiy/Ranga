# Ranga CI & GitHub Release Guide

本文档说明仓库配套的 GitHub Actions 持续集成与自动发版流水线。

## 1. 工作流概览

| 工作流文件 | 触发条件 | 核心动作 |
| --- | --- | --- |
| [ci.yml](../.github/workflows/ci.yml) | 推送至 `main`/`master`、PR（忽略纯文档修改）、手动触发 | 缓存 Rust 依赖并执行严格 Clippy（`-D warnings`）、工作区测试、Debug 编译与 Windows EXE 图标/元数据探测 |
| [release.yml](../.github/workflows/release.yml) | 推送 `v*` 标签（如 `v0.1.0`）或手动触发试构建 | 校验标签与 `Cargo.toml` 版本一致性、注入 `RANGA_UPDATE_REPO` 编译 Release、生成 `Setup.exe` 与便携 `.zip`、在临时目录执行静默安装/PE 资源/卸载端到端验证、生成 `SHA256SUMS.txt` 并发布 GitHub Release |

## 2. 发布资产与应用内自动更新约定

每次推送 `vX.Y.Z` 标签后，[release.yml](../.github/workflows/release.yml) 会自动附加 3 个产物到对应 GitHub Release：

- `Ranga-v<version>-<timestamp>-<sha>-win64-Setup.exe`：静态链接 CRT 的轻量安装与卸载程序，首次运行自动安装至 `%LOCALAPPDATA%\Programs\Ranga`。
- `Ranga-v<version>-<timestamp>-<sha>-win64.zip`：绿色便携压缩包，同时被桌面端内建更新器（`crates/manga-install/src/updater.rs`）识别用于自动更新（通过编译时注入的 `RANGA_UPDATE_REPO=<owner>/<repo>` 查询 GitHub `/releases/latest`）。
- `SHA256SUMS.txt`：安装器与便携压缩包的 SHA-256 校验清单。

## 3. 日常发版步骤

1. 确保 `master`/`main` 工作区干净并通过验证。
2. 运行本地发版脚本创建版本提交与带注释标签（支持 `-DryRun` 预演）：
   ```powershell
   # 仅本地升级版本号（例如 patch/minor/major）并打 tag
   pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\release.ps1 -Bump patch

   # 直接沿用当前 Cargo.toml 版本（例如首个 v0.1.0）打 tag 并推送触发发版
   pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\release.ps1 -Push
   ```
3. 推送 `git push origin HEAD --follow-tags` 后，GitHub Actions 会自动完成构建、端到端验证、校验和生成与 Release 发布。若需在不发正式 Release 的情况下测试云端打包，可在 GitHub Actions 页面手动触发 `Release` 工作流（`workflow_dispatch`），产物会保留在 Workflow Artifacts 中。
