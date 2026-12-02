//! Startup-only update feed check, archive verification, staging, and atomic apply helper.

use std::fs::File;
use std::io::Read;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;

use serde::Deserialize;

use crate::archive::extract_zip_file_with_progress;
use crate::error::InstallError;
use crate::receipt::UI_EXE_NAME;
use crate::receipt::now_unix_secs;
use crate::receipt::read_receipt;
use crate::receipt::updates_cache_dir;
use crate::receipt::write_receipt;
use crate::sha256::Sha256Hasher;
use crate::swap::swap_staged_into_root;
use crate::win;

const GITHUB_MIRRORS: &[&str] = &["https://gh-proxy.com/", "https://ghfast.top/"];

/// Discovered newer release metadata ready to download and stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpdateRelease {
    pub version: String,
    pub notes: String,
    pub download_url: String,
    pub asset_name: String,
    pub size: u64,
    pub sha256: Option<String>,
}

/// Verified, extracted update directory staged beside the installation root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedUpdate {
    pub version: String,
    pub staged_dir: PathBuf,
    pub updater_exe: PathBuf,
    pub sha256: String,
}

#[derive(Deserialize)]
struct DirectFeedJson {
    version: String,
    #[serde(default)]
    notes: String,
    url: String,
    #[serde(default)]
    asset_name: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    sha256: Option<String>,
}

#[derive(Deserialize)]
struct GitHubReleaseJson {
    tag_name: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    assets: Vec<GitHubAssetJson>,
}

#[derive(Deserialize)]
struct GitHubAssetJson {
    name: String,
    #[serde(default)]
    browser_download_url: Option<String>,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    digest: Option<String>,
}

/// Returns the configured update feed URL, or `None` when no GitHub repo / feed is configured yet.
#[must_use]
pub fn configured_update_feed() -> Option<String> {
    if let Ok(env_feed) = std::env::var("RANGA_UPDATE_FEED") {
        let trimmed = env_feed.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    if let Some(compile_feed) = option_env!("RANGA_UPDATE_FEED") {
        let trimmed = compile_feed.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    if let Some(repo) = option_env!("RANGA_UPDATE_REPO") {
        let trimmed = repo.trim().trim_matches('/');
        if !trimmed.is_empty() {
            return Some(format!(
                "https://api.github.com/repos/{trimmed}/releases/latest"
            ));
        }
    }
    None
}

/// Checks once at startup whether a newer update exists; returns `Ok(None)` immediately when unconfigured.
pub fn check_once_for_update(
    current_version: &str,
    proxy_url: Option<&str>,
) -> Result<Option<UpdateRelease>, InstallError> {
    let Some(feed_url) = configured_update_feed() else {
        return Ok(None);
    };
    check_feed_url(&feed_url, current_version, proxy_url)
}

/// Checks a specific feed URL (either direct release JSON or GitHub `/releases/latest` JSON).
pub fn check_feed_url(
    feed_url: &str,
    current_version: &str,
    proxy_url: Option<&str>,
) -> Result<Option<UpdateRelease>, InstallError> {
    let body = fetch_json_text(feed_url, current_version, proxy_url)?;
    let release = if let Ok(direct) = serde_json::from_str::<DirectFeedJson>(&body) {
        let asset_name = if direct.asset_name.trim().is_empty() {
            format!(
                "Ranga-v{}-win64.zip",
                direct.version.trim_start_matches(['v', 'V'])
            )
        } else {
            direct.asset_name
        };
        UpdateRelease {
            version: normalize_version(&direct.version),
            notes: direct.notes,
            download_url: direct.url,
            asset_name,
            size: direct.size,
            sha256: direct.sha256.and_then(|s| normalize_sha256(&s)),
        }
    } else if let Ok(gh) = serde_json::from_str::<GitHubReleaseJson>(&body) {
        if gh.draft || gh.prerelease {
            return Ok(None);
        }
        let Some(asset) = gh.assets.into_iter().find(|a| {
            let lower = a.name.to_ascii_lowercase();
            lower.ends_with(".zip") && (lower.contains("win64") || lower.contains("windows-x64"))
        }) else {
            return Ok(None);
        };
        let Some(url) = asset.browser_download_url else {
            return Ok(None);
        };
        UpdateRelease {
            version: normalize_version(&gh.tag_name),
            notes: gh.body.unwrap_or_default(),
            download_url: url,
            asset_name: asset.name,
            size: asset.size,
            sha256: asset.digest.and_then(|s| normalize_sha256(&s)),
        }
    } else {
        return Err(InstallError::Network {
            url: feed_url.to_string(),
            reason: "无法解析更新清单 JSON".to_string(),
        });
    };

    if is_newer_version(current_version, &release.version) {
        Ok(Some(release))
    } else {
        Ok(None)
    }
}

/// Downloads an update archive, verifies byte count and SHA-256, unpacks beside `install_dir`, and prepares helper.
pub fn download_and_stage_update(
    release: &UpdateRelease,
    install_dir: &Path,
    proxy_url: Option<&str>,
    mut on_progress: impl FnMut(f32, &str),
) -> Result<StagedUpdate, InstallError> {
    let Some(parent) = install_dir.parent() else {
        return Err(InstallError::System(format!(
            "安装目录 {} 缺少父目录",
            install_dir.display()
        )));
    };
    let cache_dir = updates_cache_dir();
    std::fs::create_dir_all(&cache_dir).map_err(|source| InstallError::Io {
        path: cache_dir.clone(),
        source,
    })?;

    let archive_path = cache_dir.join(&release.asset_name);
    on_progress(0.05, &format!("正在下载 v{} 更新包…", release.version));
    let actual_sha =
        download_verified_archive(release, &archive_path, proxy_url, |downloaded, total| {
            let frac = if total > 0 {
                (downloaded as f32 / total as f32).clamp(0.0, 1.0)
            } else {
                0.5
            };
            on_progress(
                0.05 + frac * 0.65,
                &format!(
                    "正在下载 v{} ({}%)",
                    release.version,
                    (frac * 100.0).round() as u32
                ),
            );
        })?;

    let folder_name = install_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("Ranga");
    let staged_dir = parent.join(format!(".{folder_name}.staged"));
    if staged_dir.exists() {
        drop(std::fs::remove_dir_all(&staged_dir));
    }

    on_progress(0.75, "正在校验并预解压更新文件…");
    extract_zip_file_with_progress(&archive_path, &staged_dir, |done, total, name| {
        let frac = if total > 0 {
            (done as f32 / total as f32).clamp(0.0, 1.0)
        } else {
            1.0
        };
        on_progress(0.75 + frac * 0.20, &format!("正在解压 {name}"));
    })?;
    normalize_staged_root(&staged_dir)?;

    let staged_ui_exe = staged_dir.join(UI_EXE_NAME);
    if !staged_ui_exe.is_file() {
        drop(std::fs::remove_dir_all(&staged_dir));
        return Err(InstallError::Archive(format!("更新包内缺少 {UI_EXE_NAME}")));
    }

    let updater_exe = cache_dir.join("manga-updater.exe");
    if updater_exe.exists() {
        drop(std::fs::remove_file(&updater_exe));
    }
    if std::fs::hard_link(&staged_ui_exe, &updater_exe).is_err() {
        std::fs::copy(&staged_ui_exe, &updater_exe).map_err(|source| InstallError::Io {
            path: updater_exe.clone(),
            source,
        })?;
    }

    on_progress(
        1.0,
        &format!("v{} 已就绪，点击重启完成原子切换", release.version),
    );
    Ok(StagedUpdate {
        version: release.version.clone(),
        staged_dir,
        updater_exe,
        sha256: actual_sha,
    })
}

/// Launches the external staged helper (`--apply-update`) so caller can exit and release file locks.
pub fn launch_apply_update(
    staged: &StagedUpdate,
    install_dir: &Path,
    wait_pid: u32,
    relaunch: bool,
) -> Result<(), InstallError> {
    let mut args = vec![
        "--apply-update".to_string(),
        "--wait".to_string(),
        wait_pid.to_string(),
        "--root".to_string(),
        install_dir.to_string_lossy().into_owned(),
        "--staged".to_string(),
        staged.staged_dir.to_string_lossy().into_owned(),
        "--version".to_string(),
        staged.version.clone(),
    ];
    if relaunch {
        args.push("--relaunch".to_string());
    }
    let cache_dir = updates_cache_dir();
    win::spawn_detached(&staged.updater_exe, Some(&cache_dir), &args)
}

/// Runs `--apply-update` inside the helper process outside `root` and returns process exit code.
#[must_use]
pub fn apply_update_from_cli(args: &[String]) -> i32 {
    if args.get(1).map(String::as_str) != Some("--apply-update") {
        return -1;
    }
    match run_apply_update(&args[2..]) {
        Ok(()) => 0,
        Err(err) => {
            eprintln!("Ranga apply-update failed: {err}");
            1
        }
    }
}

fn run_apply_update(args: &[String]) -> Result<(), InstallError> {
    let mut wait_pid = 0u32;
    let mut root: Option<PathBuf> = None;
    let mut staged: Option<PathBuf> = None;
    let mut version = String::new();
    let mut relaunch = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--wait" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    wait_pid = v.parse().unwrap_or(0);
                }
            }
            "--root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    root = Some(PathBuf::from(v));
                }
            }
            "--staged" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    staged = Some(PathBuf::from(v));
                }
            }
            "--version" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    version = v.clone();
                }
            }
            "--relaunch" => {
                relaunch = true;
            }
            _ => {}
        }
        i += 1;
    }

    let root = root.ok_or_else(|| InstallError::System("缺少 --root 参数".to_string()))?;
    let staged = staged.ok_or_else(|| InstallError::System("缺少 --staged 参数".to_string()))?;
    if version.is_empty() {
        return Err(InstallError::System("缺少 --version 参数".to_string()));
    }

    if wait_pid != 0 && !win::wait_for_pid_exit(wait_pid, Duration::from_secs(30)) {
        eprintln!(
            "warning: process {wait_pid} still running after wait timeout; proceeding to atomic rename retry"
        );
    }

    let prev_receipt = read_receipt(&root);
    swap_staged_into_root(&root, &staged)?;

    if let Some(mut receipt) = prev_receipt {
        receipt.version = version.clone();
        receipt.installed_at_unix = now_unix_secs();
        receipt.install_dir = root.clone();
        write_receipt(&root, &receipt)?;
    }
    drop(win::refresh_registered_version(&root, &version));

    if relaunch {
        let exe = root.join(UI_EXE_NAME);
        win::spawn_detached(&exe, Some(&root), &[])?;
    }
    Ok(())
}

/// Compares semantic versions (`0.1.0` < `0.2.0`), returning `true` when `candidate` is newer.
#[must_use]
pub fn is_newer_version(current: &str, candidate: &str) -> bool {
    let cur = normalize_version(current);
    let cand = normalize_version(candidate);
    if cur == cand || cand.is_empty() {
        return false;
    }
    match (parse_semver(&cur), parse_semver(&cand)) {
        (Some(a), Some(b)) => b > a,
        _ => cur != cand,
    }
}

fn normalize_version(v: &str) -> String {
    v.trim().trim_start_matches(['v', 'V']).to_string()
}

fn parse_semver(v: &str) -> Option<(u64, u64, u64)> {
    let core = v.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    Some((major, minor, patch))
}

fn normalize_sha256(raw: &str) -> Option<String> {
    let hex = raw
        .trim()
        .strip_prefix("sha256:")
        .unwrap_or(raw.trim())
        .to_ascii_lowercase();
    (hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit())).then_some(hex)
}

fn fetch_json_text(
    url: &str,
    current_version: &str,
    proxy_url: Option<&str>,
) -> Result<String, InstallError> {
    let mut proxies: Vec<Option<&str>> = Vec::new();
    if let Some(p) = proxy_url.filter(|p| !p.trim().is_empty()) {
        proxies.push(Some(p.trim()));
    }
    proxies.push(None);

    let ua = format!("Ranga/{current_version}");
    let mut last_err = String::from("未知错误");
    for candidate_proxy in proxies {
        let mut builder = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(10)))
            .timeout_recv_body(Some(Duration::from_secs(15)));
        if let Some(proxy_str) = candidate_proxy
            && let Ok(proxy) = ureq::Proxy::new(proxy_str)
        {
            builder = builder.proxy(Some(proxy));
        }
        let agent = ureq::Agent::new_with_config(builder.build());
        match agent
            .get(url)
            .header("User-Agent", &ua)
            .header("Accept", "application/json")
            .call()
        {
            Ok(mut resp) => {
                return resp
                    .body_mut()
                    .read_to_string()
                    .map_err(|e| InstallError::Network {
                        url: url.to_string(),
                        reason: e.to_string(),
                    });
            }
            Err(err) => {
                last_err = err.to_string();
            }
        }
    }
    Err(InstallError::Network {
        url: url.to_string(),
        reason: last_err,
    })
}

fn download_verified_archive(
    release: &UpdateRelease,
    dest: &Path,
    proxy_url: Option<&str>,
    mut on_bytes: impl FnMut(u64, u64),
) -> Result<String, InstallError> {
    let mut urls = vec![release.download_url.clone()];
    if release.download_url.starts_with("https://github.com/") {
        for mirror in GITHUB_MIRRORS {
            urls.push(format!("{mirror}{}", release.download_url));
        }
    }

    let mut proxies: Vec<Option<&str>> = Vec::new();
    if let Some(p) = proxy_url.filter(|p| !p.trim().is_empty()) {
        proxies.push(Some(p.trim()));
    }
    proxies.push(None);

    let tmp = dest.with_extension("download.tmp");
    let mut last_err = String::from("未知错误");

    for url in &urls {
        for candidate_proxy in &proxies {
            let mut builder = ureq::Agent::config_builder()
                .timeout_connect(Some(Duration::from_secs(15)))
                .timeout_recv_body(Some(Duration::from_secs(120)));
            if let Some(proxy_str) = candidate_proxy
                && let Ok(proxy) = ureq::Proxy::new(proxy_str)
            {
                builder = builder.proxy(Some(proxy));
            }
            let agent = ureq::Agent::new_with_config(builder.build());
            let Ok(resp) = agent
                .get(url)
                .header("User-Agent", "Ranga-Updater/1.0")
                .call()
            else {
                last_err = format!("连接 {url} 失败");
                continue;
            };

            let content_len = resp
                .headers()
                .get("content-length")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(release.size);

            let mut reader = resp.into_body().into_reader();
            let mut out = File::create(&tmp).map_err(|source| InstallError::Io {
                path: tmp.clone(),
                source,
            })?;
            let mut hasher = Sha256Hasher::new();
            let mut written = 0u64;
            let mut buf = vec![0u8; 64 * 1024];

            let mut read_failed = false;
            loop {
                match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        out.write_all(&buf[..n])
                            .map_err(|source| InstallError::Io {
                                path: tmp.clone(),
                                source,
                            })?;
                        hasher.update(&buf[..n]);
                        written = written.saturating_add(n as u64);
                        on_bytes(written, content_len);
                    }
                    Err(err) => {
                        last_err = err.to_string();
                        read_failed = true;
                        break;
                    }
                }
            }
            if read_failed {
                drop(out);
                drop(std::fs::remove_file(&tmp));
                continue;
            }
            out.flush().map_err(|source| InstallError::Io {
                path: tmp.clone(),
                source,
            })?;
            drop(out);

            if release.size > 0 && written != release.size {
                drop(std::fs::remove_file(&tmp));
                return Err(InstallError::Integrity(format!(
                    "下载大小不匹配（实收 {written} 字节，预期 {} 字节）",
                    release.size
                )));
            }
            let actual_sha = hasher.finalize_hex();
            if let Some(expected_sha) = &release.sha256
                && &actual_sha != expected_sha
            {
                drop(std::fs::remove_file(&tmp));
                return Err(InstallError::Integrity(format!(
                    "SHA-256 校验未通过（期望 {expected_sha}，实际 {actual_sha}）"
                )));
            }
            if dest.exists() {
                drop(std::fs::remove_file(dest));
            }
            std::fs::rename(&tmp, dest).map_err(|source| InstallError::Io {
                path: dest.to_path_buf(),
                source,
            })?;
            return Ok(actual_sha);
        }
    }

    Err(InstallError::Network {
        url: release.download_url.clone(),
        reason: last_err,
    })
}

/// Flattens a single nested wrapper folder inside `staged_dir` when portable `.zip` archives wrap files.
fn normalize_staged_root(staged_dir: &Path) -> Result<(), InstallError> {
    if staged_dir.join(UI_EXE_NAME).is_file() {
        return Ok(());
    }
    let entries: Vec<PathBuf> = std::fs::read_dir(staged_dir)
        .map_err(|source| InstallError::Io {
            path: staged_dir.to_path_buf(),
            source,
        })?
        .filter_map(|res| res.ok().map(|e| e.path()))
        .collect();
    if entries.len() != 1 || !entries[0].is_dir() || !entries[0].join(UI_EXE_NAME).is_file() {
        return Ok(());
    }

    let wrapper = staged_dir.join(format!(".ranga-unwrap-{}", std::process::id()));
    std::fs::rename(&entries[0], &wrapper).map_err(|source| InstallError::Io {
        path: entries[0].clone(),
        source,
    })?;
    for child in std::fs::read_dir(&wrapper).map_err(|source| InstallError::Io {
        path: wrapper.clone(),
        source,
    })? {
        let child = child.map_err(|source| InstallError::Io {
            path: wrapper.clone(),
            source,
        })?;
        let Some(name) = child.path().file_name().map(ToOwned::to_owned) else {
            continue;
        };
        let dst = staged_dir.join(name);
        std::fs::rename(child.path(), &dst)
            .map_err(|source| InstallError::Io { path: dst, source })?;
    }
    drop(std::fs::remove_dir_all(&wrapper));
    Ok(())
}
