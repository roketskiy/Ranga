//! Child-process lifecycle manager for local `llama-server` running `Hy-MT3-1.8B-Q8_0.gguf`.

use std::net::SocketAddr;
use std::net::TcpStream;
use std::net::ToSocketAddrs;
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::path::PathBuf;
use std::process::Child;
use std::process::Command;
use std::process::Stdio;
use std::time::Duration;
use std::time::Instant;

use crate::TranslateError;

/// RAII guard that shuts down a spawned local `llama-server` process when dropped.
pub struct LlamaServerGuard {
    child: Option<Child>,
    pub base_url: String,
}

impl Drop for LlamaServerGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            drop(child.kill());
            drop(child.wait());
        }
    }
}

impl LlamaServerGuard {
    /// Ensures a local `llama-server` is serving `model_path` at `server_url`.
    pub fn ensure_running(
        server_url: &str,
        model_path: &Path,
        models_dir: &Path,
        explicit_bin: Option<&Path>,
    ) -> Result<Self, TranslateError> {
        let trimmed = server_url.trim_end_matches('/');
        let root_url = trimmed.strip_suffix("/v1").unwrap_or(trimmed);
        let health_url = format!("{root_url}/health");

        let health_agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(2)))
            .build()
            .into();

        if is_healthy(&health_agent, &health_url) {
            return Ok(Self {
                child: None,
                base_url: server_url.to_string(),
            });
        }

        if !model_path.is_file() {
            return Err(TranslateError::Config(format!(
                "GGUF model not found at {}",
                model_path.display()
            )));
        }

        let bin = find_llama_server(models_dir, explicit_bin)?;
        ensure_llama_gpu_available(&bin)?;
        let port = extract_port(root_url).unwrap_or(8089);
        let stderr = if std::env::var_os("RANGA_LLAMA_LOG").is_some() {
            Stdio::inherit()
        } else {
            Stdio::null()
        };
        eprintln!("llama-server: {}", bin.display());

        let mut command = Command::new(&bin);
        #[cfg(windows)]
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        let mut child = command
            .args([
                "-m",
                &model_path.to_string_lossy(),
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "-c",
                "2048",
                "-np",
                "4",
                "-cb",
                "-fa",
                "on",
                "-ngl",
                "99",
                "--no-webui",
            ])
            .stdout(Stdio::null())
            .stderr(stderr)
            .spawn()
            .map_err(|err| {
                TranslateError::Server(format!("Failed to launch {}: {err}", bin.display()))
            })?;

        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline {
            if let Ok(Some(status)) = child.try_wait() {
                return Err(TranslateError::Server(format!(
                    "llama-server exited early with status {status}"
                )));
            }
            if is_healthy(&health_agent, &health_url) {
                return Ok(Self {
                    child: Some(child),
                    base_url: server_url.to_string(),
                });
            }
            std::thread::sleep(Duration::from_millis(40));
        }

        drop(child.kill());
        drop(child.wait());
        Err(TranslateError::Server(format!(
            "Timed out waiting for llama-server health at {health_url}"
        )))
    }
}

fn is_healthy(agent: &ureq::Agent, health_url: &str) -> bool {
    if let Some(addr) = parse_loopback_addr(health_url)
        && TcpStream::connect_timeout(&addr, Duration::from_millis(40)).is_err()
    {
        return false;
    }
    matches!(agent.get(health_url).call(), Ok(resp) if resp.status() == 200)
}

fn parse_loopback_addr(url: &str) -> Option<SocketAddr> {
    let after_scheme = url.split("://").nth(1).unwrap_or(url);
    let host_port = after_scheme.split('/').next()?;
    host_port.to_socket_addrs().ok()?.next()
}

fn extract_port(url: &str) -> Option<u16> {
    let after_scheme = url.split("://").nth(1).unwrap_or(url);
    let host_port = after_scheme.split('/').next()?;
    host_port.rsplit(':').next()?.parse::<u16>().ok()
}

fn ensure_llama_gpu_available(bin: &Path) -> Result<(), TranslateError> {
    let mut cmd = Command::new(bin);
    cmd.arg("--list-devices")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    let output = cmd.output().map_err(|err| {
        TranslateError::Server(format!(
            "Failed to probe GPU devices via {}: {err}",
            bin.display()
        ))
    })?;
    if !output.status.success() {
        let err_msg = String::from_utf8_lossy(&output.stderr);
        return Err(TranslateError::Server(format!(
            "llama-server GPU check failed at {}: {}",
            bin.display(),
            err_msg.trim()
        )));
    }
    let devices = String::from_utf8_lossy(&output.stdout);
    let has_gpu = devices.lines().any(|line| {
        let lower = line.to_ascii_lowercase();
        lower.contains("cuda")
            || lower.contains("vulkan")
            || lower.contains("metal")
            || lower.contains("rocm")
    });
    if !has_gpu {
        return Err(TranslateError::Server(format!(
            "GPU is required for local translation, but {} reported no CUDA/Vulkan device (devices: {})",
            bin.display(),
            devices.trim()
        )));
    }
    Ok(())
}

fn find_llama_server(
    models_dir: &Path,
    explicit: Option<&Path>,
) -> Result<PathBuf, TranslateError> {
    #[cfg(target_os = "windows")]
    let exe_name = "llama-server.exe";
    #[cfg(not(target_os = "windows"))]
    let exe_name = "llama-server";

    if let Some(p) = explicit
        && p.is_file()
    {
        return Ok(p.to_path_buf());
    }
    let mut candidates = vec![
        models_dir.join("llama-cuda").join(exe_name),
        models_dir.join("llama").join(exe_name),
        models_dir.join(exe_name),
        PathBuf::from("models/llama").join(exe_name),
    ];
    if let Ok(exe) = std::env::current_exe() {
        for dir in exe.ancestors().skip(1).take(4) {
            candidates.push(dir.join("models").join("llama-cuda").join(exe_name));
            candidates.push(dir.join("models").join("llama").join(exe_name));
        }
    }
    for c in candidates {
        if c.is_file() {
            return Ok(c);
        }
    }
    Err(TranslateError::Server(format!(
        "Could not locate {exe_name} under {}/llama",
        models_dir.display()
    )))
}
