//! Child-process lifecycle manager for local `llama-server` running `Hy-MT3-1.8B-Q8_0.gguf`.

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

        if is_healthy(&health_url) {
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
        let port = extract_port(root_url).unwrap_or(8089);

        let mut child = Command::new(&bin)
            .args([
                "-m",
                &model_path.to_string_lossy(),
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "-c",
                "4096",
                "-ngl",
                "99",
                "--no-webui",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|err| TranslateError::Server(format!("Failed to launch {}: {err}", bin.display())))?;

        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline {
            if let Ok(Some(status)) = child.try_wait() {
                return Err(TranslateError::Server(format!(
                    "llama-server exited early with status {status}"
                )));
            }
            if is_healthy(&health_url) {
                return Ok(Self {
                    child: Some(child),
                    base_url: server_url.to_string(),
                });
            }
            std::thread::sleep(Duration::from_millis(300));
        }

        drop(child.kill());
        drop(child.wait());
        Err(TranslateError::Server(format!(
            "Timed out waiting for llama-server health at {health_url}"
        )))
    }
}

fn is_healthy(health_url: &str) -> bool {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(2)))
        .build()
        .into();
    matches!(agent.get(health_url).call(), Ok(resp) if resp.status() == 200)
}

fn extract_port(url: &str) -> Option<u16> {
    let after_scheme = url.split("://").nth(1).unwrap_or(url);
    let host_port = after_scheme.split('/').next()?;
    host_port.rsplit(':').next()?.parse::<u16>().ok()
}

fn find_llama_server(models_dir: &Path, explicit: Option<&Path>) -> Result<PathBuf, TranslateError> {
    #[cfg(target_os = "windows")]
    let exe_name = "llama-server.exe";
    #[cfg(not(target_os = "windows"))]
    let exe_name = "llama-server";

    if let Some(p) = explicit
        && p.is_file()
    {
        return Ok(p.to_path_buf());
    }
    let candidates = [
        models_dir.join("llama").join(exe_name),
        models_dir.join(exe_name),
        PathBuf::from("models/llama").join(exe_name),
    ];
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
