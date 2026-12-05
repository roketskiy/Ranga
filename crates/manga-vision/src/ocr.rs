//! Stage 3: Japanese manga recognition using `PaddleOCR-VL-1.8-manga-ft` via `llama-server`.

use std::io::Cursor;
use std::net::SocketAddr;
use std::net::TcpListener;
use std::net::TcpStream;
use std::net::ToSocketAddrs;
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::path::PathBuf;
use std::process::Child;
use std::process::Command;
use std::process::Stdio;
use std::sync::Mutex;
use std::time::Duration;
use std::time::Instant;

use image::DynamicImage;
use image::ImageEncoder;
use image::codecs::png::PngEncoder;
use manga_core::BubbleRegion;
use serde::Deserialize;
use serde::Serialize;

use crate::VisionError;
use crate::runtime::ModelPaths;

const OCR_PARALLEL_SLOTS: usize = 2;

/// Managed local `llama-server` multimodal session for Stage 3 manga OCR.
pub struct OcrSessions {
    child: Option<Child>,
    completions_url: String,
    agent: ureq::Agent,
}

impl Drop for OcrSessions {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            drop(child.kill());
            drop(child.wait());
        }
    }
}

impl OcrSessions {
    /// Starts a local multimodal `llama-server` hosting `PaddleOCR-VL-1.8-manga-ft`.
    pub fn load(models: &ModelPaths) -> Result<Self, VisionError> {
        if !models.ocr_vlm_model.is_file() {
            return Err(VisionError::OcrServer(format!(
                "OCR model not found at {}",
                models.ocr_vlm_model.display()
            )));
        }
        if !models.ocr_vlm_mmproj.is_file() {
            return Err(VisionError::OcrServer(format!(
                "OCR mmproj not found at {}",
                models.ocr_vlm_mmproj.display()
            )));
        }

        let bin = find_llama_server(&models.models_dir)?;
        ensure_llama_gpu_available(&bin)?;
        let port = pick_free_loopback_port()?;
        let root_url = format!("http://127.0.0.1:{port}");
        let health_url = format!("{root_url}/health");
        let completions_url = format!("{root_url}/v1/chat/completions");

        let stderr = if std::env::var_os("RANGA_LLAMA_LOG").is_some() {
            Stdio::inherit()
        } else {
            Stdio::null()
        };
        eprintln!("llama-server (OCR): {}", bin.display());

        let mut command = Command::new(&bin);
        #[cfg(windows)]
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        let mut child = command
            .args([
                "-m",
                &models.ocr_vlm_model.to_string_lossy(),
                "--mmproj",
                &models.ocr_vlm_mmproj.to_string_lossy(),
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--jinja",
                "-ngl",
                "99",
                "--mmproj-offload",
                "-c",
                "4096",
                "-np",
                &OCR_PARALLEL_SLOTS.to_string(),
                "-fa",
                "on",
                "--temp",
                "0",
                "--no-webui",
            ])
            .stdout(Stdio::null())
            .stderr(stderr)
            .spawn()
            .map_err(|err| {
                VisionError::OcrServer(format!("Failed to launch {}: {err}", bin.display()))
            })?;

        let health_agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(2)))
            .build()
            .into();
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut ready = false;
        while Instant::now() < deadline {
            if let Ok(Some(status)) = child.try_wait() {
                return Err(VisionError::OcrServer(format!(
                    "OCR llama-server exited early with status {status}"
                )));
            }
            if is_healthy(&health_agent, &health_url) {
                ready = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(40));
        }

        if !ready {
            drop(child.kill());
            drop(child.wait());
            return Err(VisionError::OcrServer(format!(
                "Timed out waiting for OCR llama-server health at {health_url}"
            )));
        }

        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(60)))
            .build()
            .into();
        Ok(Self {
            child: Some(child),
            completions_url,
            agent,
        })
    }
}

/// Recognizes Japanese text inside every `BubbleRegion` on a single page.
pub fn recognize_page_ocr(
    models: &ModelPaths,
    image: &DynamicImage,
    regions: &mut [BubbleRegion],
) -> Result<(), VisionError> {
    let mut sessions = OcrSessions::load(models)?;
    recognize_page_ocr_with_sessions(&mut sessions, image, regions)
}

/// Runs Stage 3 manga recognition on one page using a preloaded `OcrSessions` server.
pub fn recognize_page_ocr_with_sessions(
    sessions: &mut OcrSessions,
    image: &DynamicImage,
    regions: &mut [BubbleRegion],
) -> Result<(), VisionError> {
    let mut one = [(image, regions)];
    recognize_pages_ocr_with_sessions(sessions, &mut one)
}

/// Runs Stage 3 manga recognition across pages concurrently over the loaded VLM server slots.
pub fn recognize_pages_ocr_with_sessions(
    sessions: &mut OcrSessions,
    pages: &mut [(&DynamicImage, &mut [BubbleRegion])],
) -> Result<(), VisionError> {
    struct BubbleJob {
        page_idx: usize,
        region_idx: usize,
        data_url: String,
    }

    let mut jobs = Vec::new();
    for (page_idx, (image, regions)) in pages.iter_mut().enumerate() {
        let rgb = image.to_rgb8();
        let (img_w, img_h) = rgb.dimensions();
        for (region_idx, region) in regions.iter_mut().enumerate() {
            region.source_ja.clear();
            let has_main_line = region.lines.iter().any(|l| !l.is_furigana);
            if !has_main_line || img_w == 0 || img_h == 0 {
                continue;
            }
            let data_url = encode_bubble_crop_data_url(&rgb, region)?;
            jobs.push(BubbleJob {
                page_idx,
                region_idx,
                data_url,
            });
        }
    }

    if jobs.is_empty() {
        return Ok(());
    }

    let next_job = Mutex::new(0usize);
    let results: Mutex<Vec<(usize, usize, String)>> = Mutex::new(Vec::with_capacity(jobs.len()));
    let first_err: Mutex<Option<VisionError>> = Mutex::new(None);
    let worker_count = OCR_PARALLEL_SLOTS.min(jobs.len());

    std::thread::scope(|scope| {
        for _ in 0..worker_count {
            scope.spawn(|| {
                loop {
                    if first_err
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .is_some()
                    {
                        break;
                    }
                    let job_idx = {
                        let mut idx = next_job
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if *idx >= jobs.len() {
                            break;
                        }
                        let cur = *idx;
                        *idx += 1;
                        cur
                    };
                    let job = &jobs[job_idx];
                    match query_ocr_vlm(&sessions.agent, &sessions.completions_url, &job.data_url) {
                        Ok(text) => {
                            results
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .push((job.page_idx, job.region_idx, text));
                        }
                        Err(err) => {
                            let mut guard = first_err
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            if guard.is_none() {
                                *guard = Some(err);
                            }
                            break;
                        }
                    }
                }
            });
        }
    });

    if let Some(err) = first_err
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
    {
        return Err(err);
    }

    let collected = results
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (page_idx, region_idx, text) in collected {
        pages[page_idx].1[region_idx].source_ja = text;
    }

    Ok(())
}

fn encode_bubble_crop_data_url(
    rgb: &image::RgbImage,
    region: &BubbleRegion,
) -> Result<String, VisionError> {
    let (img_w, img_h) = rgb.dimensions();
    let pad = 4i32;
    let mut x0 = (region.bbox.x.floor() as i32 - pad).max(0);
    let mut y0 = (region.bbox.y.floor() as i32 - pad).max(0);
    let mut x1 = (region.bbox.right().ceil() as i32 + pad).min(img_w as i32);
    let mut y1 = (region.bbox.bottom().ceil() as i32 + pad).min(img_h as i32);

    // Ensure crop dimensions stay safely above vision patch size even on tiny free-text boxes.
    const MIN_SIDE: i32 = 28;
    if x1 - x0 < MIN_SIDE {
        let extra = (MIN_SIDE - (x1 - x0) + 1) / 2;
        x0 = (x0 - extra).max(0);
        x1 = (x0 + MIN_SIDE).min(img_w as i32);
        x0 = (x1 - MIN_SIDE).max(0);
    }
    if y1 - y0 < MIN_SIDE {
        let extra = (MIN_SIDE - (y1 - y0) + 1) / 2;
        y0 = (y0 - extra).max(0);
        y1 = (y0 + MIN_SIDE).min(img_h as i32);
        y0 = (y1 - MIN_SIDE).max(0);
    }

    let cw = (x1 - x0).max(1) as u32;
    let ch = (y1 - y0).max(1) as u32;
    let crop = image::imageops::crop_imm(rgb, x0 as u32, y0 as u32, cw, ch).to_image();

    let mut png_bytes = Vec::new();
    let encoder = PngEncoder::new(Cursor::new(&mut png_bytes));
    encoder.write_image(crop.as_raw(), cw, ch, image::ExtendedColorType::Rgb8)?;

    Ok(format!(
        "data:image/png;base64,{}",
        encode_base64(&png_bytes)
    ))
}

fn query_ocr_vlm(
    agent: &ureq::Agent,
    completions_url: &str,
    data_url: &str,
) -> Result<String, VisionError> {
    #[derive(Serialize)]
    struct ImageUrl<'a> {
        url: &'a str,
    }
    #[derive(Serialize)]
    #[serde(tag = "type", rename_all = "snake_case")]
    enum ContentPart<'a> {
        ImageUrl { image_url: ImageUrl<'a> },
        Text { text: &'a str },
    }
    #[derive(Serialize)]
    struct Message<'a> {
        role: &'a str,
        content: [ContentPart<'a>; 2],
    }
    #[derive(Serialize)]
    struct Request<'a> {
        model: &'a str,
        temperature: f32,
        max_tokens: u32,
        messages: [Message<'a>; 1],
    }
    #[derive(Deserialize)]
    struct ChoiceMessage {
        content: Option<String>,
    }
    #[derive(Deserialize)]
    struct Choice {
        message: ChoiceMessage,
    }
    #[derive(Deserialize)]
    struct Response {
        choices: Vec<Choice>,
    }

    let req = Request {
        model: "paddleocr-vl",
        temperature: 0.0,
        max_tokens: 128,
        messages: [Message {
            role: "user",
            content: [
                ContentPart::ImageUrl {
                    image_url: ImageUrl { url: data_url },
                },
                ContentPart::Text { text: "OCR:" },
            ],
        }],
    };

    let mut resp = agent
        .post(completions_url)
        .send_json(&req)
        .map_err(|err| VisionError::OcrServer(format!("OCR request failed: {err}")))?;
    let parsed: Response = resp
        .body_mut()
        .read_json()
        .map_err(|err| VisionError::OcrServer(format!("OCR response parse failed: {err}")))?;
    let raw = parsed
        .choices
        .into_iter()
        .next()
        .and_then(|c| c.message.content)
        .unwrap_or_default();
    Ok(join_ocr_lines(&raw))
}

/// Joins multi-column `\n` breaks emitted by `PaddleOCR-VL-1.8-manga-ft` into one line.
fn join_ocr_lines(raw: &str) -> String {
    let cleaned = raw.replace('\r', "");
    let mut out = String::new();
    for raw_line in cleaned.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let (Some(prev), Some(next)) = (out.chars().last(), line.chars().next())
            && prev.is_ascii_alphanumeric()
            && next.is_ascii_alphanumeric()
        {
            out.push(' ');
        }
        out.push_str(line);
    }
    out
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn pick_free_loopback_port() -> Result<u16, VisionError> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|err| VisionError::OcrServer(format!("Failed to bind loopback port: {err}")))?;
    let port = listener
        .local_addr()
        .map_err(|err| VisionError::OcrServer(format!("Failed to read local port: {err}")))?
        .port();
    Ok(port)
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

fn ensure_llama_gpu_available(bin: &Path) -> Result<(), VisionError> {
    let mut cmd = Command::new(bin);
    cmd.arg("--list-devices")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    let output = cmd.output().map_err(|err| {
        VisionError::OcrServer(format!(
            "Failed to probe GPU devices via {}: {err}",
            bin.display()
        ))
    })?;
    if !output.status.success() {
        let err_msg = String::from_utf8_lossy(&output.stderr);
        return Err(VisionError::OcrServer(format!(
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
        return Err(VisionError::OcrServer(format!(
            "GPU is required for OCR, but {} reported no CUDA/Vulkan device (devices: {})",
            bin.display(),
            devices.trim()
        )));
    }
    Ok(())
}

fn find_llama_server(models_dir: &Path) -> Result<PathBuf, VisionError> {
    #[cfg(target_os = "windows")]
    let exe_name = "llama-server.exe";
    #[cfg(not(target_os = "windows"))]
    let exe_name = "llama-server";

    let mut candidates = vec![
        models_dir.join("llama-cuda").join(exe_name),
        models_dir.join("llama").join(exe_name),
        models_dir.join(exe_name),
        PathBuf::from("models/llama-cuda").join(exe_name),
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
    Err(VisionError::OcrServer(format!(
        "Could not locate {exe_name} under {}",
        models_dir.display()
    )))
}
