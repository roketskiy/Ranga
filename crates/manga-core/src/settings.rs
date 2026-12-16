//! Application-level persistent user settings stored in the OS user configuration directory.

use std::path::Path;
use std::path::PathBuf;

use serde::Deserialize;
use serde::Serialize;

use crate::error::CoreError;
use crate::model::DEFAULT_TRANSLATION_MODEL_FILENAME;
use crate::model::resolve_default_models_dir;
use crate::model::resolve_project_root;

/// Persisted translation engine selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineChoice {
    #[default]
    LocalHyMt3,
    RemoteOpenAi,
}

/// Persisted inference acceleration preference for dependency setup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccelerationChoice {
    Cuda,
    DirectMlVulkan,
}

/// Persisted HuggingFace download source preference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HfMirrorChoice {
    #[default]
    OfficialWithMirrorFallback,
    PreferMirror,
}

/// User-facing application settings persisted independently of temporary project workspaces.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    pub version: u32,
    pub engine: EngineChoice,
    pub local_model_path: String,
    pub remote_base_url: String,
    pub remote_api_key: String,
    pub remote_model: String,
    pub proxy_url: Option<String>,
    pub bubble_score_thresh: f32,
    pub text_det_thresh: f32,
    pub default_font_scale: f32,
    pub auto_clean_intermediates: bool,
    pub export_quality: crate::ExportQuality,
    pub setup_flavor: Option<AccelerationChoice>,
    pub setup_hf_policy: HfMirrorChoice,
    pub setup_include_translation: Option<bool>,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            version: 1,
            engine: EngineChoice::LocalHyMt3,
            local_model_path: resolve_default_models_dir()
                .join(DEFAULT_TRANSLATION_MODEL_FILENAME)
                .display()
                .to_string(),
            remote_base_url: "https://api.openai.com/v1".to_string(),
            remote_api_key: String::new(),
            remote_model: "gpt-4o-mini".to_string(),
            proxy_url: Some("http://127.0.0.1:7897".to_string()),
            bubble_score_thresh: 0.45,
            text_det_thresh: 0.20,
            default_font_scale: 1.00,
            auto_clean_intermediates: true,
            export_quality: crate::ExportQuality::default(),
            setup_flavor: None,
            setup_hf_policy: HfMirrorChoice::OfficialWithMirrorFallback,
            setup_include_translation: None,
        }
    }
}

impl AppSettings {
    /// Clamps numeric thresholds and normalizes optional proxy string.
    #[must_use]
    pub fn sanitized(mut self) -> Self {
        self.bubble_score_thresh = if self.bubble_score_thresh.is_finite() {
            self.bubble_score_thresh.clamp(0.10, 0.95)
        } else {
            0.45
        };
        self.text_det_thresh = if self.text_det_thresh.is_finite() {
            self.text_det_thresh.clamp(0.05, 0.90)
        } else {
            0.20
        };
        self.default_font_scale = if self.default_font_scale.is_finite() {
            self.default_font_scale.clamp(0.40, 2.50)
        } else {
            1.00
        };
        self.proxy_url = self
            .proxy_url
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty());
        if self.version == 0 {
            self.version = 1;
        }
        self
    }

    /// Loads settings from `path`, returning `Ok(None)` when no settings file exists yet.
    pub fn load_from_file(path: &Path) -> Result<Option<Self>, CoreError> {
        match std::fs::read_to_string(path) {
            Ok(raw) => {
                let parsed: Self = serde_json::from_str(&raw)?;
                Ok(Some(parsed.sanitized()))
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(source) => Err(CoreError::Io {
                path: path.to_path_buf(),
                source,
            }),
        }
    }

    /// Atomically saves settings to `path` via a sibling `.tmp` file.
    pub fn save_to_file(&self, path: &Path) -> Result<(), CoreError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|source| CoreError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let clean = self.clone().sanitized();
        let json = serde_json::to_string_pretty(&clean)?;
        let tmp = tmp_path_for(path);
        std::fs::write(&tmp, json).map_err(|source| CoreError::Io {
            path: tmp.clone(),
            source,
        })?;
        std::fs::rename(&tmp, path).map_err(|source| CoreError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(())
    }
}

/// Resolves the per-user settings file path (`%APPDATA%\Ranga\settings.json` on Windows).
///
/// Honors `RANGA_SETTINGS_PATH` when set so tests and custom deployments can isolate settings.
#[must_use]
pub fn resolve_user_settings_path() -> PathBuf {
    if let Some(override_path) = env_non_empty("RANGA_SETTINGS_PATH") {
        return PathBuf::from(override_path);
    }
    resolve_user_config_dir()
        .join("Ranga")
        .join("settings.json")
}

fn resolve_user_config_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Some(appdata) = env_non_empty("APPDATA") {
            return PathBuf::from(appdata);
        }
        if let Some(profile) = env_non_empty("USERPROFILE") {
            return PathBuf::from(profile).join("AppData").join("Roaming");
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = env_non_empty("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support");
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(xdg) = env_non_empty("XDG_CONFIG_HOME") {
            return PathBuf::from(xdg);
        }
        if let Some(home) = env_non_empty("HOME") {
            return PathBuf::from(home).join(".config");
        }
    }
    resolve_project_root()
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn tmp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}
