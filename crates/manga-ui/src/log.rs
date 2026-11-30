//! File logging and workspace intermediate artifact cleanup helpers for the desktop UI.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

/// Summary of removed intermediate files and directories.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CleanupReport {
    pub removed_dirs: usize,
    pub removed_files: usize,
    pub freed_bytes: u64,
}

impl CleanupReport {
    /// Formats a human-readable summary of freed space and item counts.
    #[must_use]
    pub fn summary(&self) -> String {
        let mb = self.freed_bytes as f64 / (1024.0 * 1024.0);
        format!(
            "dirs={}, files={}, freed={mb:.2} MiB",
            self.removed_dirs, self.removed_files
        )
    }

    fn merge(&mut self, other: Self) {
        self.removed_dirs += other.removed_dirs;
        self.removed_files += other.removed_files;
        self.freed_bytes += other.freed_bytes;
    }
}

/// Appends a timestamped event line to `<work_dir>/logs/ranga.log`.
pub fn append_log(work_dir: &Path, level: &str, event: &str, detail: &str) {
    let logs_dir = work_dir.join("logs");
    if std::fs::create_dir_all(&logs_dir).is_err() {
        return;
    }
    let log_path = logs_dir.join("ranga.log");
    let Ok(mut file) = OpenOptions::new().create(true).append(true).open(log_path) else {
        return;
    };
    let ts = format_utc_timestamp(SystemTime::now());
    let sanitized = detail.replace(['\r', '\n'], " ");
    writeln!(file, "[{ts}] [{level}] [{event}] {sanitized}").ok();
}

/// Removes selected workspace directories/files (`source/`, `stages/`, `project.json`) while keeping `logs/`.
pub fn clean_work_intermediates(
    work_dir: &Path,
    clean_source: bool,
    clean_stages: bool,
    clean_project_json: bool,
) -> CleanupReport {
    let mut report = CleanupReport::default();
    if clean_source {
        report.merge(remove_dir_counted(&work_dir.join("source")));
    }
    if clean_stages {
        report.merge(remove_dir_counted(&work_dir.join("stages")));
    }
    if clean_project_json {
        report.merge(remove_file_counted(&work_dir.join("project.json")));
        report.merge(remove_file_counted(&work_dir.join("project.json.tmp")));
    }
    report
}

/// Removes pure intermediate pipeline artifacts (`masks_page_*`, `*_overlay.png`, and `project.json`),
/// preserving `source/`, `*_inpainted.png`, `*_final.png`, and `logs/` for proofing and CBZ export.
pub fn clean_pipeline_intermediates(work_dir: &Path) -> CleanupReport {
    let mut report = CleanupReport::default();
    let stages_dir = work_dir.join("stages");
    if let Ok(entries) = std::fs::read_dir(&stages_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if path.is_dir() && name.starts_with("masks_page_") {
                report.merge(remove_dir_counted(&path));
            } else if path.is_file() && name.ends_with("_overlay.png") {
                report.merge(remove_file_counted(&path));
            }
        }
    }
    report.merge(remove_file_counted(&work_dir.join("project.json")));
    report.merge(remove_file_counted(&work_dir.join("project.json.tmp")));
    report
}

fn remove_file_counted(path: &Path) -> CleanupReport {
    if !path.is_file() {
        return CleanupReport::default();
    }
    let size = std::fs::metadata(path).map_or(0, |m| m.len());
    if std::fs::remove_file(path).is_ok() {
        CleanupReport {
            removed_dirs: 0,
            removed_files: 1,
            freed_bytes: size,
        }
    } else {
        CleanupReport::default()
    }
}

fn remove_dir_counted(dir: &Path) -> CleanupReport {
    if !dir.is_dir() {
        return CleanupReport::default();
    }
    let (files, bytes) = measure_dir(dir);
    if std::fs::remove_dir_all(dir).is_ok() {
        CleanupReport {
            removed_dirs: 1,
            removed_files: files,
            freed_bytes: bytes,
        }
    } else {
        CleanupReport::default()
    }
}

fn measure_dir(dir: &Path) -> (usize, u64) {
    let mut files = 0usize;
    let mut bytes = 0u64;
    let Ok(entries) = std::fs::read_dir(dir) else {
        return (0, 0);
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let (sub_files, sub_bytes) = measure_dir(&path);
            files += sub_files;
            bytes += sub_bytes;
        } else if let Ok(meta) = entry.metadata() {
            files += 1;
            bytes += meta.len();
        }
    }
    (files, bytes)
}

fn format_utc_timestamp(now: SystemTime) -> String {
    let secs = now
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let days = secs.div_euclid(86_400);
    let sec_of_day = secs.rem_euclid(86_400);
    let hour = sec_of_day / 3_600;
    let minute = (sec_of_day % 3_600) / 60;
    let second = sec_of_day % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn civil_from_days(days_since_unix_epoch: i64) -> (i64, i64, i64) {
    // Howard Hinnant's civil-from-days algorithm.
    let z = days_since_unix_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let year = y + i64::from(m <= 2);
    (year, m, d)
}
