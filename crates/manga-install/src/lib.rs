//! Shared installation, VC++ provisioning, uninstall, and atomic self-update support for Ranga.

#![forbid(unsafe_code)]

pub mod archive;
pub mod error;
pub mod installer;
pub mod receipt;
pub mod sha256;
pub mod swap;
pub mod updater;
pub mod win;

pub use error::InstallError;
pub use installer::InstallOptions;
pub use installer::InstallPhase;
pub use installer::InstallProgress;
pub use installer::UninstallOptions;
pub use installer::has_existing_models;
pub use installer::install_from_payload;
pub use installer::launch_installed_app;
pub use installer::relocate_uninstaller_if_needed;
pub use installer::uninstall_from_dir;
pub use receipt::CLI_EXE_NAME;
pub use receipt::INSTALL_RECEIPT_FILE;
pub use receipt::InstallReceipt;
pub use receipt::PRODUCT_NAME;
pub use receipt::UI_EXE_NAME;
pub use receipt::UNINSTALL_EXE_NAME;
pub use receipt::current_exe_dir;
pub use receipt::default_install_dir;
pub use receipt::is_installed_copy;
pub use receipt::read_receipt;
pub use receipt::updates_cache_dir;
pub use receipt::write_receipt;
pub use sha256::sha256_bytes;
pub use sha256::sha256_file;
pub use swap::swap_staged_into_root;
pub use updater::StagedUpdate;
pub use updater::UpdateRelease;
pub use updater::apply_update_from_cli;
pub use updater::check_feed_url;
pub use updater::check_once_for_update;
pub use updater::configured_update_feed;
pub use updater::download_and_stage_update;
pub use updater::is_newer_version;
pub use updater::launch_apply_update;
pub use win::is_vc_redist_x64_installed;
