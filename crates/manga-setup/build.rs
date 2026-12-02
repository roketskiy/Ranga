//! Embeds `RANGA_SETUP_PAYLOAD` (zip of Ranga binaries) into `OUT_DIR/payload.zip`.

use std::env;
use std::fs;
use std::path::PathBuf;

const EMPTY_ZIP: [u8; 22] = [
    0x50, 0x4b, 0x05, 0x06, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

fn main() {
    println!("cargo:rerun-if-env-changed=RANGA_SETUP_PAYLOAD");
    let Some(out_dir_os) = env::var_os("OUT_DIR") else {
        panic!("OUT_DIR must be set by Cargo");
    };
    let out_dir = PathBuf::from(out_dir_os);
    let dst = out_dir.join("payload.zip");

    if let Ok(payload_path) = env::var("RANGA_SETUP_PAYLOAD") {
        let trimmed = payload_path.trim();
        if !trimmed.is_empty() {
            println!("cargo:rerun-if-changed={trimmed}");
            fs::copy(trimmed, &dst).unwrap_or_else(|err| {
                panic!(
                    "failed to copy RANGA_SETUP_PAYLOAD ({trimmed}) to {}: {err}",
                    dst.display()
                )
            });
            return;
        }
    }

    fs::write(&dst, EMPTY_ZIP).unwrap_or_else(|err| {
        panic!(
            "failed to write empty placeholder zip to {}: {err}",
            dst.display()
        )
    });
}
