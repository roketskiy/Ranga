//! Tracks compile-time update repository environment variables for `manga-install`.

fn main() {
    println!("cargo:rerun-if-env-changed=RANGA_UPDATE_REPO");
    println!("cargo:rerun-if-env-changed=RANGA_UPDATE_FEED");
}
