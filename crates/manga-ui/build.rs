//! Embeds Windows application icon and product metadata into `Ranga.exe`.

fn main() {
    #[cfg(windows)]
    if std::env::var_os("CARGO_CFG_WINDOWS").is_some() {
        embed_windows_resources();
    }
}

#[cfg(windows)]
fn embed_windows_resources() {
    println!("cargo:rerun-if-changed=assets/logo.ico");
    let mut res = winresource::WindowsResource::new();
    res.set_icon("assets/logo.ico")
        .set("ProductName", "Ranga")
        .set("FileDescription", "Ranga")
        .set("OriginalFilename", "Ranga.exe")
        .set("InternalName", "Ranga");
    if let Err(err) = res.compile() {
        panic!("failed to embed Windows resources for Ranga.exe: {err}");
    }
}
