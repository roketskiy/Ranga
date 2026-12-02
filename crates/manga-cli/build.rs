//! Embeds Windows application icon and metadata into `manga-cli.exe`.

fn main() {
    #[cfg(windows)]
    if std::env::var_os("CARGO_CFG_WINDOWS").is_some() {
        embed_windows_resources();
    }
}

#[cfg(windows)]
fn embed_windows_resources() {
    println!("cargo:rerun-if-changed=../manga-ui/assets/logo.ico");
    let mut res = winresource::WindowsResource::new();
    res.set_icon("../manga-ui/assets/logo.ico")
        .set("ProductName", "Ranga")
        .set("FileDescription", "Ranga CLI")
        .set("OriginalFilename", "manga-cli.exe")
        .set("InternalName", "manga-cli");
    if let Err(err) = res.compile() {
        panic!("failed to embed Windows resources for manga-cli.exe: {err}");
    }
}
