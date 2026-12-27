//! `sdrsc-web` — the classic-theme WebUI for stable-diffusion.rs.
//!
//! Usage: `sdrsc-web [--model <path|dir>] [--host 127.0.0.1 | --listen] [--port 7860]`
//! (also available as `sdrsc --webui`).

fn main() -> anyhow::Result<()> {
    #[cfg(feature = "webui")]
    {
        let args: Vec<String> = std::env::args().skip(1).collect();
        sdrsc_lib::webui::serve(&args)
    }
    #[cfg(not(feature = "webui"))]
    {
        eprintln!("sdrsc-web: built without the `webui` feature (cargo build --features webui)");
        std::process::exit(1);
    }
}