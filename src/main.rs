//! sdrsc CLI — text-to-image from parsed command-line flags.
//!
//! With the `webui` feature (default), `sdrsc --webui [args]` serves the classic WebUI
//! (same as the `sdrsc-web` binary).

fn main() -> anyhow::Result<()> {
    #[cfg(feature = "webui")]
    if std::env::args().any(|a| a == "--webui") {
        let args: Vec<String> = std::env::args().skip(1).filter(|a| a != "--webui").collect();
        return sdrsc_lib::webui::serve(&args);
    }
    sdrsc_lib::run()
}