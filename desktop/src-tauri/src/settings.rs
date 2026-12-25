use std::path::PathBuf;
use std::sync::Mutex;
use std::{fs, io, net::TcpListener};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager};

pub const DEFAULT_PORT: u16 = 8765;

/// What the shell itself remembers. Everything about the gateway stays in the
/// gateway's own configuration.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(default)]
pub struct Settings {
    /// Paired phones hold the port, so it never changes on its own.
    pub port: u16,
    /// Whether other devices may connect. Off until the user asks for it: phones
    /// are optional, and turning it on is what brings up the firewall question.
    pub network: bool,
    /// Whether the gateway outlives the window.
    pub keep_running: bool,
    /// Whether the user has been told about `keep_running`.
    pub told_about_keep_running: bool,
    /// The spoken language for transcriptions made in the app.
    pub language: String,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            port: DEFAULT_PORT,
            network: false,
            keep_running: true,
            told_about_keep_running: false,
            language: "auto".into(),
        }
    }
}

#[derive(Default)]
pub struct Store(Mutex<Settings>);

/// Reads the saved settings. Missing or damaged ones fall back to the defaults.
pub fn load(app: &AppHandle) {
    let settings = path(app)
        .ok()
        .and_then(|path| fs::read_to_string(path).ok())
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default();
    *app.state::<Store>().0.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = settings;
}

pub fn get(app: &AppHandle) -> Settings {
    app.state::<Store>().0.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).clone()
}

/// Applies a change once it is safely on disk.
pub fn update(app: &AppHandle, change: impl FnOnce(&mut Settings)) -> Result<(), String> {
    let store = app.state::<Store>();
    let mut current = store.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut next = current.clone();
    change(&mut next);
    save(app, &next).map_err(|error| format!("The setting could not be saved: {error}"))?;
    *current = next;
    Ok(())
}

fn save(app: &AppHandle, settings: &Settings) -> io::Result<()> {
    let path = path(app).map_err(io::Error::other)?;
    if let Some(directory) = path.parent() {
        fs::create_dir_all(directory)?;
    }
    // Renaming is atomic, so a crash cannot leave half a file.
    let temporary = path.with_extension("json.new");
    fs::write(&temporary, serde_json::to_string_pretty(settings)?)?;
    fs::rename(temporary, path)
}

fn path(app: &AppHandle) -> tauri::Result<PathBuf> {
    Ok(app.path().app_config_dir()?.join("settings.json"))
}

/// The first port after the default that nothing holds, on any interface.
pub fn free_port() -> Option<u16> {
    (DEFAULT_PORT + 1..DEFAULT_PORT + 100).find(|port| {
        TcpListener::bind(("127.0.0.1", *port)).is_ok()
            && TcpListener::bind(("0.0.0.0", *port)).is_ok()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_free_port_skips_one_in_use() {
        let first = free_port().expect("a free port");
        let _held = TcpListener::bind(("127.0.0.1", first)).expect("bind");
        assert_ne!(free_port(), Some(first));
    }

    #[test]
    fn settings_from_an_older_version_keep_what_they_have() {
        let settings: Settings = serde_json::from_str(r#"{"port": 8770}"#).expect("json");
        assert_eq!(settings, Settings { port: 8770, ..Settings::default() });
    }
}
