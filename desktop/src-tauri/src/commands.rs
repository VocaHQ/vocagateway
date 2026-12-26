//! What the pages may ask of the shell. build.rs lists the same names, which puts
//! them behind the permissions in capabilities/default.json and windows.rs.

use serde::Serialize;
use tauri::ipc::{Invoke, InvokeBody, Request};
use tauri::{AppHandle, Manager, Wry};
use tauri_plugin_autostart::ManagerExt;
use tauri_plugin_dialog::DialogExt;
use tauri_plugin_opener::OpenerExt;

use crate::server::{Status, Supervisor};
use crate::settings::{self, Settings};
use crate::transcribe::{self, Job};
use crate::updates::{self, Update};
use crate::{server, windows};

/// Ports below this need administrator rights.
const LOWEST_PORT: u16 = 1024;

pub fn handler() -> impl Fn(Invoke<Wry>) -> bool + Send + Sync + 'static {
    tauri::generate_handler![
        app_state,
        server_status,
        restart_server,
        use_free_port,
        set_network,
        set_port,
        set_keep_running,
        set_login,
        set_language,
        jobs,
        remove_job,
        choose_files,
        add_recording,
        save_transcript,
        save_speech,
        open_admin,
        open_logs,
        open_downloads,
        check_updates,
        quit
    ]
}

#[derive(Serialize)]
struct AppState {
    version: String,
    login: bool,
    #[serde(flatten)]
    settings: Settings,
}

#[tauri::command]
fn app_state(app: AppHandle) -> AppState {
    AppState {
        version: app.package_info().version.to_string(),
        login: app.autolaunch().is_enabled().unwrap_or(false),
        settings: settings::get(&app),
    }
}

#[tauri::command]
fn server_status(app: AppHandle) -> Status {
    app.state::<Supervisor>().status()
}

/// `view` is the screen it was asked for on, to come back to.
#[tauri::command]
fn restart_server(app: AppHandle, view: Option<String>) {
    windows::open_next_at(&view.unwrap_or_default());
    server::restart(&app);
}

#[tauri::command]
fn use_free_port(app: AppHandle) -> Result<(), String> {
    let port = settings::free_port().ok_or("No free port was found.")?;
    settings::update(&app, |settings| settings.port = port)?;
    server::restart(&app);
    Ok(())
}

#[tauri::command]
fn set_network(app: AppHandle, enabled: bool, view: String) -> Result<(), String> {
    settings::update(&app, |settings| settings.network = enabled)?;
    windows::open_next_at(&view);
    server::restart(&app);
    Ok(())
}

#[tauri::command]
fn set_port(app: AppHandle, port: u16) -> Result<(), String> {
    if port < LOWEST_PORT {
        return Err(format!("Choose a port from {LOWEST_PORT} to {}.", u16::MAX));
    }
    settings::update(&app, |settings| settings.port = port)?;
    windows::open_next_at("settings");
    server::restart(&app);
    Ok(())
}

#[tauri::command]
fn set_keep_running(app: AppHandle, enabled: bool) -> Result<(), String> {
    settings::update(&app, |settings| settings.keep_running = enabled)
}

#[tauri::command]
fn set_login(app: AppHandle, enabled: bool) -> Result<(), String> {
    crate::set_login_item(&app, enabled)
}

#[tauri::command]
fn set_language(app: AppHandle, language: String) -> Result<(), String> {
    settings::update(&app, |settings| settings.language = language)
}

#[tauri::command]
fn jobs(app: AppHandle) -> Vec<Job> {
    transcribe::jobs(&app)
}

#[tauri::command]
fn remove_job(app: AppHandle, id: u64) {
    transcribe::remove(&app, id);
}

#[tauri::command]
fn choose_files(app: AppHandle) {
    app.dialog().file().set_title("Choose audio or video").pick_files({
        let app = app.clone();
        move |files| {
            let files = files.unwrap_or_default();
            let paths = files.into_iter().filter_map(|file| file.into_path().ok()).collect();
            transcribe::add_files(&app, paths);
        }
    });
}

#[tauri::command(async)]
fn add_recording(app: AppHandle, request: Request<'_>) -> Result<(), String> {
    let InvokeBody::Raw(recording) = request.body() else {
        return Err("The recording did not arrive.".into());
    };
    let name = request.headers().get("name").and_then(|name| name.to_str().ok());
    transcribe::add_recording(&app, name.unwrap_or("Recording").into(), recording)
}

#[tauri::command]
fn save_transcript(app: AppHandle, id: u64) {
    let Some((name, text)) = transcribe::text(&app, id) else {
        return;
    };
    let name = transcribe::transcript_name(&name);
    save(&app, "Save transcript", &name, ("Text", "txt"), (text + "\n").into());
}

#[tauri::command(async)]
fn save_speech(app: AppHandle, request: Request<'_>) -> Result<(), String> {
    let InvokeBody::Raw(speech) = request.body() else {
        return Err("The speech did not arrive.".into());
    };
    save(&app, "Save speech", "Speech.mp3", ("MP3 audio", "mp3"), speech.clone());
    Ok(())
}

/// Asks where to put a file, and writes it there. `kind` is its name and extension.
fn save(app: &AppHandle, title: &str, name: &str, kind: (&str, &str), content: Vec<u8>) {
    let dialog = app.dialog().clone();
    app.dialog()
        .file()
        .set_title(title)
        .set_file_name(name)
        .add_filter(kind.0, &[kind.1])
        .save_file(move |chosen| {
            let Some(path) = chosen.and_then(|file| file.into_path().ok()) else {
                return;
            };
            if let Err(error) = std::fs::write(path, content) {
                dialog.message(error.to_string()).title("Not saved").show(|_| {});
            }
        });
}

#[tauri::command]
fn open_admin(app: AppHandle) {
    windows::show_admin(&app);
}

#[tauri::command]
pub fn open_logs(app: AppHandle) {
    let opened = server::log_path(&app).map(|path| app.opener().reveal_item_in_dir(path));
    if let Ok(Err(error)) = opened {
        eprintln!("could not show the log: {error}");
    }
}

#[tauri::command]
fn open_downloads(app: AppHandle) {
    if let Ok(url) = updates::DOWNLOADS.parse() {
        windows::open_in_browser(&app, &url);
    }
}

#[tauri::command(async)]
fn check_updates(app: AppHandle) -> Result<Update, String> {
    updates::check(&app.package_info().version.to_string())
}

#[tauri::command]
fn quit(app: AppHandle) {
    app.exit(0);
}
