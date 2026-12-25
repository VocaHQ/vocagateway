// Without this a release build on Windows opens a console next to the app.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio;
mod commands;
mod server;
mod settings;
mod transcribe;
mod updates;
mod windows;

use tauri::menu::{CheckMenuItem, Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tauri::tray::TrayIconBuilder;
use tauri::{AppHandle, DragDropEvent, Emitter, Manager, RunEvent, Window, WindowEvent, Wry};
use tauri_plugin_autostart::ManagerExt;
use tauri_plugin_dialog::DialogExt;

use server::{Status, Supervisor};

/// Passed by the login item, so signing in does not pop up a window.
const HIDDEN_FLAG: &str = "--hidden";

/// The tray entries that change.
struct Tray {
    status: MenuItem<Wry>,
    login: CheckMenuItem<Wry>,
}

fn main() {
    let app = tauri::Builder::default()
        // First, so a second launch hands over before it does anything else.
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| windows::show(app)))
        .plugin(tauri_plugin_autostart::Builder::new().args([HIDDEN_FLAG]).build())
        .plugin(tauri_plugin_dialog::init())
        // Its own click handler would call the shell from the page, which the admin
        // window may not. `on_new_window` opens links for every window instead.
        .plugin(tauri_plugin_opener::Builder::new().open_js_links_on_click(false).build())
        .manage(Supervisor::default())
        .manage(settings::Store::default())
        .manage(transcribe::Transcriber::default())
        .invoke_handler(commands::handler())
        .on_menu_event(on_menu_event)
        .on_window_event(on_window_event)
        .setup(|app| {
            let handle = app.handle();
            settings::load(handle);
            build_tray(handle)?;
            server::start(handle);
            if !std::env::args().any(|arg| arg == HIDDEN_FLAG) {
                windows::show(handle);
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("failed to build the app");

    app.run(|app, event| match event {
        // Closing the last window leaves the gateway serving. Only Quit, which
        // carries an exit code, ends the app.
        RunEvent::ExitRequested { code: None, api, .. } => api.prevent_exit(),
        RunEvent::Exit => server::stop(app),
        #[cfg(target_os = "macos")]
        RunEvent::Reopen { .. } => windows::show(app),
        _ => {}
    });
}

/// macOS also keeps Tauri's default menu bar, which is what makes the copy and
/// paste shortcuts work there. Other systems have no menu bar, and the same
/// entries are on the Settings screen for desktops that show no tray icons.
fn build_tray(app: &AppHandle) -> tauri::Result<()> {
    let item = |id: &str, text: &str| MenuItem::with_id(app, id, text, true, None::<&str>);
    let status = MenuItem::with_id(app, "status", "Starting", false, None::<&str>)?;
    let login_enabled = app.autolaunch().is_enabled().unwrap_or(false);
    let login =
        CheckMenuItem::with_id(app, "login", "Start at Login", true, login_enabled, None::<&str>)?;
    let menu = Menu::with_items(
        app,
        &[
            &status,
            &item("open", "Open VocaGateway")?,
            &PredefinedMenuItem::separator(app)?,
            &item("restart", "Restart Gateway")?,
            &item("logs", "Show Log")?,
            &login,
            &PredefinedMenuItem::separator(app)?,
            &item("quit", "Quit VocaGateway")?,
        ],
    )?;
    TrayIconBuilder::with_id("tray")
        .icon(app.default_window_icon().expect("the app has an icon").clone())
        .tooltip("VocaGateway")
        .menu(&menu)
        .build(app)?;
    app.manage(Tray { status, login });
    Ok(())
}

/// Shows the gateway's state in the tray menu.
pub fn refresh_tray(app: &AppHandle) {
    let port = settings::get(app).port;
    let text = match app.state::<Supervisor>().status() {
        Status::Starting => "Starting".into(),
        Status::Running => format!("Running on port {port}"),
        Status::Stopping => "Stopping".into(),
        Status::Failed { .. } => "Not running".into(),
    };
    let _ = app.state::<Tray>().status.set_text(text);
}

fn on_menu_event(app: &AppHandle, event: MenuEvent) {
    match event.id().as_ref() {
        "open" => windows::show(app),
        "restart" => server::restart(app),
        "logs" => commands::open_logs(app.clone()),
        "login" => {
            let wanted = !app.autolaunch().is_enabled().unwrap_or(false);
            if let Err(error) = set_login_item(app, wanted) {
                eprintln!("{error}");
            }
        }
        "quit" => app.exit(0),
        _ => {}
    }
}

pub fn set_login_item(app: &AppHandle, enabled: bool) -> Result<(), String> {
    let autolaunch = app.autolaunch();
    let result = if enabled { autolaunch.enable() } else { autolaunch.disable() };
    // A click has already flipped the tick. Show what is really in force.
    let in_force = autolaunch.is_enabled().unwrap_or(false);
    let _ = app.state::<Tray>().login.set_checked(in_force);
    match result {
        Err(error) if in_force != enabled => {
            Err(format!("The login item could not be changed: {error}"))
        }
        _ => Ok(()),
    }
}

fn on_window_event(window: &Window, event: &WindowEvent) {
    if window.label() != windows::MAIN {
        return;
    }
    let app = window.app_handle();
    match event {
        WindowEvent::CloseRequested { .. } => main_window_closed(app),
        // The shell receives dropped files, not the page, because only it learns
        // their paths. The page is told so that it can light up.
        WindowEvent::DragDrop(drag) => {
            let over = matches!(drag, DragDropEvent::Enter { .. } | DragDropEvent::Over { .. });
            let _ = app.emit("files-over", over);
            if let DragDropEvent::Drop { paths, .. } = drag {
                transcribe::add_files(app, paths.clone());
            }
        }
        _ => {}
    }
}

fn main_window_closed(app: &AppHandle) {
    let current = settings::get(app);
    if !current.keep_running {
        app.exit(0);
    } else if !current.told_about_keep_running {
        let _ = settings::update(app, |settings| settings.told_about_keep_running = true);
        app.dialog()
            .message(
                "It keeps running in the background so your phone and other apps can use it. \
                 To stop it, choose Quit in the tray menu or in Settings.",
            )
            .title("VocaGateway is still running")
            .show(|_| {});
    }
}
