//! The app's windows. "status" is a bundled page shown while the gateway starts or
//! after it fails. "main" is the app itself (desktop/ui), served by the gateway
//! once it answers. "admin" is the gateway's full web UI.
//!
//! Closing a window destroys it: the gateway runs for days, and a hidden web
//! view would hold on to its memory all that time.
//!
//! Windows are only ever created on a separate thread: on Windows, creating one
//! inside a menu or command handler deadlocks.

use std::sync::{mpsc, Mutex};
use std::time::Duration;

use tauri::ipc::CapabilityBuilder;
use tauri::webview::{
    DownloadEvent, NewWindowResponse, PageLoadEvent, PermissionKind, PermissionResponse,
};
use tauri::{AppHandle, Manager, Url, WebviewUrl, WebviewWindow, WebviewWindowBuilder};
use tauri_plugin_opener::OpenerExt;

use crate::server::{Session, Supervisor};

pub const MAIN: &str = "main";
const STATUS: &str = "status";
const ADMIN: &str = "admin";
/// Where the gateway serves the app's page (desktop/server/entry.py).
const APP_PATH: &str = "desktop/";
const SIZE: (f64, f64) = (1080.0, 760.0);
const SMALLEST: (f64, f64) = (640.0, 480.0);
/// A page that takes longer than this is shown anyway, half loaded.
const LOAD_TIMEOUT: Duration = Duration::from_secs(5);
/// The dialog plugin replaces `confirm()` in every window with a call to this, so
/// without it no page could ask before deleting something.
const ASK: &str = "dialog:allow-message";
/// All the admin window may ask of the shell.
const ADMIN_PERMISSIONS: [&str; 1] = [ASK];
/// What the main page may ask of the shell.
const MAIN_PERMISSIONS: [&str; 22] = [
    ASK,
    "allow-app-state",
    "allow-server-status",
    "allow-restart-server",
    "allow-set-network",
    "allow-set-port",
    "allow-set-keep-running",
    "allow-set-login",
    "allow-set-language",
    "allow-jobs",
    "allow-remove-job",
    "allow-choose-files",
    "allow-add-recording",
    "allow-save-transcript",
    "allow-save-speech",
    "allow-open-admin",
    "allow-open-logs",
    "allow-open-downloads",
    "allow-check-updates",
    "allow-quit",
    "core:event:allow-listen",
    "core:event:allow-unlisten",
];

/// Where the main page opens next time, so a restart asked for on one of its
/// screens comes back to that screen.
static NEXT_VIEW: Mutex<String> = Mutex::new(String::new());

/// One change at a time, so a gateway that becomes ready while the status
/// window is still opening finds that window and replaces it.
static CHANGING: Mutex<()> = Mutex::new(());

/// Brings up whichever window fits the gateway's state.
pub fn show(app: &AppHandle) {
    change(app, None);
}

/// Swaps the status window for the app. With no window open, the app was
/// started at login or closed meanwhile, and stays out of the way.
pub fn server_ready(app: &AppHandle) {
    change(app, Some(STATUS));
}

/// The app has nothing behind it any more, so explain why instead.
pub fn server_stopped(app: &AppHandle) {
    change(app, Some(MAIN));
}

fn change(app: &AppHandle, only_replacing: Option<&'static str>) {
    let app = app.clone();
    std::thread::spawn(move || {
        let _guard = CHANGING.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if only_replacing.is_some_and(|label| app.get_webview_window(label).is_none()) {
            return;
        }
        let result = match app.state::<Supervisor>().session() {
            Some(session) => open_main(&app, &session),
            None => open_status(&app),
        };
        if let Err(error) = result {
            eprintln!("could not open a window: {error}");
        }
    });
}

pub fn open_next_at(view: &str) {
    let view = view.chars().filter(char::is_ascii_alphabetic).collect();
    *NEXT_VIEW.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = view;
}

/// The gateway's own web UI, for everything the app has no screen for.
pub fn show_admin(app: &AppHandle) {
    let app = app.clone();
    std::thread::spawn(move || {
        let _guard = CHANGING.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(session) = app.state::<Supervisor>().session() else {
            return;
        };
        let result = match app.get_webview_window(ADMIN) {
            Some(window) => focus(&window),
            None => allow_page(&app, &session, ADMIN, &ADMIN_PERMISSIONS)
                .and_then(|()| open_page(&app, &session, ADMIN, "", None)),
        };
        if let Err(error) = result {
            eprintln!("could not open the admin window: {error}");
        }
    });
}

fn open_main(app: &AppHandle, session: &Session) -> tauri::Result<()> {
    if let Some(window) = app.get_webview_window(MAIN) {
        return focus(&window);
    }
    allow_page(app, session, MAIN, &MAIN_PERMISSIONS)?;
    let view =
        std::mem::take(&mut *NEXT_VIEW.lock().unwrap_or_else(|poisoned| poisoned.into_inner()));
    open_page(app, session, MAIN, &format!("{APP_PATH}#{view}"), app.get_webview_window(STATUS))?;
    close(app, STATUS)
}

/// Lets a window call the shell. Tauri tells pages apart by origin only, so what
/// keeps the gateway's other pages from the main window's permissions is that it
/// cannot open them: see `stays_inside`.
fn allow_page(
    app: &AppHandle,
    session: &Session,
    label: &str,
    permissions: &[&str],
) -> tauri::Result<()> {
    let capability = CapabilityBuilder::new(format!("{label}-{}", session.url))
        .local(false)
        .remote(session.url.clone())
        .window(label);
    app.add_capability(
        permissions.iter().fold(capability, |all, permission| all.permission(*permission)),
    )
}

/// Opens a page of the gateway, signed in, once it has something to show.
fn open_page(
    app: &AppHandle,
    session: &Session,
    label: &str,
    path: &str,
    replaces: Option<WebviewWindow>,
) -> tauri::Result<()> {
    let base: Url = session.url.parse().map_err(tauri::Error::InvalidUrl)?;
    let url = base.join(path).map_err(tauri::Error::InvalidUrl)?;
    let home = url.clone();
    let navigation_app = app.clone();
    let new_window_app = app.clone();
    let (loaded, wait) = mpsc::channel();
    let window = WebviewWindowBuilder::new(app, label, WebviewUrl::External(url.clone()))
        .title("VocaGateway")
        .inner_size(SIZE.0, SIZE.1)
        .min_inner_size(SMALLEST.0, SMALLEST.1)
        .center()
        .visible(false)
        .initialization_script(sign_in_script(&url, &session.token))
        .on_page_load(move |_window, load| {
            if load.event() == PageLoadEvent::Finished {
                let _ = loaded.send(());
            }
        })
        .on_navigation(move |target| {
            let inside = stays_inside(&home, target);
            if !inside {
                open_in_browser(&navigation_app, target);
            }
            inside
        })
        .on_new_window(move |target, _features| {
            open_in_browser(&new_window_app, &target);
            NewWindowResponse::Deny
        })
        // For recording. macOS and Windows still ask the user themselves.
        .on_permission_request(|_webview, kind| match kind {
            PermissionKind::Microphone => PermissionResponse::Allow,
            _ => PermissionResponse::Deny,
        })
        .on_download(|webview, event| {
            if let DownloadEvent::Requested { destination, .. } = event {
                if let (Ok(directory), Some(name)) =
                    (webview.path().download_dir(), destination.file_name())
                {
                    *destination = directory.join(name);
                }
            }
            true
        })
        .build()?;
    if let Some(replaced) = replaces {
        take_place_of(&window, &replaced)?;
    }
    let _ = wait.recv_timeout(LOAD_TIMEOUT);
    focus(&window)
}

/// Whether a window opened on `home` may go to `target`. The rest goes to the
/// browser.
fn stays_inside(home: &Url, target: &Url) -> bool {
    target.scheme() == "blob"
        || (target.origin() == home.origin() && target.path().starts_with(home.path()))
}

fn open_status(app: &AppHandle) -> tauri::Result<()> {
    if let Some(window) = app.get_webview_window(STATUS) {
        return focus(&window);
    }
    let window = WebviewWindowBuilder::new(app, STATUS, WebviewUrl::App("index.html".into()))
        .title("VocaGateway")
        .inner_size(SIZE.0, SIZE.1)
        .min_inner_size(SMALLEST.0, SMALLEST.1)
        .center()
        .visible(false)
        .build()?;
    if let Some(main) = app.get_webview_window(MAIN) {
        take_place_of(&window, &main)?;
    }
    focus(&window)?;
    close(app, ADMIN)?;
    close(app, MAIN)
}

/// Makes swapping one window for another look like one window changing.
fn take_place_of(window: &WebviewWindow, other: &WebviewWindow) -> tauri::Result<()> {
    if other.is_maximized()? {
        return window.maximize();
    }
    window.set_size(other.inner_size()?)?;
    window.set_position(other.outer_position()?)
}

fn focus(window: &WebviewWindow) -> tauri::Result<()> {
    window.unminimize()?;
    window.show()?;
    window.set_focus()
}

fn close(app: &AppHandle, label: &str) -> tauri::Result<()> {
    app.get_webview_window(label).map_or(Ok(()), |window| window.destroy())
}

pub fn open_in_browser(app: &AppHandle, url: &Url) {
    if !opens_outside(url) {
        return;
    }
    if let Err(error) = app.opener().open_url(url.as_str(), None::<&str>) {
        eprintln!("could not open the browser: {error}");
    }
}

/// Whether a link may be handed to the system. Any other scheme could start a
/// program or open a local file.
fn opens_outside(url: &Url) -> bool {
    matches!(url.scheme(), "http" | "https" | "mailto")
}

/// Puts the token where the web UI (ui/lib/api.ts) and the app's
/// page (desktop/ui/api.js) look for it, before their own scripts run. The origin
/// check keeps it from any other page.
fn sign_in_script(url: &Url, token: &str) -> String {
    let origin = serde_json::Value::from(url.origin().ascii_serialization());
    let token = serde_json::Value::from(token);
    format!("if (location.origin === {origin}) localStorage.setItem('vocagateway.token', {token});")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_that_may_call_the_shell_stays_on_the_apps_page() {
        let url = |text: &str| text.parse::<Url>().expect("url");
        let main = url("http://127.0.0.1:8765/desktop/#models");
        assert!(stays_inside(&main, &url("http://127.0.0.1:8765/desktop/#phones")));
        assert!(!stays_inside(&main, &url("http://127.0.0.1:8765/")));
        assert!(!stays_inside(&main, &url("http://127.0.0.1:8765/desktop/../docs")));
        assert!(!stays_inside(&main, &url("http://127.0.0.1:9000/desktop/")));
        assert!(!stays_inside(&main, &url("https://example.com/desktop/")));
    }

    #[test]
    fn only_web_and_mail_links_leave_the_app() {
        let opens = |text: &str| opens_outside(&text.parse().expect("url"));
        assert!(opens("https://example.com/"));
        assert!(opens("mailto:someone@example.com"));
        assert!(!opens("file:///etc/passwd"));
        assert!(!opens("javascript:alert(1)"));
    }

    #[test]
    fn the_token_is_only_set_on_the_gateways_own_origin() {
        let url = "http://127.0.0.1:8765/".parse().expect("url");
        assert_eq!(
            sign_in_script(&url, r#"a"b"#),
            r#"if (location.origin === "http://127.0.0.1:8765") localStorage.setItem('vocagateway.token', "a\"b");"#
        );
    }
}
