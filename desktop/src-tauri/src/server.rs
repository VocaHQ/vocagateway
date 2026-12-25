//! Starts, watches and stops the bundled gateway process.
//!
//! The protocol is described in desktop/server/entry.py: JSON events on the
//! child's stdout, its log on stderr, and an open stdin that means "keep going".

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager};

use crate::{settings, windows};

/// Longer than FORCED_EXIT_SECONDS in entry.py, so a kill is the last resort.
const STOP_TIMEOUT: Duration = Duration::from_secs(10);
const POLL_INTERVAL: Duration = Duration::from_millis(50);
/// A gateway that ran this long before crashing is started again by itself. One
/// that fails sooner would most likely only fail again.
const WORTH_RESTARTING: Duration = Duration::from_secs(60);

/// What the status page shows. The token is deliberately not part of it.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum Status {
    Starting,
    Running,
    Stopping,
    Failed { code: String, message: String },
}

/// Where the running gateway is, and the token its web UI signs in with.
#[derive(Clone)]
pub struct Session {
    pub url: String,
    pub token: String,
}

#[derive(Debug, Deserialize, PartialEq)]
#[serde(tag = "event", rename_all = "snake_case")]
enum Event {
    Ready { url: String, token: String },
    Failed { code: String, message: String },
}

struct Running {
    child: Arc<Mutex<Child>>,
    stdin: ChildStdin,
}

struct State {
    status: Status,
    session: Option<Session>,
    running: Option<Running>,
    ready_since: Option<Instant>,
    /// Counts starts, so a watcher of an earlier process cannot report on this one.
    generation: u64,
}

pub struct Supervisor {
    state: Mutex<State>,
    /// Held for a whole restart, so two in a row cannot fight over the port.
    restarting: Mutex<()>,
}

impl Default for Supervisor {
    fn default() -> Self {
        Self {
            state: Mutex::new(State {
                status: Status::Starting,
                session: None,
                running: None,
                ready_since: None,
                generation: 0,
            }),
            restarting: Mutex::new(()),
        }
    }
}

impl Supervisor {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn status(&self) -> Status {
        self.lock().status.clone()
    }

    pub fn session(&self) -> Option<Session> {
        self.lock().session.clone()
    }
}

pub fn start(app: &AppHandle) {
    let supervisor = app.state::<Supervisor>();
    let mut state = supervisor.lock();
    if state.running.is_some() {
        return;
    }
    state.generation += 1;
    state.session = None;
    state.ready_since = None;
    match spawn(app) {
        Ok((running, stdout)) => {
            let child = Arc::clone(&running.child);
            let generation = state.generation;
            state.status = Status::Starting;
            state.running = Some(running);
            let app = app.clone();
            std::thread::spawn(move || watch(&app, generation, stdout, &child));
        }
        Err(error) => {
            state.status = Status::Failed {
                code: "not_started".into(),
                message: format!("The gateway could not be started: {error}"),
            };
        }
    }
    drop(state);
    crate::refresh_tray(app);
}

/// Blocks until the gateway has gone, for use when the app itself is leaving.
pub fn stop(app: &AppHandle) {
    if let Some(running) = release(app) {
        finish(running);
    }
}

/// Returns at once: a transcription in progress may take seconds to finish.
pub fn restart(app: &AppHandle) {
    let running = release(app);
    windows::server_stopped(app);
    let app = app.clone();
    std::thread::spawn(move || {
        let supervisor = app.state::<Supervisor>();
        let _guard = supervisor.restarting.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(running) = running {
            finish(running);
        }
        start(&app);
    });
}

/// Marks the gateway as stopping and hands over its process.
fn release(app: &AppHandle) -> Option<Running> {
    let supervisor = app.state::<Supervisor>();
    let mut state = supervisor.lock();
    state.generation += 1;
    state.session = None;
    state.status = Status::Stopping;
    state.running.take()
}

/// Asks the process to finish, and kills it if it does not.
fn finish(Running { child, stdin }: Running) {
    drop(stdin);
    let deadline = Instant::now() + STOP_TIMEOUT;
    while Instant::now() < deadline {
        if !matches!(lock_child(&child).try_wait(), Ok(None)) {
            return;
        }
        std::thread::sleep(POLL_INTERVAL);
    }
    let mut child = lock_child(&child);
    let _ = child.kill();
    let _ = child.wait();
}

pub fn log_path(app: &AppHandle) -> tauri::Result<PathBuf> {
    Ok(app.path().app_log_dir()?.join("server.log"))
}

fn lock_child(child: &Mutex<Child>) -> MutexGuard<'_, Child> {
    child.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn spawn(app: &AppHandle) -> io::Result<(Running, ChildStdout)> {
    let mut command = Command::new(executable(app)?);
    command.arg("--supervised").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(open_log(app)?);
    let settings = settings::get(app);
    command.env("VOCAGATEWAY_PORT", settings.port.to_string());
    command.env("VOCAGATEWAY_BIND_HOST", if settings.network { "0.0.0.0" } else { "127.0.0.1" });
    without_console(&mut command);
    let mut child = command.spawn()?;
    let stdin = child.stdin.take().expect("stdin is piped");
    let stdout = child.stdout.take().expect("stdout is piped");
    let child = Arc::new(Mutex::new(child));
    Ok((Running { child, stdin }, stdout))
}

/// Windows opens a console for a child that wants one, unless told not to.
pub fn without_console(command: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = command;
}

fn executable(app: &AppHandle) -> io::Result<PathBuf> {
    bundled(app, "vocagateway-server")
}

/// The FFmpeg packed with the gateway.
pub fn ffmpeg(app: &AppHandle) -> io::Result<PathBuf> {
    bundled(app, "_internal/bin/ffmpeg")
}

fn bundled(app: &AppHandle, program: &str) -> io::Result<PathBuf> {
    let name = format!("{program}{}", std::env::consts::EXE_SUFFIX);
    // `tauri dev` does not copy the server, which is hundreds of megabytes.
    let path = if cfg!(debug_assertions) {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../server/dist/vocagateway-server")
            .join(name)
    } else {
        let resources = app.path().resource_dir().map_err(io::Error::other)?;
        resources.join("server").join(name)
    };
    if path.is_file() {
        return Ok(path);
    }
    let message = format!("{} is missing", path.display());
    Err(io::Error::new(io::ErrorKind::NotFound, message))
}

/// A fresh log per start. The one before is kept, since a restart is what
/// people try first after a crash.
fn open_log(app: &AppHandle) -> io::Result<File> {
    let path = log_path(app).map_err(io::Error::other)?;
    if let Some(directory) = path.parent() {
        fs::create_dir_all(directory)?;
    }
    if path.exists() {
        let _ = fs::rename(&path, path.with_extension("previous.log"));
    }
    File::create(path)
}

/// Follows one gateway process from its first event to its exit.
fn watch(app: &AppHandle, generation: u64, stdout: ChildStdout, child: &Mutex<Child>) {
    let mut failure = None;
    for line in BufReader::new(stdout).lines().map_while(Result::ok) {
        // Anything else is an engine library printing to stdout.
        match serde_json::from_str(&line) {
            Ok(Event::Ready { url, token }) => ready(app, generation, Session { url, token }),
            Ok(Event::Failed { code, message }) => failure = Some(Status::Failed { code, message }),
            Err(_) => {}
        }
    }
    // stdout has closed, so the process has exited or is about to.
    let exit = loop {
        match lock_child(child).try_wait() {
            Ok(None) => {}
            Ok(Some(status)) => break status.to_string(),
            Err(error) => break error.to_string(),
        }
        std::thread::sleep(POLL_INTERVAL);
    };
    let supervisor = app.state::<Supervisor>();
    let mut state = supervisor.lock();
    if state.generation != generation {
        return; // Stopped on purpose.
    }
    state.running = None;
    state.session = None;
    let crashed_later = failure.is_none()
        && state.ready_since.take().is_some_and(|since| since.elapsed() > WORTH_RESTARTING);
    state.status = failure.unwrap_or_else(|| Status::Failed {
        code: "stopped".into(),
        message: format!("The gateway stopped unexpectedly ({exit})."),
    });
    drop(state);
    if crashed_later {
        start(app);
    }
    crate::refresh_tray(app);
    windows::server_stopped(app);
}

fn ready(app: &AppHandle, generation: u64, session: Session) {
    let supervisor = app.state::<Supervisor>();
    let mut state = supervisor.lock();
    if state.generation != generation {
        return;
    }
    state.status = Status::Running;
    state.session = Some(session);
    state.ready_since = Some(Instant::now());
    drop(state);
    crate::refresh_tray(app);
    windows::server_ready(app);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_from_the_gateway_are_understood() {
        let ready = r#"{"event": "ready", "url": "http://127.0.0.1:8765/", "token": "t"}"#;
        assert_eq!(
            serde_json::from_str::<Event>(ready).expect("ready"),
            Event::Ready { url: "http://127.0.0.1:8765/".into(), token: "t".into() }
        );
        let failed = r#"{"event": "failed", "code": "port_in_use", "message": "m"}"#;
        assert_eq!(
            serde_json::from_str::<Event>(failed).expect("failed"),
            Event::Failed { code: "port_in_use".into(), message: "m".into() }
        );
    }

    #[test]
    fn the_status_page_gets_a_flat_object() {
        let status = Status::Failed { code: "c".into(), message: "m".into() };
        assert_eq!(
            serde_json::to_string(&status).expect("json"),
            r#"{"state":"failed","code":"c","message":"m"}"#
        );
    }
}
