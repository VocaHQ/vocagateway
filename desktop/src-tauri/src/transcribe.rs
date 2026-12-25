//! Transcriptions made in the app: a queue of files and recordings, worked
//! through one at a time by sending pieces to the gateway.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager};
use ureq::Agent;

use crate::audio::{self, Decoder};
use crate::server::{self, Session, Supervisor};
use crate::settings;

/// Tells the page that `jobs` has something new.
const CHANGED: &str = "jobs-changed";
/// The gateway answers within its own queue and decode limits. This is only for
/// one that has stopped answering.
const REPLY_TIMEOUT: Duration = Duration::from_secs(15 * 60);
const BOUNDARY: &str = "vocagateway-desktop-3f1c9a7e52";

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Waiting,
    Working,
    Done,
    Failed,
}

/// Transcripts are kept only while the app runs. They are the user's words, so
/// nothing is written to disk unless they save it.
#[derive(Clone, Debug, Serialize)]
pub struct Job {
    id: u64,
    name: String,
    state: State,
    /// From 0 to 1, or nothing when the length is not known.
    progress: Option<f32>,
    seconds: f32,
    text: String,
    error: Option<String>,
}

struct Task {
    id: u64,
    source: PathBuf,
    /// Recordings are temporary files of our own.
    delete_after: bool,
}

#[derive(Default)]
struct Queue {
    jobs: Vec<Job>,
    next_id: u64,
    worker: Option<Sender<Task>>,
}

#[derive(Default)]
pub struct Transcriber(Mutex<Queue>);

impl Transcriber {
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

pub fn jobs(app: &AppHandle) -> Vec<Job> {
    app.state::<Transcriber>().lock().jobs.clone()
}

pub fn text(app: &AppHandle, id: u64) -> Option<(String, String)> {
    let transcriber = app.state::<Transcriber>();
    let queue = transcriber.lock();
    queue.jobs.iter().find(|job| job.id == id).map(|job| (job.name.clone(), job.text.clone()))
}

/// Removing a job also cancels it: the worker stops once it finds it gone.
pub fn remove(app: &AppHandle, id: u64) {
    app.state::<Transcriber>().lock().jobs.retain(|job| job.id != id);
    changed(app);
}

pub fn add_files(app: &AppHandle, paths: Vec<PathBuf>) {
    for path in paths.into_iter().filter(|path| path.is_file()) {
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        add(app, name, path, false);
    }
}

pub fn add_recording(app: &AppHandle, name: String, recording: &[u8]) -> Result<(), String> {
    let write = || -> std::io::Result<PathBuf> {
        let directory = app.path().app_cache_dir().map_err(std::io::Error::other)?;
        std::fs::create_dir_all(&directory)?;
        let id = app.state::<Transcriber>().lock().next_id;
        let path = directory.join(format!("recording-{}-{id}", std::process::id()));
        std::fs::write(&path, recording)?;
        Ok(path)
    };
    let path = write().map_err(|error| format!("The recording could not be kept: {error}"))?;
    add(app, name, path, true);
    Ok(())
}

fn add(app: &AppHandle, name: String, source: PathBuf, delete_after: bool) {
    let transcriber = app.state::<Transcriber>();
    let mut queue = transcriber.lock();
    let id = queue.next_id;
    queue.next_id += 1;
    queue.jobs.push(Job {
        id,
        name,
        state: State::Waiting,
        progress: None,
        seconds: 0.0,
        text: String::new(),
        error: None,
    });
    let worker = queue.worker.get_or_insert_with(|| start_worker(app.clone()));
    let _ = worker.send(Task { id, source, delete_after });
    drop(queue);
    changed(app);
}

fn start_worker(app: AppHandle) -> Sender<Task> {
    let (sender, tasks) = mpsc::channel::<Task>();
    std::thread::spawn(move || {
        for task in tasks {
            if edit(&app, task.id, |job| job.state = State::Working) {
                let result = run(&app, &task);
                edit(&app, task.id, |job| match result {
                    Ok(()) => job.state = State::Done,
                    Err(message) => {
                        job.state = State::Failed;
                        job.error = Some(message);
                    }
                });
            }
            if task.delete_after {
                let _ = std::fs::remove_file(&task.source);
            }
        }
    });
    sender
}

/// Changes a job, and reports whether it still exists.
fn edit(app: &AppHandle, id: u64, change: impl FnOnce(&mut Job)) -> bool {
    let transcriber = app.state::<Transcriber>();
    let mut queue = transcriber.lock();
    let Some(job) = queue.jobs.iter_mut().find(|job| job.id == id) else {
        return false;
    };
    change(job);
    drop(queue);
    changed(app);
    true
}

fn changed(app: &AppHandle) {
    let _ = app.emit(CHANGED, ());
}

fn run(app: &AppHandle, task: &Task) -> Result<(), String> {
    let ffmpeg = server::ffmpeg(app).map_err(|error| error.to_string())?;
    let mut decoder = Decoder::open(&ffmpeg, &task.source)
        .map_err(|error| format!("FFmpeg could not be started: {error}"))?;
    let gateway = Gateway::new();
    let language = settings::get(app).language;
    let mut heard = false;
    let mut seconds = 0.0;
    while let Some(piece) = decoder.next_piece()? {
        let session = app
            .state::<Supervisor>()
            .session()
            .ok_or("The gateway is not running. Try again once it is.")?;
        let text = gateway.transcribe(&session, &piece, &language)?;
        heard |= !text.is_empty();
        seconds += piece.len() as f32 / audio::SAMPLE_RATE as f32;
        let progress = decoder.duration().map(|total| (seconds / total).min(1.0));
        let still_wanted = edit(app, task.id, |job| {
            append(&mut job.text, &text);
            job.seconds = seconds;
            job.progress = progress;
        });
        if !still_wanted {
            return Ok(());
        }
    }
    if heard {
        Ok(())
    } else {
        Err("No speech was found.".into())
    }
}

/// Joins two pieces, without a space in scripts that do not use them.
fn append(text: &mut String, piece: &str) {
    let unspaced = |c: char| matches!(c, '\u{2E80}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}' | '\u{FF00}'..='\u{FFEF}' | '\u{0E00}'..='\u{0E7F}');
    let piece = piece.trim();
    if piece.is_empty() {
        return;
    }
    let joined = text.chars().last().is_none_or(unspaced) || piece.starts_with(unspaced);
    if !text.is_empty() && !joined {
        text.push(' ');
    }
    text.push_str(piece);
}

#[derive(Deserialize)]
struct Transcript {
    text: String,
}

#[derive(Deserialize)]
struct Problem {
    error: ProblemDetail,
}

#[derive(Deserialize)]
struct ProblemDetail {
    code: String,
    message: String,
}

struct Gateway(Agent);

impl Gateway {
    fn new() -> Self {
        let config = Agent::config_builder()
            // The gateway is on this computer. A proxy could not reach it, and
            // should not see the recording or the token.
            .proxy(None)
            .http_status_as_error(false)
            .timeout_global(Some(REPLY_TIMEOUT))
            .build();
        Self(config.into())
    }

    fn transcribe(&self, to: &Session, piece: &[i16], language: &str) -> Result<String, String> {
        let unreachable = |error: ureq::Error| format!("The gateway did not answer: {error}");
        let mut response = self
            .0
            .post(format!("{}v1/audio/transcriptions", to.url))
            .header("Authorization", format!("Bearer {}", to.token))
            .header("Content-Type", format!("multipart/form-data; boundary={BOUNDARY}"))
            .send(&form(&audio::wav(piece), language))
            .map_err(unreachable)?;
        let succeeded = response.status().is_success();
        let body = response.body_mut().read_to_string().map_err(unreachable)?;
        read_reply(succeeded, &body)
    }
}

fn read_reply(succeeded: bool, body: &str) -> Result<String, String> {
    if succeeded {
        return serde_json::from_str::<Transcript>(body)
            .map(|transcript| transcript.text)
            .map_err(|error| error.to_string());
    }
    match serde_json::from_str::<Problem>(body) {
        // A quiet stretch in a longer recording is not a failure.
        Ok(problem) if problem.error.code == "silent_audio" => Ok(String::new()),
        Ok(problem) if problem.error.code == "engine_unavailable" => {
            Err("No speech model is ready. Choose one under Models.".into())
        }
        Ok(problem) => Err(problem.error.message),
        Err(_) => Err("The gateway could not transcribe this.".into()),
    }
}

/// `language` comes from the page, so it is reduced to what a tag can hold.
fn form(wav: &[u8], language: &str) -> Vec<u8> {
    let language: String =
        language.chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_')).collect();
    let mut body = format!(
        "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n{language}\r\n\
         --{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n\
         Content-Type: audio/wav\r\n\r\n"
    )
    .into_bytes();
    body.extend(wav);
    body.extend(format!("\r\n--{BOUNDARY}--\r\n").bytes());
    body
}

/// A file name for saving a transcript: the source's, with `.txt`.
pub fn transcript_name(source: &str) -> String {
    let stem = Path::new(source).file_stem().unwrap_or_default().to_string_lossy();
    format!("{}.txt", stem.replace([':', '/', '\\'], "-"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn joined(pieces: &[&str]) -> String {
        let mut text = String::new();
        pieces.iter().for_each(|piece| append(&mut text, piece));
        text
    }

    #[test]
    fn pieces_are_joined_the_way_the_script_is_written() {
        assert_eq!(joined(&["Hello there.", "", " How are you?"]), "Hello there. How are you?");
        assert_eq!(joined(&["今日は。", "元気ですか"]), "今日は。元気ですか");
    }

    #[test]
    fn silence_is_not_a_failure_but_a_missing_model_is() {
        let problem = |code| format!(r#"{{"error":{{"code":"{code}","message":"m"}}}}"#);
        assert_eq!(read_reply(false, &problem("silent_audio")), Ok(String::new()));
        assert!(read_reply(false, &problem("engine_unavailable")).unwrap_err().contains("Models"));
        assert_eq!(read_reply(false, &problem("other")), Err("m".into()));
        assert_eq!(read_reply(true, r#"{"text":"hi"}"#), Ok("hi".into()));
    }

    #[test]
    fn a_language_cannot_add_form_fields() {
        let body = String::from_utf8(form(b"", "en\r\n--x")).expect("utf8");
        assert!(body.contains("\r\n\r\nen--x\r\n"));
    }

    #[test]
    fn transcripts_are_named_after_their_source() {
        assert_eq!(transcript_name("talk.final.mp3"), "talk.final.txt");
        assert_eq!(transcript_name("Recording 10:30"), "Recording 10-30.txt");
    }
}
