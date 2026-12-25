//! Turns any media file into pieces the gateway accepts.
//!
//! The gateway limits the length and size of one request. The bundled FFmpeg
//! decodes the file to a stream here, and that is cut at quiet moments, so a
//! recording of any length works and only one piece is in memory at a time.

use std::io::{self, BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

pub const SAMPLE_RATE: usize = 16_000;
const BYTES_PER_SAMPLE: usize = 2;
/// Long enough to give a model context, short enough to show progress.
const LONGEST_PIECE: usize = 60 * SAMPLE_RATE;
/// A cut is looked for in this much of the end of a piece.
const CUT_SEARCH: usize = 20 * SAMPLE_RATE;
/// The span whose loudness is compared: about the pause between two words.
const CUT_WINDOW: usize = SAMPLE_RATE / 5;
/// The gateway refuses anything shorter than 0.15 s.
const SHORTEST_PIECE: usize = SAMPLE_RATE / 5;

pub struct Decoder {
    child: Child,
    stdout: ChildStdout,
    log: Option<JoinHandle<String>>,
    duration: Arc<Mutex<Option<f32>>>,
    pending: Vec<i16>,
    finished: bool,
}

impl Decoder {
    pub fn open(ffmpeg: &Path, source: &Path) -> io::Result<Self> {
        let mut command = Command::new(ffmpeg);
        command
            .args(["-nostdin", "-hide_banner", "-nostats"])
            // A playlist file could otherwise make FFmpeg fetch from the network.
            .args(["-protocol_whitelist", "file,pipe", "-i"])
            .arg(source)
            .args(["-map", "0:a:0", "-ac", "1", "-ar", &SAMPLE_RATE.to_string()])
            .args(["-f", "s16le", "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        crate::server::without_console(&mut command);
        let mut child = command.spawn()?;
        let stdout = child.stdout.take().expect("stdout is piped");
        let stderr = child.stderr.take().expect("stderr is piped");
        let duration = Arc::new(Mutex::new(None));
        let found = Arc::clone(&duration);
        let log = std::thread::spawn(move || {
            let mut last = String::new();
            for line in BufReader::new(stderr).split(b'\n').map_while(Result::ok) {
                let line = String::from_utf8_lossy(&line).trim().to_owned();
                if let Some(seconds) = parse_duration(&line) {
                    *found.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(seconds);
                }
                if !line.is_empty() {
                    last = line;
                }
            }
            last
        });
        Ok(Self { child, stdout, log: Some(log), duration, pending: Vec::new(), finished: false })
    }

    /// Seconds in the whole file, once FFmpeg has said so.
    pub fn duration(&self) -> Option<f32> {
        *self.duration.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The next piece, or `None` at the end of the file.
    pub fn next_piece(&mut self) -> Result<Option<Vec<i16>>, String> {
        while !self.finished && self.pending.len() < LONGEST_PIECE {
            let missing = (LONGEST_PIECE - self.pending.len()) * BYTES_PER_SAMPLE;
            let mut bytes = Vec::with_capacity(missing);
            self.stdout
                .by_ref()
                .take(missing as u64)
                .read_to_end(&mut bytes)
                .map_err(|error| error.to_string())?;
            self.finished = bytes.len() < missing;
            self.pending
                .extend(bytes.as_chunks::<2>().0.iter().map(|pair| i16::from_le_bytes(*pair)));
        }
        if self.finished {
            self.check_exit()?;
        }
        let end = if self.finished && self.pending.len() <= LONGEST_PIECE {
            self.pending.len()
        } else {
            quietest_cut(&self.pending)
        };
        let rest = self.pending.split_off(end);
        let piece = std::mem::replace(&mut self.pending, rest);
        Ok((piece.len() >= SHORTEST_PIECE).then_some(piece))
    }

    fn check_exit(&mut self) -> Result<(), String> {
        let Some(log) = self.log.take() else {
            return Ok(());
        };
        let status = self.child.wait().map_err(|error| error.to_string())?;
        let last = log.join().unwrap_or_default();
        // A damaged file can still hold usable audio before the damage.
        if status.success() || !self.pending.is_empty() {
            return Ok(());
        }
        if last.contains("matches no streams") || last.contains("Invalid argument") {
            return Err("This file has no sound in it.".into());
        }
        Err("This file could not be read as audio or video.".into())
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Where to end a piece: the middle of the quietest moment near its end.
fn quietest_cut(samples: &[i16]) -> usize {
    let from = samples.len().saturating_sub(CUT_SEARCH);
    let step = CUT_WINDOW / 4;
    let quietest = (from..=samples.len().saturating_sub(CUT_WINDOW)).step_by(step).min_by_key(
        |start| -> u64 {
            samples[*start..start + CUT_WINDOW]
                .iter()
                .map(|sample| u64::from(sample.unsigned_abs()))
                .sum()
        },
    );
    quietest.map_or(samples.len(), |start| start + CUT_WINDOW / 2)
}

/// Reads FFmpeg's `Duration: 00:01:02.50, start: ...`.
fn parse_duration(line: &str) -> Option<f32> {
    let text = line.strip_prefix("Duration: ")?.split(',').next()?;
    text.split(':').try_fold(0.0, |total, part| Some(total * 60.0 + part.parse::<f32>().ok()?))
}

/// Wraps samples as the WAV file the phone apps send as well.
pub fn wav(samples: &[i16]) -> Vec<u8> {
    let size = (samples.len() * BYTES_PER_SAMPLE) as u32;
    let rate = SAMPLE_RATE as u32;
    let mut file = Vec::with_capacity(44 + size as usize);
    file.extend(b"RIFF");
    file.extend((36 + size).to_le_bytes());
    file.extend(b"WAVEfmt ");
    file.extend(16_u32.to_le_bytes());
    file.extend(1_u16.to_le_bytes()); // PCM
    file.extend(1_u16.to_le_bytes()); // mono
    file.extend(rate.to_le_bytes());
    file.extend((rate * BYTES_PER_SAMPLE as u32).to_le_bytes());
    file.extend((BYTES_PER_SAMPLE as u16).to_le_bytes());
    file.extend(16_u16.to_le_bytes()); // bits per sample
    file.extend(b"data");
    file.extend(size.to_le_bytes());
    file.extend(samples.iter().flat_map(|sample| sample.to_le_bytes()));
    file
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_piece_ends_in_a_pause() {
        let mut samples = vec![8_000_i16; LONGEST_PIECE];
        let pause = LONGEST_PIECE - 5 * SAMPLE_RATE;
        samples[pause..pause + SAMPLE_RATE].fill(0);
        let cut = quietest_cut(&samples);
        assert!((pause..pause + SAMPLE_RATE).contains(&cut), "cut at {cut}");
    }

    #[test]
    fn steady_sound_is_still_cut() {
        let cut = quietest_cut(&vec![8_000; LONGEST_PIECE]);
        assert!((LONGEST_PIECE - CUT_SEARCH..=LONGEST_PIECE).contains(&cut));
    }

    #[test]
    fn durations_are_read_from_ffmpeg() {
        assert_eq!(parse_duration("Duration: 01:02:03.50, start: 0.0"), Some(3723.5));
        assert_eq!(parse_duration("Duration: N/A, bitrate: N/A"), None);
        assert_eq!(parse_duration("Stream #0:0: Audio"), None);
    }

    #[test]
    fn a_wav_has_the_right_sizes() {
        let file = wav(&[1, -1]);
        assert_eq!(file.len(), 48);
        assert_eq!(file[4..8], 40_u32.to_le_bytes());
        assert_eq!(file[40..44], 4_u32.to_le_bytes());
    }
}
