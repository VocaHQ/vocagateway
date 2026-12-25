"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { api, request, useApi } from "../lib/api.ts";
import { describeCleanup } from "../lib/cleanup.ts";
import { diffWords } from "../lib/diff.ts";
import { clock, duration, engineLabel, languageName } from "../lib/format.ts";
import type { CleanupConfig, Health, Pairing, TestRun } from "../lib/types.ts";
import { Card, Changes, copyText, Dialog, Field, Loading, PageHead, useAction, useToast } from "./ui.tsx";

type Device = { id: string; label: string; token: string };

export function Pair() {
  return (
    <>
      <PageHead title="Pair and test">Connect VocaPhone, then check speed and accuracy with your own voice.</PageHead>
      <PairCard />
      <Microphone />
    </>
  );
}

function PairCard() {
  const [device, setDevice] = useState<Device | null>(null);
  const [address, setAddress] = useState("");
  const [revision, setRevision] = useState(0);
  const [pairing, setPairing] = useState<Pairing | null>(null);
  const [qr, setQr] = useState("");
  const [error, setError] = useState("");
  const [enlarged, setEnlarged] = useState(false);
  const { busy, run } = useAction();
  const notify = useToast();

  const load = useCallback(async () => {
    const query = new URLSearchParams();
    if (address) {
      // Already complete: the gateway returned it, port included or not.
      query.set("url", address);
      query.set("include_port", "false");
    }
    if (device) query.set("token_id", device.id);
    const next = await api<Pairing>(`/v1/admin/pairing?${query}`);
    // The gateway answers with its main token when it no longer holds a device's
    // secret. That QR must never be shown under the device's name.
    if (device && JSON.parse(next.payload).token !== device.token)
      throw new Error(`${device.label} needs a new code. Create one in Settings.`);
    const svg = await (await request(`/v1/admin/pairing/qr.svg?${query}`)).text();
    return { next, image: `data:image/svg+xml,${encodeURIComponent(svg)}` };
  }, [address, device]);

  useEffect(() => {
    let current = true;
    load().then(
      ({ next, image }) => {
        if (!current) return;
        setPairing(next);
        setQr(image);
        setError("");
      },
      (problem: Error) => {
        if (!current) return;
        setQr("");
        setError(problem.message);
      },
    );
    return () => {
      current = false;
    };
  }, [load, revision]);

  // The gateway remembers the choice, so the next visit starts from it.
  const choose = (url: string, include_port: boolean) =>
    run(async () => {
      const chosen = await api<{ url: string }>("/v1/admin/pairing/addresses", "POST", { url, include_port });
      setAddress(chosen.url);
    });
  const forget = (url: string) =>
    run(async () => {
      await api(`/v1/admin/pairing/addresses?url=${encodeURIComponent(url)}`, "DELETE");
      if (address === url) setAddress("");
      // The removed address may be the one on show without having been picked here.
      setRevision((current) => current + 1);
    }, "Address removed.");

  const owner = device ? device.label : "the main gateway token";
  return (
    <Card title="Connect VocaPhone">
      <div className="pairing">
        <div className="qr">
          {qr && pairing ? (
            <button type="button" onClick={() => setEnlarged(true)} aria-label="Enlarge the pairing code">
              <img src={qr} alt={`Pairing code for ${pairing.url}`} />
            </button>
          ) : (
            <div className="skeleton" />
          )}
        </div>
        <div>
          <p>Scan this in VocaPhone. It contains a live token, so keep it off shared screens.</p>
          {error && <p className="notice failed" role="alert">{error}</p>}
          {pairing && (
            <Field label="Gateway address">
              <select value={pairing.url} disabled={busy} onChange={(event) => choose(event.target.value, false)}>
                {[...new Set([pairing.url, ...pairing.candidates, ...pairing.saved])].map((url) => <option key={url}>{url}</option>)}
              </select>
            </Field>
          )}
          <p><small>This code uses {owner}.</small></p>
          <div className="row">
            <button type="button" disabled={!qr} onClick={() => run(() => copyText(pairing!.payload), "Address and token copied.")}>Copy address and token</button>
            {device && <button type="button" className="quiet" onClick={() => setDevice(null)}>Use the main token</button>}
          </div>
        </div>
      </div>
      <div className="form-grid">
        <form className="inline-form" action={(form) => run(async () => {
          const created = await api<Device>("/v1/admin/tokens", "POST", { label: String(form.get("label")).trim() });
          setDevice(created);
          notify(`Scan the new code with ${created.label}.`);
        })}>
          <Field label="Give a device its own token" hint="You can revoke it later without disturbing other devices.">
            <input name="label" required maxLength={100} placeholder="My phone" />
          </Field>
          <button disabled={busy}>Create code</button>
        </form>
        <form className="inline-form" action={(form) => choose(String(form.get("address")).trim(), form.get("port") === "on")}>
          <Field label="Use another address" hint="A Tailscale name, or any host the phone can reach.">
            <input name="address" required spellCheck={false} placeholder="phone.tailnet.ts.net" />
          </Field>
          <label className="check"><input type="checkbox" name="port" defaultChecked /> Add the gateway port</label>
          <button disabled={busy}>Use address</button>
        </form>
      </div>
      {pairing && pairing.saved.length > 0 && (
        <details>
          <summary>Saved addresses</summary>
          <ul className="plain">
            {pairing.saved.map((url) => (
              <li key={url}>
                <code>{url}</code>
                <span className="row">
                  <button type="button" className="quiet" disabled={busy} onClick={() => forget(url)}>Remove</button>
                </span>
              </li>
            ))}
          </ul>
        </details>
      )}
      {enlarged && qr && (
        <Dialog title="Scan in VocaPhone" onClose={() => setEnlarged(false)}>
          <img className="qr-large" src={qr} alt={`Pairing code for ${pairing?.url}`} />
        </Dialog>
      )}
    </Card>
  );
}

const FALLBACK_LANGUAGES = ["en", "es", "fr", "de", "it", "pt", "nl", "ru", "uk", "pl", "ar", "hi", "bn", "zh", "ja", "ko", "vi", "tr"];
const RECORDING_TYPES = ["audio/mp4", "audio/webm;codecs=opus", "audio/webm", "audio/ogg"];
const mean = (runs: TestRun[], field: "duration_ms" | "normalization_ms" | "inference_ms" | "cleanup_ms") =>
  runs.reduce((sum, item) => sum + item[field], 0) / runs.length;

function Microphone() {
  const { data: health, error: healthError } = useApi<Health>("/health", 5000);
  const { data: cleanup } = useApi<CleanupConfig>("/v1/admin/cleanup");
  const [chosen, setChosen] = useState("auto");
  const [mode, setMode] = useState("off");
  const [runs, setRuns] = useState(1);
  const [seconds, setSeconds] = useState<number | null>(null);
  const [progress, setProgress] = useState("");
  const [results, setResults] = useState<TestRun[]>([]);
  const [error, setError] = useState("");
  const recorder = useRef<MediaRecorder | null>(null);
  const left = useRef(false);
  const opening = useRef(false);
  useEffect(() => {
    left.current = false;
    return () => {
      // Leaving the page must release the microphone and send nothing.
      left.current = true;
      if (recorder.current?.state === "recording") recorder.current.stop();
    };
  }, []);

  const limit = health?.maximum_duration_seconds ?? 300;
  const recording = seconds != null;
  useEffect(() => {
    if (!recording) return;
    const started = Date.now();
    const timer = setInterval(() => {
      const elapsed = (Date.now() - started) / 1000;
      // A tick can land after the recorder stopped; it must not bring the recording back.
      setSeconds((current) => (current == null ? null : elapsed));
      if (elapsed >= limit && recorder.current?.state === "recording") recorder.current.stop();
    }, 250);
    return () => clearInterval(timer);
  }, [recording, limit]);

  if (!health) return <Loading error={healthError} />;
  const listed = health.languages.length > 0 && !health.detects_language_automatically
    ? health.languages : [...new Set([...FALLBACK_LANGUAGES, ...health.languages])];
  const languages = [...(health.requires_explicit_language ? [] : ["auto"]), ...listed];
  const language = languages.includes(chosen) ? chosen : languages[0]!;
  const cleanupUsable = Boolean(cleanup?.enabled && cleanup.model_installed);

  async function transcribe(clip: Blob) {
    const finished: TestRun[] = [];
    try {
      for (let index = 0; index < runs; index += 1) {
        setProgress(runs > 1 ? `Run ${index + 1} of ${runs}` : "Transcribing");
        const query = new URLSearchParams({ language, cleanup_mode: cleanupUsable ? mode : "off" });
        const response = await request(`/v1/admin/test-transcription?${query}`, {
          method: "POST", body: clip, headers: { "Content-Type": clip.type },
        });
        finished.push(await response.json());
      }
      setResults(finished);
    } catch (problem) {
      setError((problem as Error).message);
    } finally {
      setProgress("");
    }
  }

  async function start() {
    setError("");
    setResults([]);
    if (!navigator.mediaDevices || typeof MediaRecorder === "undefined") {
      setError("This browser only records on HTTPS or localhost. Open the gateway that way, or test from your phone.");
      return;
    }
    const type = RECORDING_TYPES.find((candidate) => MediaRecorder.isTypeSupported(candidate));
    if (!type) {
      setError("This browser cannot record audio in a format the gateway accepts.");
      return;
    }
    // A second press while the browser is asking would open a second stream, and
    // nothing would ever close the first.
    if (opening.current) return;
    opening.current = true;
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch {
      setError("The browser did not allow the microphone.");
      return;
    } finally {
      opening.current = false;
    }
    if (left.current) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    const chunks: Blob[] = [];
    const current = new MediaRecorder(stream, { mimeType: type });
    current.ondataavailable = (event) => chunks.push(event.data);
    current.onstop = () => {
      stream.getTracks().forEach((track) => track.stop());
      setSeconds(null);
      if (!left.current) void transcribe(new Blob(chunks, { type: type.split(";")[0]! }));
    };
    recorder.current = current;
    current.start();
    setSeconds(0);
  }

  return (
    <Card title="Test with your voice">
      <div className="form-grid">
        <Field label="Language" hint={health.requires_explicit_language ? "This model cannot detect the language." : undefined}>
          <select value={language} disabled={recording} onChange={(event) => setChosen(event.target.value)}>
            {languages.map((code) => <option key={code} value={code}>{code === "auto" ? "Detect language" : languageName(code)}</option>)}
          </select>
        </Field>
        <Field label="Runs" hint="Several runs show the speed once the model is loaded.">
          <select value={runs} disabled={recording} onChange={(event) => setRuns(Number(event.target.value))}>
            {[1, 3, 5].map((count) => <option key={count} value={count}>{count}</option>)}
          </select>
        </Field>
        {cleanupUsable && (
          <Field label="Cleanup">
            <select value={mode} disabled={recording} onChange={(event) => setMode(event.target.value)}>
              <option value="off">Off</option>
              <option value="conservative">Conservative</option>
            </select>
          </Field>
        )}
      </div>
      {cleanupUsable && mode !== "off" && language === "auto" && !cleanup?.auto_language && (
        <p className="notice warn">Cleanup cannot run while the language is detected. Pick a language.</p>
      )}
      <div className="row">
        <button
          type="button"
          className={recording ? "primary recording" : "primary"}
          disabled={Boolean(progress) || !health.engine_ready}
          onClick={() => (recording ? recorder.current?.stop() : void start())}
        >
          {recording ? "Stop and transcribe" : "Start recording"}
        </button>
        <span aria-live="polite">{progress}</span>
        {recording && <span className="timer">{clock(seconds)} of {clock(limit)}</span>}
        {!health.engine_ready && <small>Choose a speech model first.</small>}
      </div>
      {error && <p className="notice failed" role="alert">{error}</p>}
      {results.length > 0 && <Results runs={results} />}
    </Card>
  );
}

function Results({ runs }: { runs: TestRun[] }) {
  const { run } = useAction();
  const last = runs.at(-1)!;
  // The first run may include loading the model, so it would skew an average.
  const warm = runs.length > 1 ? runs.slice(1) : runs;
  const factors = warm.flatMap((item) => (item.real_time_factor == null ? [] : [item.real_time_factor]));
  const compared = last.original_transcript ? diffWords(last.original_transcript, last.transcript) : null;
  return (
    <div className="result">
      <p className="transcript">{compared ? <Changes pieces={compared.after} /> : last.transcript}</p>
      <div className="row">
        <button type="button" onClick={() => run(() => copyText(last.transcript), "Transcript copied.")}>Copy</button>
        <small>{engineLabel(last.engine)}{runs.length > 1 && ` · average of runs 2 to ${runs.length}`}</small>
      </div>
      {last.cleanup && <small className="line">{describeCleanup(last.cleanup, compared?.after.filter((piece) => piece.changed).length ?? 0)}</small>}
      <dl className="facts">
        <dt>Total</dt><dd>{duration(mean(warm, "duration_ms"))}</dd>
        <dt>Convert audio</dt><dd>{duration(mean(warm, "normalization_ms"))}</dd>
        <dt>Load model (first run)</dt><dd>{duration(runs[0]!.model_load_ms)}</dd>
        <dt>Recognise speech</dt><dd>{duration(mean(warm, "inference_ms"))}</dd>
        {last.cleanup && <><dt>Cleanup</dt><dd>{duration(mean(warm, "cleanup_ms"))}</dd></>}
        <dt>Real-time factor</dt><dd>{factors.length ? `${(factors.reduce((a, b) => a + b, 0) / factors.length).toFixed(2)}×` : "–"}</dd>
        {last.peak_memory_mb != null && <><dt>Peak memory</dt><dd>{Math.round(last.peak_memory_mb)} MB</dd></>}
      </dl>
    </div>
  );
}
