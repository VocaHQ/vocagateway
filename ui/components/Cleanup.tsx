"use client";

import { useEffect, useState } from "react";

import { api, useApi } from "../lib/api.ts";
import { describeCleanup } from "../lib/cleanup.ts";
import { diffWords } from "../lib/diff.ts";
import { bytes, languageName } from "../lib/format.ts";
import type { CleanupConfig, CleanupModel, CleanupOutcome } from "../lib/types.ts";
import { Card, Changes, Field, Loading, PageHead, Progress, Switch, useAction, useConfirm } from "./ui.tsx";

const STATES: Record<CleanupConfig["state"], string> = {
  disabled: "Off",
  unavailable: "Not ready",
  loading: "Loading the model",
  ready: "Ready",
  offloaded: "Unloaded while idle",
  error: "Failed",
};
const TIME_LIMITS = [2, 5, 10, 20, 30];
const IDLE_MINUTES = [5, 15, 30, 60, 120];
const withCurrent = (choices: number[], current: number) =>
  [...new Set([...choices, current])].sort((a, b) => a - b);

export function Cleanup() {
  const [fast, setFast] = useState(false);
  const { data: config, error, reload } = useApi<CleanupConfig>("/v1/admin/cleanup", fast ? 2000 : 10_000);
  const models = useApi<CleanupModel[]>("/v1/admin/cleanup/models", fast ? 2000 : 10_000);
  const { busy, run } = useAction();
  const moving =
    config?.state === "loading" || (models.data?.some((model) => model.state === "downloading") ?? false);
  useEffect(() => setFast(moving), [moving]);
  if (!config) return <Loading error={error} />;

  const locked = (name: string) => config.locked_settings.includes(name);
  const save = (change: Record<string, unknown>) =>
    run(async () => {
      await api("/v1/admin/cleanup", "PUT", change);
      await reload();
    }, "Saved.");

  return (
    <>
      <PageHead title="Transcript cleanup">
        A small text model on this machine fixes grammar and punctuation after speech recognition.
      </PageHead>
      <Card
        title={STATES[config.state]}
        aside={
          config.model_installed && config.enabled && config.state !== "loading" && config.state !== "ready" ? (
            <button type="button" disabled={busy} onClick={() => run(async () => { await api("/v1/admin/cleanup/warmup", "POST"); await reload(); })}>
              Load model now
            </button>
          ) : undefined
        }
      >
        <Switch
          label="Clean up transcripts"
          hint="Dictations in the Raw style are never changed."
          checked={config.enabled}
          disabled={busy || locked("enabled")}
          onChange={(enabled) => save({ enabled })}
        />
        {!config.runtime_available && <p className="notice warn">{config.runtime_hint || "The cleanup runtime is not installed."}</p>}
        {config.enabled && !config.model_installed && <p className="notice">Download a cleanup model below to finish.</p>}
        {config.detail && <p className="notice failed">{config.detail}</p>}
      </Card>

      <TryIt config={config} />

      <Card title="Cleanup models">
        <ul className="models">
          {models.data?.map((model) => (
            <CleanupRow key={model.id} model={model} reload={async () => { await Promise.all([models.reload(), reload()]); }} />
          ))}
        </ul>
        {models.error && <p className="notice failed">{models.error}</p>}
      </Card>

      <Card title="Behaviour">
        {config.locked_settings.length > 0 && (
          <p className="notice">Set by the environment: {config.locked_settings.join(", ")}.</p>
        )}
        <div className="form-grid">
          <Field label="Default" hint="A client can choose otherwise.">
            <select value={config.mode} disabled={busy || locked("mode")} onChange={(event) => save({ mode: event.target.value })}>
              <option value="conservative">Conservative</option>
              <option value="off">Off</option>
            </select>
          </Field>
          <Field label="When the language is automatic" hint="Speech engines do not report what they detected.">
            <select value={config.auto_language} disabled={busy || locked("auto_language")} onChange={(event) => save({ auto_language: event.target.value })}>
              <option value="">Leave the transcript alone</option>
              {config.languages.map((code) => <option key={code} value={code}>Treat it as {languageName(code)}</option>)}
            </select>
          </Field>
          <Field label="Time limit" hint="After this, the plain transcript is used.">
            <select value={config.timeout_seconds} disabled={busy || locked("timeout_seconds")} onChange={(event) => save({ timeout_seconds: Number(event.target.value) })}>
              {withCurrent(TIME_LIMITS, config.timeout_seconds).map((seconds) => <option key={seconds} value={seconds}>{seconds} seconds</option>)}
            </select>
          </Field>
          <Field label="Unload after">
            <select value={config.idle_unload_minutes} disabled={busy || !config.idle_unload_enabled} onChange={(event) => save({ idle_unload_minutes: Number(event.target.value) })}>
              {withCurrent(IDLE_MINUTES, config.idle_unload_minutes).map((minutes) => <option key={minutes} value={minutes}>{minutes} minutes idle</option>)}
            </select>
          </Field>
        </div>
        <Switch
          label="Free memory when idle"
          hint="The next correction waits for the model to load again."
          checked={config.idle_unload_enabled}
          disabled={busy}
          onChange={(idle_unload_enabled) => save({ idle_unload_enabled })}
        />
      </Card>
    </>
  );
}

function CleanupRow({ model, reload }: { model: CleanupModel; reload: () => Promise<void> }) {
  const { busy, run } = useAction();
  const confirm = useConfirm();
  const base = `/v1/admin/cleanup/models/${encodeURIComponent(model.id)}`;
  const act = (action: () => Promise<unknown>, done?: string) =>
    run(async () => { await action(); await reload(); }, done);
  return (
    <li className={model.active ? "model active" : "model"}>
      <div className="model-main">
        <strong className="model-name">{model.label}</strong>
        <p>{bytes(model.size_bytes)} · needs {model.minimum_ram_gb} GB of memory · {model.license_name}</p>
        <small className="line">{model.description}</small>
        {model.error && <small className="line failed">{model.error}</small>}
      </div>
      <div className="model-actions">
        {model.active && model.state === "installed" && <span className="tag good">In use</span>}
        {model.state === "downloading" && <Progress transfer={model} />}
        {model.state === "not_installed" && model.installable && (
          <button type="button" disabled={busy} onClick={() => act(() => api(`${base}/download`, "POST"))}>Download</button>
        )}
        {model.state === "installed" && !model.active && (
          <button type="button" className="primary" disabled={busy} onClick={() => act(() => api("/v1/admin/cleanup", "PUT", { model_id: model.id }), `Now using ${model.label}.`)}>Use</button>
        )}
        {model.state === "installed" && (
          <button type="button" className="quiet" disabled={busy} onClick={async () => {
            if (await confirm({ title: `Delete ${model.label}?`, detail: `This frees ${bytes(model.size_bytes)} on this machine. You can download it again later.`, action: "Delete" })) void act(() => api(base, "DELETE"), `${model.label} deleted.`);
          }}>Delete</button>
        )}
      </div>
    </li>
  );
}

const SAMPLE =
  "so i told the team we cant ship on friday because the api isnt ready and we still need to review the migration";
type Preview = { without_cleanup: string; transcript: string; cleanup: CleanupOutcome };

function TryIt({ config }: { config: CleanupConfig }) {
  const [text, setText] = useState("");
  const [language, setLanguage] = useState("en");
  const [result, setResult] = useState<Preview | null>(null);
  const { busy, run } = useAction();
  // Compared with what the gateway writes without the model, so the model is
  // not credited for spacing and capitals the gateway fixes anyway.
  const pieces = result && diffWords(result.without_cleanup, result.transcript);
  return (
    <Card title="Try it">
      <textarea
        aria-label="Text to correct"
        rows={3}
        maxLength={2000}
        placeholder="Type a sentence the way speech recognition might write it"
        value={text}
        onChange={(event) => setText(event.target.value)}
      />
      <div className="row">
        <select aria-label="Language of the text" value={language} onChange={(event) => setLanguage(event.target.value)}>
          {(config.languages.length ? config.languages : ["en"]).map((code) => <option key={code} value={code}>{languageName(code)}</option>)}
        </select>
        <button type="button" className="primary" disabled={busy || !text.trim()} onClick={() => run(async () => setResult(await api<Preview>("/v1/admin/cleanup/preview", "POST", { text: text.trim(), language })))}>
          {busy ? "Correcting" : "Correct this text"}
        </button>
        <button type="button" className="quiet" onClick={() => setText(SAMPLE)}>Use a sample</button>
      </div>
      {result && pieces && (
        <div className="result">
          <p className="transcript"><Changes pieces={pieces.after} /></p>
          <small>{describeCleanup(result.cleanup, pieces.after.filter((piece) => piece.changed).length)}</small>
          {result.without_cleanup !== result.transcript && (
            <details><summary>Without the model</summary><p>{result.without_cleanup}</p></details>
          )}
        </div>
      )}
    </Card>
  );
}
