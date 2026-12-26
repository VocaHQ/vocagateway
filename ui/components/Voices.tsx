"use client";

import { useEffect, useRef, useState } from "react";

import { api, request, useApi } from "../lib/api.ts";
import { bytes, duration, languageName } from "../lib/format.ts";
import { play } from "../lib/player.ts";
import type { VoiceModel, VoiceList } from "../lib/types.ts";
import type { Go } from "./Shell.tsx";
import { Card, Field, Loading, PageHead, Progress, saveFile, useAction, useConfirm } from "./ui.tsx";

const SAMPLE = "Hello! Your meeting starts at half past three, and the ticket costs $20.";
const speak = (body: Record<string, unknown>, signal?: AbortSignal) =>
  request("/v1/audio/speech", {
    method: "POST",
    body: JSON.stringify(body),
    headers: { "Content-Type": "application/json" },
    signal,
  });

export function Voices({ go }: { go: Go }) {
  const [downloading, setDownloading] = useState(false);
  const { data, error, reload } = useApi<VoiceModel[]>("/v1/admin/speech/models", downloading ? 1000 : 10_000);
  const active = data?.some((model) => model.state === "downloading") ?? false;
  useEffect(() => setDownloading(active), [active]);
  if (!data) return <Loading error={error} />;
  const ready = data.filter((model) => model.state === "installed" && model.runtime_available);
  return (
    <>
      <PageHead title="Voices">Turn text into speech on this machine.</PageHead>
      {ready.length > 0 && <Listen key={ready.map((model) => model.id).join()} models={ready} reloadModels={reload} go={go} />}
      <Card title={ready.length ? "Voice models" : "Choose a voice model to start"}>
        <ul className="models">
          {data.map((model) => <VoiceModelRow key={model.id} model={model} reload={reload} />)}
        </ul>
      </Card>
    </>
  );
}

function Listen({ models, reloadModels, go }: { models: VoiceModel[]; reloadModels: () => Promise<void>; go: Go }) {
  const [model, setModel] = useState(() => models.find((entry) => entry.default)?.id ?? "");
  const { data, error, reload } = useApi<VoiceList>(`/v1/audio/voices?model=${encodeURIComponent(model)}`);
  const { busy, run } = useAction();
  const [text, setText] = useState(SAMPLE);
  const [chosen, setChosen] = useState("");
  const [language, setLanguage] = useState("auto");
  const [wait, setWait] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const stop = useRef<() => void>(() => {});
  useEffect(() => () => stop.current(), []);
  if (data?.model !== model) return <Loading error={error} />;

  const isDefault = models.some((entry) => entry.id === model && entry.default);
  const voice = chosen || data.default_voice;
  const spoken = data.voices.find((entry) => entry.id === voice);
  const name = spoken?.name ?? voice;
  // Some voices speak only a few of their model's languages.
  const languages = spoken?.languages.length ? spoken.languages : data.languages;
  const wanted = { model, input: text, voice, language };
  const listen = () =>
    run(async () => {
      // Made before anything is awaited: Safari allows sound only straight after a click.
      const context = new AudioContext();
      const abort = new AbortController();
      stop.current = () => {
        abort.abort();
        if (context.state !== "closed") void context.close();
        setPlaying(false);
      };
      setPlaying(true);
      setWait(null);
      const started = performance.now();
      try {
        const audio = await speak({ ...wanted, response_format: "pcm" }, abort.signal);
        await play(context, audio, abort.signal, () => setWait(performance.now() - started));
      } catch (problem) {
        if (!abort.signal.aborted) throw problem;
      } finally {
        stop.current();
      }
    });
  const save = () =>
    run(async () => {
      saveFile(await (await speak(wanted)).blob(), "speech.mp3");
    });
  return (
    <Card title="Listen">
      <Field label="Text">
        <textarea rows={4} maxLength={4096} value={text} onChange={(event) => setText(event.target.value)} />
      </Field>
      <div className="form-grid">
        {models.length > 1 && (
          <Field label="Voice model">
            <select value={model} disabled={busy} onChange={(event) => {
              setModel(event.target.value);
              setChosen("");
              setLanguage("auto");
            }}>
              {models.map((entry) => (
                <option key={entry.id} value={entry.id}>{entry.label}{entry.default ? ", default" : ""}</option>
              ))}
            </select>
          </Field>
        )}
        <Field label="Voice">
          <select value={voice} onChange={(event) => {
            setChosen(event.target.value);
            setLanguage("auto");
          }}>
            {data.voices.map((entry) => (
              <option key={entry.id} value={entry.id}>
                {entry.name.startsWith(entry.id) ? entry.name : `${entry.name} (${entry.id})`}{isDefault && entry.id === data.default_voice ? ", default" : ""}
              </option>
            ))}
          </select>
        </Field>
        {languages.length > 1 && (
          <Field label="Language">
            <select value={language} onChange={(event) => setLanguage(event.target.value)}>
              <option value="auto">Work it out from the text</option>
              {languages
                .map((code) => [code, languageName(code)] as const)
                .sort((a, b) => a[1].localeCompare(b[1]))
                .map(([code, label]) => <option key={code} value={code}>{label}</option>)}
            </select>
          </Field>
        )}
      </div>
      <div className="row">
        {playing ? (
          <button type="button" className="primary" onClick={() => stop.current()}>Stop</button>
        ) : (
          <button type="button" className="primary" disabled={busy || !text.trim()} onClick={() => void listen()}>Listen</button>
        )}
        <button type="button" disabled={busy || !text.trim()} onClick={() => void save()}>Save as MP3</button>
        {(!isDefault || voice !== data.default_voice) && (
          <button type="button" className="quiet" disabled={busy} onClick={() => run(async () => {
            await api("/v1/admin/speech/voice", "PUT", { model, voice });
            await Promise.all([reload(), reloadModels()]);
          }, `${name} is now the default voice.`)}>Make default</button>
        )}
      </div>
      <p aria-live="polite">
        {playing && wait === null && "Preparing the voice…"}
        {wait !== null && `The first sound was ready after ${duration(wait)}.`}
      </p>
      <p>
        The text and the audio are not stored. To use a voice from your own software,{" "}
        <button type="button" className="link" onClick={() => go("api")}>create an API key</button> that may speak.
      </p>
    </Card>
  );
}

function VoiceModelRow({ model, reload }: { model: VoiceModel; reload: () => Promise<void> }) {
  const { busy, run } = useAction();
  const confirm = useConfirm();
  const path = `/v1/admin/speech/models/${encodeURIComponent(model.id)}`;
  const act = (method: string, action = "", done?: string) =>
    run(async () => {
      await api(path + action, method);
      await reload();
    }, done);
  return (
    <li className={model.default ? "model active" : "model"}>
      <div className="model-main">
        <strong className="model-name">{model.label}</strong>{" "}
        {model.default && <span className="tag good">Default</span>}
        <p>{model.description}</p>
        <p>
          {bytes(model.size_bytes)} · {model.voices.length} voices · <a href={model.license_url} target="_blank" rel="noopener noreferrer">{model.license_name}</a>
        </p>
        <small className="line">{model.license_notice}</small>
        <details>
          <summary>{model.languages.length === 1 ? "1 language" : `${model.languages.length} languages`}</summary>
          <p>{model.languages.map(languageName).sort().join(", ")}</p>
        </details>
        {model.runtime_problem && <small className="line">{model.runtime_problem}</small>}
        {model.error && <small className="line failed">{model.error}</small>}
      </div>
      <div className="model-actions">
        {model.state === "downloading" && (
          <>
            <Progress transfer={model} />
            <button type="button" disabled={busy} onClick={() => act("POST", "/cancel")}>Cancel</button>
          </>
        )}
        {model.state === "not_installed" && model.runtime_available && (
          <button type="button" disabled={busy} onClick={() => act("POST", "/download")}>Download</button>
        )}
        {model.state === "installed" && (
          <button type="button" className="quiet" disabled={busy} onClick={async () => {
            if (await confirm({ title: `Delete ${model.label}?`, detail: `Its ${model.voices.length} voices stop working. This frees ${bytes(model.size_bytes)}, and you can download it again later.`, action: "Delete" }))
              void act("DELETE", "", `${model.label} deleted.`);
          }}>Delete</button>
        )}
      </div>
    </li>
  );
}
