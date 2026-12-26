"use client";

import { useState, type ReactNode } from "react";

import { api, useApi } from "../lib/api.ts";
import { example, isLocal, LANGUAGES, speechExample, type Language } from "../lib/examples.ts";
import type { DeviceToken, Health } from "../lib/types.ts";
import type { Go } from "./Shell.tsx";
import { Card, Chip, copyText, Dialog, Field, PageHead, useAction, useConfirm } from "./ui.tsx";

const DOCS = "https://github.com/VocaHQ/vocagateway/blob/main/docs/api.md";

// What a key may be allowed to do.
const PERMISSIONS: Record<string, string> = { transcribe: "Transcribe", speak: "Speak" };
const EXPLAINED: Record<string, string> = {
  transcribe: "Send recordings and get text back.",
  speak: "Turn text into speech with your voice models.",
};

export function Api({ go }: { go: Go }) {
  return (
    <>
      <PageHead title="API">
        Transcribe and speak from your own scripts and apps. It works like OpenAI’s audio API, on this machine.
      </PageHead>
      <Keys />
      <QuickStart go={go} />
      <Reference />
    </>
  );
}

function Keys() {
  const { data, error, reload } = useApi<DeviceToken[]>("/v1/admin/tokens");
  const [creating, setCreating] = useState(false);
  const { busy, run } = useAction();
  const confirm = useConfirm();
  const keys = data?.filter((token) => token.kind === "api");
  return (
    <Card title="API keys" aside={<button type="button" className="primary" onClick={() => setCreating(true)}>Create key</button>}>
      <p>A key does only what you allow here. It cannot change settings, models or other keys. Give each app its own.</p>
      {error && <p className="notice failed">{error}</p>}
      {keys?.length === 0 && <p className="empty">No keys yet. Create one for the first app that will use this gateway.</p>}
      {keys && keys.length > 0 && (
        <ul className="plain">
          {keys.map((key) => (
            <li key={key.id}>
              <span>
                {key.label}
                <small className="line">
                  {key.permissions.map((name) => PERMISSIONS[name] ?? name).join(", ") || "No permissions"}
                  {key.created_at && ` · Created ${new Date(key.created_at).toLocaleDateString()}`}
                </small>
              </span>
              <span className="row">
                <button type="button" className="quiet" disabled={busy} onClick={async () => {
                  if (await confirm({ title: `Revoke ${key.label}?`, detail: "Apps using this key stop working at once. This cannot be undone.", action: "Revoke" }))
                    void run(async () => {
                      await api(`/v1/admin/tokens/${encodeURIComponent(key.id)}`, "DELETE");
                      await reload();
                    }, `${key.label} revoked.`);
                }}>Revoke</button>
              </span>
            </li>
          ))}
        </ul>
      )}
      {creating && <NewKey reload={reload} onClose={() => setCreating(false)} />}
    </Card>
  );
}

function NewKey({ reload, onClose }: { reload: () => Promise<void>; onClose: () => void }) {
  const [created, setCreated] = useState<{ label: string; token: string } | null>(null);
  const { busy, run } = useAction();
  if (created) {
    return (
      <Dialog
        key="created"
        title={`Key for ${created.label}`}
        onClose={onClose}
        keep
        actions={<button type="button" className="primary" onClick={() => run(() => copyText(created.token), "Key copied.")}>Copy key</button>}
      >
        <p>Copy it now. The gateway keeps only a fingerprint, so it cannot show the key again.</p>
        <code className="block secret">{created.token}</code>
      </Dialog>
    );
  }
  return (
    <Dialog
      key="new"
      title="Create an API key"
      onClose={onClose}
      actions={<button form="new-key" className="primary" disabled={busy}>{busy ? "Creating" : "Create key"}</button>}
    >
      <form id="new-key" onSubmit={(event) => {
        event.preventDefault();
        const form = new FormData(event.currentTarget);
        void run(async () => {
          const label = String(form.get("label")).trim();
          const permissions = form.getAll("permission");
          if (!permissions.length) throw new Error("Choose what this key may do.");
          setCreated(await api("/v1/admin/tokens", "POST", { label, kind: "api", permissions }));
          await reload();
        });
      }}>
        <Field label="What will use this key?">
          <input name="label" required maxLength={100} placeholder="Meeting notes script" />
        </Field>
        <fieldset>
          <legend>It may</legend>
          {Object.entries(PERMISSIONS).map(([name, label]) => (
            <label key={name} className="option">
              <input type="checkbox" name="permission" value={name} defaultChecked={name === "transcribe"} />
              <span>{label}<small>{EXPLAINED[name]}</small></span>
            </label>
          ))}
        </fieldset>
      </form>
    </Dialog>
  );
}

function Example({ title, text, children }: {
  title: string;
  text: (language: Language, origin: string) => string;
  children: ReactNode;
}) {
  const [language, setLanguage] = useState<Language>("curl");
  const { run } = useAction();
  const code = text(language, location.origin);
  return (
    <Card title={title} aside={<button type="button" className="quiet" onClick={() => run(() => copyText(code), "Example copied.")}>Copy</button>}>
      <div className="chips">
        {LANGUAGES.map((name) => <Chip key={name} on={name === language} onClick={() => setLanguage(name)}>{name}</Chip>)}
      </div>
      <pre className="code" tabIndex={0} aria-label={`${title}, ${language} example`}><code>{code}</code></pre>
      {children}
    </Card>
  );
}

function QuickStart({ go }: { go: Go }) {
  return (
    <>
      <Example title="Send a recording" text={example}>
        <p>The answer is <code>{'{"text": "…"}'}</code>.</p>
        {isLocal(location.hostname) && (
          <p>
            This address works on this machine only. For another device, use one from{" "}
            <button type="button" className="link" onClick={() => go("pair")}>Pair &amp; test</button>.
          </p>
        )}
        <p>For an app with OpenAI-compatible speech settings, use base URL <code>{location.origin}/v1</code>, your key, and any model name.</p>
      </Example>
      <Example title="Turn text into speech" text={speechExample}>
        <p>
          The audio arrives while it is still being spoken. This needs a voice model from{" "}
          <button type="button" className="link" onClick={() => go("voices")}>Voices</button> and a key that may speak.
        </p>
      </Example>
    </>
  );
}

function Reference() {
  const { data: health } = useApi<Health>("/health");
  return (
    <Card title="Reference" aside={<a href={DOCS} target="_blank" rel="noreferrer">Full documentation</a>}>
      <p><code>POST /v1/audio/transcriptions</code> takes a multipart form.</p>
      <dl className="facts">
        <dt><code>file</code></dt><dd>Required. wav, mp3, m4a, mp4, flac, ogg, opus or webm, up to 25 MB{health && ` and ${health.maximum_duration_seconds / 60} minutes`}.</dd>
        <dt><code>language</code></dt><dd>A code such as <code>en</code> or <code>hi</code>. Leave it out to detect it, if the model can.</dd>
        <dt><code>cleanup</code></dt><dd><code>conservative</code> corrects the transcript with the cleanup model. <code>off</code> is the default.</dd>
        <dt><code>response_format</code></dt><dd><code>json</code>, <code>text</code>, <code>verbose_json</code> with timestamps, or <code>srt</code> and <code>vtt</code> subtitles.</dd>
        <dt><code>model</code></dt><dd>Accepted and ignored. The model selected on Models is used.</dd>
      </dl>
      <p><code>POST /v1/audio/speech</code> takes JSON.</p>
      <dl className="facts">
        <dt><code>input</code></dt><dd>Required. Up to 4,096 characters.</dd>
        <dt><code>voice</code></dt><dd>A voice from <code>GET /v1/audio/voices</code>. Leave it out for the default voice.</dd>
        <dt><code>language</code></dt><dd>A code such as <code>en</code> or <code>hi</code>. Leave it out to work it out from the text.</dd>
        <dt><code>response_format</code></dt><dd><code>mp3</code> is the default. Also <code>opus</code>, <code>aac</code>, <code>flac</code>, <code>wav</code> and <code>pcm</code>.</dd>
        <dt><code>speed</code></dt><dd>0.25 to 4. The default is 1.</dd>
      </dl>
      <p>Errors are <code>{'{"error": {"code": "…", "message": "…"}}'}</code>:</p>
      <dl className="facts">
        <dt>401</dt><dd>The key is missing, wrong or revoked.</dd>
        <dt>403</dt><dd>The API key is not allowed to do this.</dd>
        <dt>413</dt><dd>The file is too large.</dd>
        <dt>415</dt><dd>The file type is not supported.</dd>
        <dt>422</dt><dd>The recording is empty, silent, too long or unreadable, or the model cannot do what was asked.</dd>
        <dt>503</dt><dd>No model is ready, or too many requests are waiting. Try again shortly.</dd>
      </dl>
    </Card>
  );
}
