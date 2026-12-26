"use client";

import { useState } from "react";

import { api, request, token, useApi } from "../lib/api.ts";
import type { Config, DeviceToken, Status } from "../lib/types.ts";
import { Card, copyText, Dialog, Field, Loading, PageHead, saveFile, Switch, useAction, useConfirm } from "./ui.tsx";

const DEVICES = { auto: "Automatic", cpu: "CPU", cuda: "NVIDIA GPU" };
const PRECISIONS = { auto: "Automatic", int8: "INT8", int8_float16: "INT8 + FP16", float16: "FP16", float32: "FP32" };
const IDLE = [10, 15, 30, 60, 120];

export function Settings() {
  const { data: config, error, reload } = useApi<Config>("/v1/admin/config");
  const { data: status } = useApi<Status>("/v1/admin/status");
  if (!config) return <Loading error={error} />;
  return (
    <>
      <PageHead title="Settings" />
      <EngineForm key={JSON.stringify(config)} config={config} reload={reload} />
      <Devices />
      {status && (
        <Card title="Network and storage">
          <dl className="facts">
            <dt>Listening on</dt><dd><code>{status.bind_host}:{status.port}</code></dd>
            <dt>Recordings and sessions</dt><dd><code>{status.paths.data_dir}</code></dd>
            <dt>Models</dt><dd><code>{status.paths.models_dir}</code></dd>
            <dt>Configuration</dt><dd><code>{status.paths.config_file}</code></dd>
            <dt>Token</dt><dd><code>{status.paths.token_file}</code></dd>
          </dl>
        </Card>
      )}
      <ThisBrowser />
    </>
  );
}

function EngineForm({ config, reload }: { config: Config; reload: () => Promise<void> }) {
  const [draft, setDraft] = useState({
    engine: config.engine,
    compute_device: config.compute_device,
    compute_type: config.compute_type,
    cpu_threads: config.cpu_threads,
    idle_offload_enabled: config.idle_offload_enabled,
    idle_offload_minutes: config.idle_offload_minutes,
  });
  const { busy, run } = useAction();
  const set = (change: Partial<typeof draft>) => setDraft((current) => ({ ...current, ...change }));
  const options = (choices: Record<string, string>) =>
    Object.entries(choices).map(([value, label]) => <option key={value} value={value}>{label}</option>);
  const engines = [...new Set(["auto", ...config.available_engines, config.engine])];
  return (
    <Card title="Speech engine">
      <form
        onSubmit={(event) => {
          event.preventDefault();
          void run(async () => {
            await api("/v1/admin/config", "PUT", draft);
            await reload();
          }, "Saved.");
        }}
      >
        <div className="form-grid">
          <Field label="Engine" hint="Choosing a model on the Models page sets this for you.">
            <select value={draft.engine} onChange={(event) => set({ engine: event.target.value })}>
              {engines.map((engine) => <option key={engine} value={engine}>{engine === "auto" ? "Automatic" : engine}</option>)}
            </select>
          </Field>
          <Field label="Compute device">
            <select value={draft.compute_device} onChange={(event) => set({ compute_device: event.target.value })}>{options(DEVICES)}</select>
          </Field>
          <Field label="Precision" hint="INT8 is usually fastest on a CPU.">
            <select value={draft.compute_type} onChange={(event) => set({ compute_type: event.target.value })}>{options(PRECISIONS)}</select>
          </Field>
          <Field label="CPU threads" hint="0 lets the gateway decide.">
            <input type="number" min={0} max={256} required value={draft.cpu_threads} onChange={(event) => set({ cpu_threads: event.target.valueAsNumber || 0 })} />
          </Field>
        </div>
        <Switch
          label="Unload the model when idle"
          hint="Frees memory. The next recording waits for the model to load again."
          checked={draft.idle_offload_enabled}
          onChange={(idle_offload_enabled) => set({ idle_offload_enabled })}
        />
        {draft.idle_offload_enabled && (
          <Field label="Unload after">
            <select value={draft.idle_offload_minutes} onChange={(event) => set({ idle_offload_minutes: Number(event.target.value) })}>
              {IDLE.map((minutes) => <option key={minutes} value={minutes}>{minutes} minutes</option>)}
            </select>
          </Field>
        )}
        <div className="row"><button className="primary" disabled={busy}>{busy ? "Saving" : "Save"}</button></div>
      </form>
    </Card>
  );
}

function Devices() {
  const { data, error, reload } = useApi<DeviceToken[]>("/v1/admin/tokens");
  const confirm = useConfirm();
  const [secret, setSecret] = useState<{ id: string; label: string; token: string; qr: string } | null>(null);
  const { busy, run } = useAction();
  const base = (device: DeviceToken) => `/v1/admin/tokens/${encodeURIComponent(device.id)}`;
  return (
    <Card title="Devices">
      <p>Create a device token on Pair &amp; test. Revoking one signs out only that device. A paired device has full access; for other software, create a key on API.</p>
      {error && <p className="notice failed">{error}</p>}
      <ul className="plain">
        {data?.filter((token) => token.kind === "device").map((device) => (
          <li key={device.id}>
            <span>
              {device.label}
              {device.created_at && <small className="line">Added {new Date(device.created_at).toLocaleDateString()}</small>}
            </span>
            {device.revocable && (
              <span className="row">
                <button type="button" disabled={busy} onClick={async () => {
                  if (!await confirm({ title: `Create a new code for ${device.label}?`, detail: "Its current token stops working at once. The device must scan the new code.", action: "Create new code" })) return;
                  void run(async () => {
                    const next = await api<{ id: string; label: string; token: string }>(`${base(device)}/rotate`, "POST");
                    await reload();
                    const svg = await (await request(`/v1/admin/pairing/qr.svg?token_id=${encodeURIComponent(next.id)}`)).text();
                    setSecret({ ...next, qr: `data:image/svg+xml,${encodeURIComponent(svg)}` });
                  });
                }}>New code</button>
                <button type="button" className="quiet" disabled={busy} onClick={async () => {
                  if (await confirm({ title: `Revoke ${device.label}?`, detail: "It stops working at once. To use it again, pair it with a new code.", action: "Revoke" }))
                    void run(async () => { await api(base(device), "DELETE"); await reload(); }, `${device.label} revoked.`);
                }}>Revoke</button>
              </span>
            )}
          </li>
        ))}
      </ul>
      {secret && (
        <Dialog
          title={`Pair ${secret.label} again`}
          onClose={() => setSecret(null)}
          keep
          actions={<button type="button" className="primary" onClick={() => run(() => copyText(secret.token), "Token copied.")}>Copy token</button>}
        >
          <p>Scan this in VocaPhone. The code is shown only now.</p>
          <img className="qr-large" src={secret.qr} alt={`Pairing code for ${secret.label}`} />
        </Dialog>
      )}
    </Card>
  );
}

function ThisBrowser() {
  const { busy, run } = useAction();
  return (
    <Card title="This browser">
      <p>Diagnostics hold setup, hardware and counters for a bug report. They never include a token, a recording or a transcript.</p>
      <div className="row">
        <button type="button" disabled={busy} onClick={() => run(async () => {
          const response = await request("/v1/admin/diagnostics");
          saveFile(await response.blob(), `vocagateway-diagnostics-${new Date().toISOString().slice(0, 19).replaceAll(":", "")}.json`);
        }, "Diagnostics downloaded.")}>Download diagnostics</button>
        <button type="button" className="quiet" onClick={() => { token.clear(); location.reload(); }}>Forget the token</button>
      </div>
    </Card>
  );
}
