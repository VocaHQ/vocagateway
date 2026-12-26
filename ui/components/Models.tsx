"use client";

import { useDeferredValue, useEffect, useMemo, useState } from "react";

import { api, useApi } from "../lib/api.ts";
import { bytes, languageName } from "../lib/format.ts";
import { NO_FILTERS, selectModels, type Filters } from "../lib/models.ts";
import type { Model } from "../lib/types.ts";
import { Card, Chip, Dialog, Field, Loading, PageHead, Progress, useAction, useConfirm } from "./ui.tsx";

const path = (model: Model, action = "") =>
  `/v1/admin/models/${encodeURIComponent(model.id)}${action}`;

export function Models() {
  const [downloading, setDownloading] = useState(false);
  const { data, error, reload } = useApi<Model[]>("/v1/admin/models", downloading ? 1000 : 10_000);
  const [filters, setFilters] = useState(NO_FILTERS);
  const [open, setOpen] = useState<string | null>(null);
  const applied = useDeferredValue(filters);
  const shown = useMemo(() => selectModels(data ?? [], applied), [data, applied]);
  const engines = useMemo(() => [...new Set(data?.map((model) => model.engine))].sort(), [data]);
  const languages = useMemo(
    () =>
      [...new Set(data?.flatMap((model) => model.language_codes))]
        .map((code) => [code, languageName(code)] as const)
        .sort((a, b) => a[1].localeCompare(b[1])),
    [data],
  );
  const active = data?.some((model) => model.state === "downloading") ?? false;
  useEffect(() => setDownloading(active), [active]);

  if (!data) return <Loading error={error} />;
  const set = (change: Partial<Filters>) => setFilters((current) => ({ ...current, ...change }));
  const detail = data.find((model) => model.id === open);
  const filtering = JSON.stringify(filters) !== JSON.stringify(NO_FILTERS);
  const guessing = shown.filter((model) => model.detects_language_automatically).length;

  return (
    <>
      <PageHead title="Speech models">
        Download a model, then use it. Everything runs on this machine.
      </PageHead>
      <div className="filters">
        <input
          type="search"
          aria-label="Search models"
          placeholder="Search by name, maker or language"
          value={filters.search}
          onChange={(event) => set({ search: event.target.value })}
        />
        <select aria-label="Language" value={filters.language} onChange={(event) => set({ language: event.target.value })}>
          <option value="">Any language</option>
          {languages.map(([code, name]) => <option key={code} value={code}>{name}</option>)}
        </select>
        <select aria-label="Engine" value={filters.engine} onChange={(event) => set({ engine: event.target.value })}>
          <option value="">Any engine</option>
          {engines.map((engine) => <option key={engine}>{engine}</option>)}
        </select>
        <select aria-label="Sort" value={filters.sort} onChange={(event) => set({ sort: event.target.value as Filters["sort"] })}>
          <option value="suggested">Suggested first</option>
          <option value="speed">Fastest first</option>
          <option value="accuracy">Most accurate first</option>
          <option value="size">Smallest first</option>
        </select>
        <div className="chips">
          <Chip on={filters.recommended} onClick={() => set({ recommended: !filters.recommended })}>Suggested for this machine</Chip>
          <Chip on={filters.installed} onClick={() => set({ installed: !filters.installed })}>Downloaded</Chip>
          <Chip on={filters.streaming} onClick={() => set({ streaming: !filters.streaming })}>Live results</Chip>
          {filtering && <button type="button" className="quiet" onClick={() => setFilters(NO_FILTERS)}>Clear</button>}
        </div>
      </div>
      <p className="count" aria-live="polite">{shown.length} models</p>
      {applied.language && guessing > 0 && guessing < shown.length && (
        <p className="notice warn">
          Models marked “detects language” choose the language themselves and often get short phrases
          wrong. For {languageName(applied.language)}, prefer one of the others.
        </p>
      )}
      {shown.length === 0 && <p className="empty">No model matches. Try fewer filters.</p>}
      <ul className="models">
        {shown.map((model) => (
          <ModelRow key={model.id} model={model} reload={reload} onOpen={() => setOpen(model.id)} />
        ))}
      </ul>
      <CustomModel reload={reload} />
      {detail && (
        <Dialog title={detail.label} onClose={() => setOpen(null)}>
          <Details model={detail} />
        </Dialog>
      )}
    </>
  );
}

function Rating({ label, value }: { label: string; value: number }) {
  if (!value) return null;
  return (
    <span className="rating" role="img" aria-label={`${label}: ${value} of 5`}>
      <small>{label}</small>
      {[1, 2, 3, 4, 5].map((step) => <i key={step} className={step <= value ? "on" : undefined} />)}
    </span>
  );
}

function ModelRow(props: { model: Model; reload: () => Promise<void>; onOpen: () => void }) {
  const { model, reload } = props;
  const { busy, run } = useAction();
  const confirm = useConfirm();
  const act = (action: () => Promise<unknown>, done?: string) =>
    run(async () => {
      await action();
      await reload();
    }, done);
  return (
    <li className={model.active ? "model active" : "model"}>
      <div className="model-main">
        <button type="button" className="model-name" onClick={props.onOpen}>{model.label}</button>
        <p>
          {model.vendor && `${model.vendor} · `}
          {bytes(model.size_bytes)} · {model.engine} · {model.languages}
        </p>
        <div className="tags">
          {model.active && <span className="tag good">In use{model.offloaded ? ", unloaded while idle" : ""}</span>}
          {model.recommended && <span className="tag">Suggested</span>}
          {model.supports_streaming && <span className="tag">Live results</span>}
          {model.detects_language_automatically && <span className="tag">Detects language</span>}
          {!model.commercial_use && <span className="tag warn">Personal use only</span>}
          {model.retired && <span className="tag warn">Retired</span>}
        </div>
        {model.runtime_requirement && (
          <small className="line">Needs {model.runtime_requirement}. {model.runtime_hint}</small>
        )}
        {model.error && <small className="line failed">{model.error}</small>}
      </div>
      <div className="ratings">
        <Rating label="Speed" value={model.speed_rating} />
        <Rating label="Accuracy" value={model.accuracy_rating} />
      </div>
      <div className="model-actions">
        {model.state === "downloading" && (
          <>
            <Progress transfer={model} />
            <button type="button" disabled={busy} onClick={() => act(() => api(path(model, "/cancel"), "POST"))}>Cancel</button>
          </>
        )}
        {model.state === "not_installed" && (
          <button type="button" disabled={busy} onClick={() => act(() => api(path(model, "/download"), "POST"))}>Download</button>
        )}
        {model.state === "installed" && !model.active && (
          <button type="button" className="primary" disabled={busy} onClick={() => act(() => api(path(model, "/select"), "POST"), `Now using ${model.label}.`)}>
            {busy ? "Loading" : "Use"}
          </button>
        )}
        {model.state === "installed" && (
          <button
            type="button"
            className="quiet"
            disabled={busy}
            onClick={async () => {
              if (await confirm({ title: `Delete ${model.label}?`, detail: `This frees ${bytes(model.size_bytes)} on this machine. You can download it again later.`, action: "Delete" }))
                void act(() => api(path(model), "DELETE"), `${model.label} deleted.`);
            }}
          >
            Delete
          </button>
        )}
      </div>
    </li>
  );
}

function Details({ model }: { model: Model }) {
  return (
    <>
      <p>{model.description}</p>
      {model.retirement_reason && <p className="notice warn">{model.retirement_reason}</p>}
      <dl className="facts">
        <dt>Family</dt><dd>{model.family}{model.vendor && `, by ${model.vendor}`}</dd>
        <dt>Best at</dt><dd>{model.quality}</dd>
        <dt>Licence</dt><dd>{model.license_name}</dd>
        <dt>Languages</dt><dd>{model.language_names.join(", ") || model.languages}</dd>
        {model.source_url && (
          <><dt>Source</dt><dd><a href={model.source_url} target="_blank" rel="noopener noreferrer">{new URL(model.source_url).host}</a></dd></>
        )}
      </dl>
      <small>Speed and accuracy are the catalog’s relative ratings, not measurements. Test a model on Pair &amp; test to measure it here.</small>
    </>
  );
}

function CustomModel({ reload }: { reload: () => Promise<void> }) {
  const { busy, run } = useAction();
  return (
    <Card title="Use your own model">
      <form
        className="inline-form"
        action={(form) =>
          run(async () => {
            await api("/v1/admin/models/custom", "POST", {
              url: String(form.get("url")).trim(),
              sha256: String(form.get("sha256")).trim() || null,
            });
            await reload();
          }, "Download started.")
        }
      >
        <Field label="Link to a whisper.cpp model file">
          <input name="url" type="url" required minLength={12} placeholder="https://huggingface.co/…/ggml-model.bin" />
        </Field>
        <Field label="SHA-256 (optional)" hint="When given, the file is rejected unless it matches.">
          <input name="sha256" spellCheck={false} />
        </Field>
        <button disabled={busy}>Download</button>
      </form>
    </Card>
  );
}
