"use client";

import { useState } from "react";

import { useApi } from "../lib/api.ts";
import { duration, engineLabel, uptime } from "../lib/format.ts";
import type { HistoryPoint, Metrics, Status } from "../lib/types.ts";
import type { Go } from "./Shell.tsx";
import { Card, Loading, PageHead } from "./ui.tsx";

export function Overview({ go }: { go: Go }) {
  const { data, error } = useApi<Status>("/v1/admin/status", 5000);
  if (!data) return <Loading error={error} />;
  const { metrics, system, setup } = data;
  const ready = data.engine.ready;
  return (
    <>
      <PageHead title={ready ? "Ready to transcribe" : "Finish setting up"}>
        {ready
          ? `${engineLabel(data.engine.name)} · up ${uptime(metrics.uptime_seconds)}`
          : "The gateway is running, but it cannot transcribe yet."}
      </PageHead>
      {!ready && <Setup setup={setup} go={go} />}

      <div className="tiles">
        <Tile label="Last transcription" value={duration(metrics.last_latency_ms)} detail={`${duration(metrics.average_latency_ms)} on average`} />
        <Tile
          label="Real-time factor"
          value={metrics.real_time_factor == null ? "–" : `${metrics.real_time_factor.toFixed(2)}×`}
          detail="Under 1 beats real time"
        />
        <Tile
          label="Transcribed"
          value={String(metrics.successful_transcriptions)}
          detail={`${metrics.failed_transcriptions} failed · ${metrics.rejected_transcriptions} refused`}
        />
        <Tile
          label="Working now"
          value={`${metrics.active_transcriptions} of ${metrics.concurrency_limit}`}
          detail={`${metrics.queue_depth} waiting`}
        />
      </div>

      <div className="columns">
        <Card title="Latency">
          <Latency history={metrics.history} />
        </Card>
        <Card title="Where the last one spent its time">
          <Pipeline metrics={metrics} />
        </Card>
      </div>

      <div className="columns">
        <Card title="This machine">
          <dl className="facts">
            <dt>Processor</dt><dd>{system.chip || system.arch}</dd>
            <dt>Cores</dt><dd>{system.effective_cpus} usable of {system.logical_cpus}</dd>
            <dt>Memory</dt><dd>{system.ram_gb} GB</dd>
            <dt>Acceleration</dt><dd>{system.accelerators.join(", ") || "CPU"}</dd>
            <dt>System</dt><dd>{system.os}{system.containerized ? " in a container" : ""}</dd>
          </dl>
        </Card>
        <Card title="Libraries and tools">
          <ul className="plain">
            {data.dependencies.toSorted((a, b) => Number(b.available) - Number(a.available)).map((tool) => (
              <li key={tool.name}>
                <span className={tool.available ? "dot on" : "dot"} aria-hidden="true" />
                <span>
                  {tool.name} <small>{tool.available ? "found" : "not found"}</small>
                  {!tool.available && tool.install_hint && <small className="line">{tool.install_hint}</small>}
                </span>
              </li>
            ))}
          </ul>
        </Card>
      </div>

      {metrics.cleanup_applied + metrics.cleanup_unchanged + metrics.cleanup_fallback > 0 && (
        <Card title="Transcript cleanup since start">
          <dl className="facts">
            <dt>Corrected</dt><dd>{metrics.cleanup_applied}</dd>
            <dt>Nothing to change</dt><dd>{metrics.cleanup_unchanged}</dd>
            <dt>Kept the plain transcript</dt><dd>{metrics.cleanup_fallback}</dd>
            <dt>Last correction</dt><dd>{duration(metrics.cleanup_last_ms)}</dd>
          </dl>
        </Card>
      )}
    </>
  );
}

function Tile(props: { label: string; value: string; detail: string }) {
  return (
    <div className="tile">
      <span>{props.label}</span>
      <strong>{props.value}</strong>
      <small>{props.detail}</small>
    </div>
  );
}

function Setup({ setup, go }: { setup: Status["setup"]; go: Go }) {
  const steps = [
    { done: setup.ffmpeg_available, label: "Install FFmpeg", hint: "It converts recordings for the speech engine." },
    { done: setup.model_installed, label: "Download a speech model", page: "models" },
    { done: setup.engine_ready, label: "Use a model", page: "models" },
  ];
  return (
    <Card title="Steps left">
      <ol className="steps">
        {steps.map((step) => (
          <li key={step.label} className={step.done ? "done" : undefined}>
            <span>
              {step.label}
              {step.done ? <small> Done</small> : step.hint && <small className="line">{step.hint}</small>}
            </span>
            {!step.done && step.page && (
              <button type="button" className="primary" onClick={() => go(step.page)}>Open models</button>
            )}
          </li>
        ))}
      </ol>
    </Card>
  );
}

const WIDTH = 480;
const HEIGHT = 120;

/** The gateway samples every few seconds; samples without new work are left out. */
function Latency({ history }: { history: HistoryPoint[] }) {
  const [active, setActive] = useState<number | null>(null);
  const jobs = history.filter(
    (point, index) =>
      point.last_latency_ms != null &&
      (index === 0 || point.successful_transcriptions > history[index - 1]!.successful_transcriptions),
  );
  if (jobs.length < 2) return <p className="empty">A line appears here as you transcribe over time.</p>;
  const highest = Math.max(...jobs.map((job) => job.last_latency_ms!));
  const x = (index: number) => 6 + (index / (jobs.length - 1)) * (WIDTH - 12);
  const y = (value: number) => HEIGHT - 6 - (value / highest) * (HEIGHT - 16);
  const shown = jobs[active ?? jobs.length - 1]!;
  return (
    <figure className="chart">
      <figcaption>
        <strong>{duration(shown.last_latency_ms)}</strong>
        <small>{active == null ? "most recent" : `${uptime(shown.uptime_seconds)} after start`}</small>
      </figcaption>
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        role="img"
        aria-label={`Transcription latency, ${jobs.length} readings, at most ${duration(highest)}`}
        onPointerLeave={() => setActive(null)}
        onPointerMove={(event) => {
          const box = event.currentTarget.getBoundingClientRect();
          const ratio = (event.clientX - box.left) / box.width;
          setActive(Math.min(jobs.length - 1, Math.max(0, Math.round(ratio * (jobs.length - 1)))));
        }}
      >
        <line className="base" x1="0" x2={WIDTH} y1={HEIGHT - 6} y2={HEIGHT - 6} />
        {active != null && <line className="cross" x1={x(active)} x2={x(active)} y1="0" y2={HEIGHT - 6} />}
        <polyline points={jobs.map((job, index) => `${x(index)},${y(job.last_latency_ms!)}`).join(" ")} />
        <circle cx={x(active ?? jobs.length - 1)} cy={y(shown.last_latency_ms!)} r="5" />
      </svg>
      <small>{jobs.length} readings · highest {duration(highest)}</small>
    </figure>
  );
}

function Pipeline({ metrics }: { metrics: Metrics }) {
  const stages = [
    { name: "Convert audio", value: metrics.normalization_ms ?? 0 },
    { name: "Load model", value: metrics.model_load_ms ?? 0 },
    { name: "Recognise speech", value: metrics.inference_ms ?? 0 },
  ];
  const total = stages.reduce((sum, stage) => sum + stage.value, 0);
  if (!total) return <p className="empty">Transcribe something to see the breakdown.</p>;
  return (
    <figure className="chart">
      <div className="stack" aria-hidden="true">
        {stages.map((stage, index) =>
          stage.value ? <span key={stage.name} className={`series-${index + 1}`} style={{ flexGrow: stage.value }} title={`${stage.name}: ${duration(stage.value)}`} /> : null,
        )}
      </div>
      <dl className="legend">
        {stages.map((stage, index) => (
          <div key={stage.name}>
            <dt><i className={`series-${index + 1}`} aria-hidden="true" />{stage.name}</dt>
            <dd>{duration(stage.value)}</dd>
          </div>
        ))}
      </dl>
    </figure>
  );
}
