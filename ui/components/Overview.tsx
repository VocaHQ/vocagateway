"use client";

import { duration, engineLabel, span, times, uptime } from "../lib/format.ts";
import { byModel, successRate, summarise } from "../lib/stats.ts";
import type { Metrics, Status } from "../lib/types.ts";
import { RecentJobs } from "./RecentJobs.tsx";
import type { Go } from "./Shell.tsx";
import { Card, PageHead } from "./ui.tsx";

export function Overview({ status, go }: { status: Status; go: Go }) {
  const { metrics, system, setup, dependencies } = status;
  const ready = status.engine.ready;
  const recent = summarise(metrics.recent_jobs);
  const rate = successRate(metrics.successful_transcriptions, metrics.failed_transcriptions);
  const missing = dependencies.filter((tool) => !tool.available);
  return (
    <>
      <div className="overview-head">
        <PageHead title={ready ? "Ready to transcribe" : "Finish setting up"}>
          {ready
            ? `${engineLabel(status.engine.name)} · up ${uptime(metrics.uptime_seconds)}`
            : "The gateway is running, but it cannot transcribe yet."}
        </PageHead>
        <Workload metrics={metrics} />
      </div>
      {!ready && <Setup setup={setup} go={go} />}

      <div className="tiles">
        <Tile
          label="Speed"
          value={recent.speed == null ? "–" : times(recent.speed)}
          detail={recent.speed == null ? "Measured on your first recording" : `A 10 s recording takes ${duration(10_000 / recent.speed)}`}
        />
        <Tile
          label="Typical wait"
          value={duration(recent.typical)}
          detail={recent.slow == null ? "From upload to text" : `9 in 10 are done within ${duration(recent.slow)}`}
        />
        <Tile
          label="Audio transcribed"
          value={metrics.audio_transcribed_ms ? span(metrics.audio_transcribed_ms) : "–"}
          detail={`${metrics.successful_transcriptions} ${metrics.successful_transcriptions === 1 ? "recording" : "recordings"} since start`}
        />
        <Tile
          label="Success rate"
          value={rate == null ? "–" : `${rate}%`}
          detail={`${metrics.failed_transcriptions} failed · ${metrics.rejected_transcriptions} refused`}
        />
      </div>

      <Card title="Recent recordings">
        <RecentJobs jobs={metrics.recent_jobs} onTest={() => go("pair")} />
      </Card>

      <div className="columns">
        <Models metrics={metrics} go={go} />
        <CleanupCard metrics={metrics} go={go} />
      </div>

      <div className="columns">
        <Card title="This machine">
          <dl className="facts">
            <dt>Processor</dt><dd>{system.chip || system.arch}</dd>
            <dt>Cores</dt><dd>{system.effective_cpus} usable of {system.logical_cpus}</dd>
            <dt>Memory</dt><dd>{system.ram_gb} GB</dd>
            {metrics.peak_memory_mb != null && (
              <><dt>Gateway’s peak</dt><dd>{(metrics.peak_memory_mb / 1024).toFixed(1)} GB</dd></>
            )}
            <dt>Acceleration</dt><dd>{system.accelerators.join(", ") || "CPU"}</dd>
            <dt>System</dt><dd>{system.os}{system.containerized ? " in a container" : ""}</dd>
          </dl>
        </Card>
        <Card
          title="Libraries and tools"
          aside={<small>{dependencies.length - missing.length} of {dependencies.length} found</small>}
        >
          <ul className="found">
            {dependencies.filter((tool) => tool.available).map((tool) => (
              <li key={tool.name}><span className="dot on" aria-hidden="true" />{tool.name}</li>
            ))}
          </ul>
          {missing.length > 0 && (
            <details>
              <summary>{missing.length} not found</summary>
              <ul className="plain">
                {missing.map((tool) => (
                  <li key={tool.name}>
                    <span className="dot" aria-hidden="true" />
                    <span>{tool.name}{tool.install_hint && <small className="line">{tool.install_hint}</small>}</span>
                  </li>
                ))}
              </ul>
            </details>
          )}
        </Card>
      </div>
    </>
  );
}

function Workload({ metrics }: { metrics: Metrics }) {
  const busy = metrics.active_transcriptions;
  return (
    <p className={busy ? "workload busy" : "workload"}>
      <span className="dot on" aria-hidden="true" />
      {busy ? `Transcribing ${busy} of ${metrics.concurrency_limit}` : "Idle"}
      {metrics.queue_depth > 0 && ` · ${metrics.queue_depth} waiting`}
    </p>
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

/** Which model is quickest here, measured on this machine's own recordings. */
function Models({ metrics, go }: { metrics: Metrics; go: Go }) {
  const models = byModel(metrics.recent_jobs);
  const fastest = Math.max(...models.map((model) => model.speed ?? 0));
  return (
    <Card title="Speed by model" aside={<button type="button" className="quiet" onClick={() => go("models")}>All models</button>}>
      {models.length === 0 && <p className="empty">Each model you transcribe with is compared here.</p>}
      <ul className="bars">
        {models.map((model) => (
          <li key={model.engine}>
            <span className="bar-name">{engineLabel(model.engine)}</span>
            <strong>{model.speed == null ? "–" : times(model.speed)}</strong>
            <span className="track" aria-hidden="true">
              <span style={{ transform: `scaleX(${fastest ? (model.speed ?? 0) / fastest : 0})` }} />
            </span>
            <small>{model.count} {model.count === 1 ? "recording" : "recordings"} · usually {duration(model.typical)}</small>
          </li>
        ))}
      </ul>
    </Card>
  );
}

function CleanupCard({ metrics, go }: { metrics: Metrics; go: Go }) {
  const parts = [
    { name: "Corrected", value: metrics.cleanup_applied, series: "series-1" },
    { name: "Nothing to change", value: metrics.cleanup_unchanged, series: "series-3" },
    { name: "Kept the plain transcript", value: metrics.cleanup_fallback, series: "series-2" },
  ];
  const total = parts.reduce((sum, part) => sum + part.value, 0);
  return (
    <Card title="Transcript cleanup" aside={<button type="button" className="quiet" onClick={() => go("cleanup")}>Cleanup settings</button>}>
      {total === 0 ? (
        <p className="empty">No transcript has been through cleanup since the gateway started.</p>
      ) : (
        <>
          <div className="stack" aria-hidden="true">
            {parts.map((part) => part.value > 0 && <span key={part.name} className={part.series} style={{ flexGrow: part.value }} />)}
          </div>
          <dl className="legend">
            {parts.map((part) => (
              <div key={part.name}>
                <dt><i className={part.series} aria-hidden="true" />{part.name}</dt>
                <dd>{part.value} <small>{Math.round((part.value / total) * 100)}%</small></dd>
              </div>
            ))}
          </dl>
        </>
      )}
    </Card>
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
