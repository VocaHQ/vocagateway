"use client";

import { useState, type KeyboardEvent, type PointerEvent } from "react";

import { duration, engineLabel, span, times, uptime } from "../lib/format.ts";
import { niceCeiling, speed, stages } from "../lib/stats.ts";
import type { Job } from "../lib/types.ts";

const SHOWN = 40;
const tick = (value: number) => (value >= 1000 ? `${value / 1000} s` : value ? `${value} ms` : "0");

/** One bar per recording. The panel beside it always describes one of them. */
export function RecentJobs({ jobs, onTest }: { jobs: Job[]; onTest: () => void }) {
  const [chosen, setChosen] = useState<number | null>(null);
  const live = jobs.filter((job) => job.outcome === "live").length;
  const bars = jobs.filter((job) => job.outcome !== "live").slice(-SHOWN);
  if (!bars.length)
    return (
      <div className="row empty">
        <p>{live ? "Only live streams so far. They last as long as you speak, so they are not timed." : "Transcribe something, and how long it took appears here."}</p>
        <button type="button" onClick={onTest}>Test with your voice</button>
      </div>
    );

  // By number rather than position: new recordings shift every bar.
  const failed = bars.filter((bar) => bar.outcome === "failed").length;
  const found = bars.findIndex((job) => job.sequence === chosen);
  const index = found < 0 ? bars.length - 1 : found;
  const job = bars[index]!;
  const top = niceCeiling(Math.max(...bars.map((bar) => bar.total_ms)));

  const point = (event: PointerEvent<HTMLDivElement>) => {
    const slots = [...event.currentTarget.children] as HTMLElement[];
    const nearest = slots.findIndex((slot) => event.clientX <= slot.getBoundingClientRect().right);
    setChosen(bars[nearest < 0 ? bars.length - 1 : nearest]!.sequence);
  };
  const press = (event: KeyboardEvent) => {
    const last = bars.length - 1;
    const next = { ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: last }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    setChosen(bars[Math.min(last, Math.max(0, next))]!.sequence);
  };

  return (
    <>
      <div className="jobs">
        <div className="plot">
          <div className="axis" aria-hidden="true">
            {[top, top / 2, 0].map((value) => <span key={value}>{tick(value)}</span>)}
          </div>
          <div
            className="job-bars"
            tabIndex={0}
            role="group"
            aria-label={`Time taken by the last ${bars.length} recordings. Use the arrow keys to read each one.`}
            onPointerMove={point}
            onPointerDown={point}
            onPointerLeave={(event) => event.pointerType === "mouse" && setChosen(null)}
            onKeyDown={press}
            onBlur={() => setChosen(null)}
          >
            {bars.map((bar) => (
              <div key={bar.sequence} className={bar === job ? "job on" : "job"}>
                <div className="job-stack" style={{ height: `${(bar.total_ms / top) * 100}%` }}>
                  {bar.outcome === "failed" ? (
                    <span className="job-failed" style={{ flexGrow: 1 }} />
                  ) : (
                    stages(bar).toReversed().map((stage) => stage.value > 0 && (
                      <span key={stage.name} className={stage.series} style={{ flexGrow: stage.value }} />
                    ))
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
        <Readout job={job} newest={index === bars.length - 1} />
      </div>
      <details>
        <summary>Show as a table</summary>
        <Table jobs={bars.toReversed()} />
      </details>
      {failed > 0 && <small className="key"><i className="job-failed" aria-hidden="true" />{failed} of these failed.</small>}
      {live > 0 && <small>{live} live {live === 1 ? "stream is" : "streams are"} left out: they last as long as you speak.</small>}
    </>
  );
}

function Readout({ job, newest }: { job: Job; newest: boolean }) {
  const ratio = speed(job);
  return (
    <div className="readout" aria-live="polite">
      <small>{newest ? "Latest" : `${uptime(job.uptime_seconds)} after start`}</small>
      <strong>{duration(job.total_ms)}</strong>
      {job.outcome === "failed" ? (
        <p><i className="job-failed" aria-hidden="true" /> Failed</p>
      ) : (
        <>
          <p>
            {job.audio_duration_ms ? `for ${span(job.audio_duration_ms)} of audio` : "length unknown"}
            {ratio != null && `, ${times(ratio)} real time`}
          </p>
          <dl className="legend">
            {stages(job).map((stage) => (
              <div key={stage.name}>
                <dt><i className={stage.series} aria-hidden="true" />{stage.name}</dt>
                <dd>{duration(stage.value)}</dd>
              </div>
            ))}
          </dl>
          {job.engine && <small className="line">{engineLabel(job.engine)}</small>}
        </>
      )}
    </div>
  );
}

function Table({ jobs }: { jobs: Job[] }) {
  return (
    <div className="table">
      <table>
        <thead>
          <tr><th>After start</th><th>Audio</th><th>Took</th><th>Recognise</th><th>Load</th><th>Convert</th><th>Speed</th><th>Model</th></tr>
        </thead>
        <tbody>
          {jobs.map((job) => {
            const ratio = speed(job);
            return (
              <tr key={job.sequence}>
                <td>{uptime(job.uptime_seconds)}</td>
                <td>{job.audio_duration_ms ? span(job.audio_duration_ms) : "–"}</td>
                <td>{duration(job.total_ms)}</td>
                <td>{duration(job.inference_ms)}</td>
                <td>{duration(job.model_load_ms)}</td>
                <td>{duration(job.normalization_ms)}</td>
                <td>{ratio == null ? "–" : times(ratio)}</td>
                <td>{job.outcome === "failed" ? "Failed" : engineLabel(job.engine ?? "–")}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
