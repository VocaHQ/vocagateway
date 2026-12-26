import type { Job } from "./types.ts";

/** The value that `share` of the readings do not exceed (nearest rank). */
export function percentile(values: number[], share: number): number | null {
  if (!values.length) return null;
  const sorted = values.toSorted((a, b) => a - b);
  return sorted[Math.max(0, Math.ceil(share * sorted.length) - 1)]!;
}

/** Seconds of audio handled per second of work, or null when it was not measured. */
export function speed(job: Job): number | null {
  return job.audio_duration_ms && job.total_ms ? job.audio_duration_ms / job.total_ms : null;
}

export type Summary = {
  count: number;
  typical: number | null;
  slow: number | null;
  speed: number | null;
};

/**
 * Live streams are left out: one lasts as long as its speaker, so its length
 * says nothing about how fast the gateway is. So are failures.
 */
export function summarise(jobs: Job[]): Summary {
  const measured = jobs.filter((job) => job.outcome === "completed");
  const totals = measured.map((job) => job.total_ms);
  return {
    count: measured.length,
    typical: percentile(totals, 0.5),
    slow: percentile(totals, 0.9),
    speed: percentile(measured.map(speed).filter((value) => value != null), 0.5),
  };
}

/** One summary per model, the fastest first. */
export function byModel(jobs: Job[]): (Summary & { engine: string })[] {
  const groups = new Map<string, Job[]>();
  for (const job of jobs)
    if (job.outcome === "completed" && job.engine)
      groups.set(job.engine, [...(groups.get(job.engine) ?? []), job]);
  return [...groups]
    .map(([engine, own]) => ({ engine, ...summarise(own) }))
    .sort((a, b) => (b.speed ?? 0) - (a.speed ?? 0));
}

/** The share that succeeded, rounded down so that one failure never reads as 100. */
export function successRate(succeeded: number, failed: number): number | null {
  const all = succeeded + failed;
  return all ? Math.floor((succeeded / all) * 100) : null;
}

/** The top of an axis: the smallest 1, 2 or 5 times a power of ten that fits. */
export function niceCeiling(value: number): number {
  const unit = 10 ** Math.floor(Math.log10(Math.max(1, value)));
  return [1, 2, 5, 10].find((step) => step * unit >= value)! * unit;
}

export type Stage = { name: string; value: number; series: string };

export function stages(job: Job): Stage[] {
  const known = [
    { name: "Recognise speech", value: job.inference_ms ?? 0, series: "series-1" },
    { name: "Load model", value: job.model_load_ms ?? 0, series: "series-2" },
    { name: "Convert audio", value: job.normalization_ms ?? 0, series: "series-3" },
  ];
  const rest = job.total_ms - known.reduce((sum, stage) => sum + stage.value, 0);
  return [...known, { name: "Other steps", value: Math.max(0, rest), series: "series-rest" }];
}
