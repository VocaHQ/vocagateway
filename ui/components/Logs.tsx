"use client";

import { useState } from "react";

import { useApi } from "../lib/api.ts";
import { filterLogs, logText, logTime, type LogFilter } from "../lib/logs.ts";
import type { LogEntry } from "../lib/types.ts";
import { Chip, copyText, Loading, PageHead, saveFile, useAction } from "./ui.tsx";

const FILTERS: [LogFilter, string][] = [["all", "Everything"], ["warning", "Problems"], ["error", "Errors only"]];
const LEVELS = { info: "Info", warning: "Warning", error: "Error" };

export function Logs() {
  const [paused, setPaused] = useState(false);
  const { data, error } = useApi<LogEntry[]>("/v1/admin/logs", paused ? undefined : 3000);
  const [filter, setFilter] = useState<LogFilter>("all");
  const [search, setSearch] = useState("");
  const { run } = useAction();
  if (!data) return <Loading error={error} />;
  const shown = filterLogs(data, filter, search);
  const text = () => logText([...shown].reverse());
  return (
    <>
      <PageHead title="Logs">
        What this gateway did since it started. Never what was said, a token, or the name of a key.
      </PageHead>
      <div className="log-tools">
        <input type="search" aria-label="Search logs" placeholder="Search logs" value={search} onChange={(event) => setSearch(event.target.value)} />
        <div className="chips">
          {FILTERS.map(([name, label]) => <Chip key={name} on={filter === name} onClick={() => setFilter(name)}>{label}</Chip>)}
        </div>
        <div className="row">
          <button type="button" aria-pressed={paused} onClick={() => setPaused(!paused)}>{paused ? "Resume" : "Pause"}</button>
          <button type="button" disabled={!shown.length} onClick={() => run(() => copyText(text()), "Logs copied.")}>Copy</button>
          <button type="button" disabled={!shown.length} onClick={() => saveFile(new Blob([text()], { type: "text/plain" }), "vocagateway-logs.txt")}>Download</button>
        </div>
      </div>
      <section className="card log-card" aria-label="Log entries">
        {shown.length === 0 && (
          <p className="empty">{data.length ? "Nothing here matches." : "Nothing has happened yet. Transcribe or speak something and it shows up here."}</p>
        )}
        <ol className="log">
          {shown.map((entry) => (
            <li key={entry.id} className={entry.level}>
              <time dateTime={entry.time}>{logTime(entry.time)}</time>
              <span className="log-level">{LEVELS[entry.level]}</span>
              <span className="log-area">{entry.area}</span>
              <span className="log-message">
                {entry.message}
                {entry.count > 1 && <span className="tag">{entry.count} times</span>}
              </span>
            </li>
          ))}
        </ol>
      </section>
    </>
  );
}
