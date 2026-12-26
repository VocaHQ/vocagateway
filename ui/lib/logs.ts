import type { LogEntry } from "./types.ts";

export type LogFilter = "all" | "warning" | "error";

/** The entries to show, newest first. "warning" includes errors. */
export function filterLogs(entries: LogEntry[], filter: LogFilter, search: string): LogEntry[] {
  const words = search.toLowerCase().split(/\s+/).filter(Boolean);
  return entries
    .filter((entry) => filter === "all" || entry.level === "error" || entry.level === filter)
    .filter((entry) => {
      const text = `${entry.area} ${entry.message}`.toLowerCase();
      return words.every((word) => text.includes(word));
    })
    .reverse();
}

/** One line per entry, oldest first, as a log file has them. */
export function logText(entries: LogEntry[]): string {
  return entries
    .map(({ time, level, area, message, count }) =>
      `${time} ${level.toUpperCase()} ${area}: ${message}${count > 1 ? ` (${count} times)` : ""}\n`)
    .join("");
}

/** The time today, with the date in front on any other day. */
export function logTime(time: string, now = new Date()): string {
  const moment = new Date(time);
  const clock = moment.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  if (moment.toDateString() === now.toDateString()) return clock;
  return `${moment.toLocaleDateString([], { day: "numeric", month: "short" })}, ${clock}`;
}
