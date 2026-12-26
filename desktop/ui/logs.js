import { gateway, shell } from "./api.js";
import { action, h, keyed, notify } from "./dom.js";

const REFRESH_MS = 3000;
const FILTERS = { all: "Everything", warning: "Problems", error: "Errors only" };
const LEVELS = { info: "Info", warning: "Warning", error: "Error" };

function when(time) {
  const moment = new Date(time);
  const clock = moment.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  if (moment.toDateString() === new Date().toDateString()) return clock;
  return `${moment.toLocaleDateString([], { day: "numeric", month: "short" })}, ${clock}`;
}

const entryRow = (entry) => h("li", { class: `log-entry ${entry.level}` },
  h("time", { datetime: entry.time }, when(entry.time)),
  h("span", { class: "log-level" }, LEVELS[entry.level]),
  h("span", { class: "log-message" }, entry.message, entry.count > 1 && h("span", { class: "tag" }, `${entry.count} times`)),
);

const line = ({ time, level, area, message, count }) =>
  `${time} ${level.toUpperCase()} ${area}: ${message}${count > 1 ? ` (${count} times)` : ""}\n`;

export function logs(root) {
  let entries = null;
  let filter = "all";
  let gone = false;
  let timer;

  const list = h("ol", { class: "rows log" });
  const empty = h("p", { class: "empty", hidden: true });
  const search = h("input", { type: "search", placeholder: "Search logs", "aria-label": "Search logs", oninput: () => update() });
  const tabs = Object.entries(FILTERS).map(([name, label]) =>
    h("button", { type: "button", onclick: () => { filter = name; update(); } }, label));

  /** Newest first. "Problems" includes errors. */
  function shown() {
    const words = search.value.toLowerCase().split(/\s+/).filter(Boolean);
    return entries
      .filter((entry) => filter === "all" || entry.level === "error" || entry.level === filter)
      .filter((entry) => words.every((word) => `${entry.area} ${entry.message}`.toLowerCase().includes(word)))
      .reverse();
  }

  function update() {
    tabs.forEach((tab, index) => tab.setAttribute("aria-pressed", Object.keys(FILTERS)[index] === filter));
    if (!entries) return;
    const visible = shown();
    keyed(list, visible, (entry) => entry.id, entryRow);
    empty.hidden = visible.length > 0;
    empty.textContent = entries.length ? "Nothing here matches." : "Nothing has happened yet. Transcribe or speak something and it shows up here.";
  }

  async function refresh() {
    try {
      entries = await gateway("GET", "/v1/admin/logs");
      if (!gone) update();
    } catch {
      // The gateway is restarting or gone. The shell notices, and shows why.
    }
    if (!gone) timer = setTimeout(refresh, REFRESH_MS);
  }

  root.append(
    h("header", {}, h("h1", {}, "Logs"),
      h("p", {}, "What the gateway did since it started. Never what was said, or your access token.")),
    h("div", { class: "toolbar" }, h("div", { class: "segments", role: "group", "aria-label": "Show" }, tabs), search),
    list,
    empty,
    h("div", { class: "buttons log-buttons" },
      h("button", { type: "button", onclick: action(async () => {
        if (!entries) return;
        await navigator.clipboard.writeText(shown().reverse().map(line).join(""));
        notify("Logs copied.");
      }) }, "Copy"),
      h("button", { type: "button", onclick: action(() => shell("open_logs")) }, "Show the log file")),
  );
  update();
  refresh();
  return () => {
    gone = true;
    clearTimeout(timer);
  };
}
