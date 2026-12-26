import { h, icon } from "./dom.js";
import { activeModel, library, onLibraryChange, ready, refresh } from "./library.js";
import { logs } from "./logs.js";
import { models } from "./models.js";
import { phones } from "./phones.js";
import { settings } from "./settings.js";
import { transcribe } from "./transcribe.js";
import { voices } from "./voices.js";

const VIEWS = {
  transcribe: ["Transcribe", transcribe, "M12 3a3 3 0 0 0-3 3v5a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3zM5.5 11a6.5 6.5 0 0 0 13 0M12 17.5V21M9 21h6"],
  voices: ["Voices", voices, "M4 9v6h4l5 4V5L8 9zM16 9a4 4 0 0 1 0 6M18.5 6.5a8 8 0 0 1 0 11"],
  models: ["Models", models, "M4 4h16v6H4zM4 14h16v6H4z"],
  phones: ["Phones", phones, "M8 2h8v20H8zM11 18h2"],
  logs: ["Logs", logs, "M5 3h14v18H5zM9 8h6M9 12h6M9 16h3"],
  settings: ["Settings", settings, "M4 6h16M4 12h16M4 18h16M8 3v6M16 9v6M10 15v6"],
};
const nav = document.getElementById("nav");
const view = document.getElementById("view");
const modelStatus = document.getElementById("model");
let leave;

function open() {
  const name = location.hash.slice(1) in VIEWS ? location.hash.slice(1) : "transcribe";
  leave?.();
  view.replaceChildren();
  view.scrollTop = 0;
  nav.querySelectorAll("a").forEach((link) =>
    link.hash === `#${name}` ? link.setAttribute("aria-current", "page") : link.removeAttribute("aria-current"));
  leave = VIEWS[name][1](view);
}

function showModel() {
  const model = activeModel();
  const loading = library.models.find((candidate) => candidate.state === "downloading");
  modelStatus.classList.toggle("ready", ready());
  modelStatus.replaceChildren(
    h("small", {}, ready() ? "Model in use" : loading ? "Downloading" : "No model yet"),
    model?.label ?? (ready() ? library.health.engine : loading?.label ?? "Choose one"),
  );
}

if (window.__TAURI__) {
  nav.append(...Object.entries(VIEWS).map(([name, [label, , path]]) => h("a", { href: `#${name}` }, icon(path), label)));
  onLibraryChange(showModel);
  addEventListener("hashchange", () => {
    open();
    view.focus();
  });
  open();
  refresh();
} else {
  view.append(h("h1", {}, "This page belongs to the desktop app"),
    h("p", {}, "In a browser, use the ", h("a", { href: "/" }, "web interface"), "."));
}
