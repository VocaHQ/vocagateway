import { h } from "./dom.js";
import { activeModel, library, onLibraryChange, ready, refresh } from "./library.js";
import { models } from "./models.js";
import { phones } from "./phones.js";
import { settings } from "./settings.js";
import { transcribe } from "./transcribe.js";
import { voices } from "./voices.js";

const VIEWS = {
  transcribe: ["Transcribe", transcribe],
  voices: ["Voices", voices],
  models: ["Models", models],
  phones: ["Phones", phones],
  settings: ["Settings", settings],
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
  nav.append(...Object.entries(VIEWS).map(([name, [label]]) => h("a", { href: `#${name}` }, label)));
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
