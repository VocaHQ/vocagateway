/** The gateway's models and which one is in use, kept current for every screen. */
import { gateway } from "./api.js";
import { notify } from "./dom.js";

const IDLE_MS = 4000;
const DOWNLOADING_MS = 700;

export const library = { loaded: false, models: [], health: null };
const listeners = new Set();
/** Downloads started here. The first model to arrive is put to use by itself. */
const started = new Set();
let timer;

export const ready = () => Boolean(library.health?.engine_ready);
export const activeModel = () => (ready() ? library.models.find((model) => model.active) : undefined);

export function onLibraryChange(listener) {
  listeners.add(listener);
  if (library.loaded) listener();
  return () => listeners.delete(listener);
}

export async function refresh() {
  clearTimeout(timer);
  try {
    [library.models, library.health] = await Promise.all([
      gateway("GET", "/v1/admin/models"),
      gateway("GET", "/health"),
    ]);
    library.loaded = true;
    await useFirstArrival();
    listeners.forEach((listener) => listener());
  } catch {
    // The gateway is restarting or gone. The shell notices, and shows why.
  }
  const downloading = library.models.some((model) => model.state === "downloading");
  clearTimeout(timer);
  timer = setTimeout(refresh, downloading ? DOWNLOADING_MS : IDLE_MS);
}

async function useFirstArrival() {
  for (const id of started) {
    const model = library.models.find((candidate) => candidate.id === id);
    if (model?.state === "downloading") continue;
    started.delete(id);
    if (model?.state === "installed" && !ready()) {
      await gateway("POST", path(id, "select")).catch((error) => notify(error.message));
      [library.models, library.health] = await Promise.all([
        gateway("GET", "/v1/admin/models"),
        gateway("GET", "/health"),
      ]);
    }
  }
}

const path = (id, verb) => `/v1/admin/models/${encodeURIComponent(id)}${verb ? `/${verb}` : ""}`;

async function change(method, id, verb) {
  await gateway(method, path(id, verb));
  await refresh();
}

export async function download(id) {
  await gateway("POST", path(id, "download"));
  started.add(id);
  await refresh();
}

export const cancel = (id) => change("POST", id, "cancel");
export const use = (id) => change("POST", id, "select");
export const remove = (id) => change("DELETE", id);
