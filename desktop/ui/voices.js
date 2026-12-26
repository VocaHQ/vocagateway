import { gateway, request, shell } from "./api.js";
import { action, confirm, h, keyed, languageName, notify } from "./dom.js";
import { size } from "./models.js";
import { play } from "./player.js";

const IDLE_MS = 4000;
const DOWNLOADING_MS = 700;
const LONGEST_TEXT = 4096;
const MANY_LANGUAGES = 3;

/** What was typed and chosen, for coming back to this screen. */
const draft = { text: "", model: "", voice: "", language: "auto" };

const path = (id, verb = "") => `/v1/admin/speech/models/${encodeURIComponent(id)}${verb}`;
const byName = (codes) => codes.map((code) => [code, languageName(code)]).sort((a, b) => a[1].localeCompare(b[1]));
const options = (choices) => choices.map(([value, label]) => h("option", { value }, label));

function voiceRow(model, change) {
  const names = byName(model.languages).map(([, name]) => name);
  const button = (label, run, kind) =>
    h("button", { type: "button", class: kind, "aria-label": `${label}: ${model.label}`, onclick: action(run) }, label);
  const total = model.total_bytes ?? model.size_bytes;
  const buttons = {
    downloading: () => button("Cancel", () => change("POST", model.id, "/cancel")),
    not_installed: () => model.runtime_available && button("Download", () => change("POST", model.id, "/download"), "primary"),
    installed: () => button("Delete", async () => {
      if (await confirm({ title: `Delete ${model.label}?`, detail: `Its ${model.voices.length} voices stop working. This frees ${size(model.size_bytes)}, and you can download it again later.`, act: "Delete" })) await change("DELETE", model.id);
    }),
  }[model.state];
  return h("li", { class: "row" },
    h("div", { class: "grow" },
      h("h3", {}, model.label),
      h("p", {}, model.description),
      h("p", { class: "facts" },
        h("span", {}, size(model.size_bytes)),
        h("span", {}, `${model.voices.length} voices`),
        h("span", { title: names.join(", ") }, names.length > MANY_LANGUAGES ? `${names.length} languages` : names.join(", ")),
        h("a", { href: model.license_url, target: "_blank", rel: "noopener noreferrer" }, `${model.license_name} licence`),
      ),
      h("p", { class: "note" }, model.license_notice),
      model.state === "downloading" && h("div", { class: "progress" },
        h("progress", { "aria-label": `Downloading ${model.label}`, ...(model.progress && { value: Math.min(model.progress, 1) }) }),
        h("span", {}, model.downloaded_bytes ? `${size(model.downloaded_bytes)} of ${size(total)}` : "Starting"),
      ),
      model.error && h("p", { class: "error" }, model.error),
      model.runtime_problem && h("p", { class: "note" }, model.runtime_problem),
    ),
    h("div", { class: "buttons" }, model.default && h("span", { class: "in-use" }, "Default"), buttons()),
  );
}

export function voices(root) {
  let gone = false;
  let timer;
  let installed = [];
  let shown = "";
  /** The chosen model's voices, from /v1/audio/voices. */
  let list = null;
  let stopSpeaking = () => {};
  let busy = false;

  const left = h("p", { class: "note" });
  const text = h("textarea", {
    rows: "6", maxlength: String(LONGEST_TEXT), placeholder: "Type or paste text", oninput: () => {
      draft.text = text.value;
      showButtons();
    },
  });
  text.value = draft.text;
  const model = h("select", { onchange: action(async () => {
    Object.assign(draft, { model: model.value, voice: "", language: "auto" });
    await loadVoices();
  }) });
  const voice = h("select", { onchange: () => {
    Object.assign(draft, { voice: voice.value, language: "auto" });
    showLanguages();
    showButtons();
  } });
  const language = h("select", { onchange: () => { draft.language = language.value; } });
  const modelField = h("label", {}, "Voice model", model);
  const languageField = h("label", {}, "Language", language);
  const listen = h("button", { type: "button", class: "primary", onclick: () => run(speakAloud) }, "Listen");
  const stop = h("button", { type: "button", class: "primary", hidden: true, onclick: () => stopSpeaking() }, "Stop");
  const save = h("button", { type: "button", onclick: () => run(saveFile) }, "Save as MP3");
  const makeDefault = h("button", { type: "button", onclick: () => run(chooseDefault) }, "Make default");
  const status = h("span", { class: "note", role: "status" });
  const speaker = h("section", { class: "panel", hidden: true },
    h("label", {}, "Text", text), left,
    h("div", { class: "choices" }, modelField, h("label", {}, "Voice", voice), languageField),
    h("div", { class: "buttons" }, listen, stop, save, makeDefault, status),
  );
  const heading = h("h2", {});
  const rows = h("ul", { class: "rows" });

  /** Runs one thing at a time. Stop stays usable meanwhile. */
  async function run(work) {
    busy = true;
    showButtons();
    try {
      await work();
    } catch (error) {
      notify(error.message ?? String(error));
    } finally {
      busy = false;
      status.textContent = "";
      showButtons();
    }
  }

  const speech = (format, signal) => request("POST", "/v1/audio/speech", {
    signal,
    body: { model: draft.model, voice: voice.value, language: language.value, input: text.value, response_format: format },
  });

  async function speakAloud() {
    // Made before anything is awaited: the web view allows sound only straight after a click.
    const context = new AudioContext();
    const abort = new AbortController();
    stopSpeaking = () => {
      abort.abort();
      if (context.state !== "closed") context.close();
    };
    const hadFocus = document.activeElement === listen;
    listen.hidden = true;
    stop.hidden = false;
    if (hadFocus) stop.focus();
    status.textContent = "Preparing the voice…";
    try {
      const audio = await speech("pcm", abort.signal);
      await play(context, audio, abort.signal, () => { status.textContent = "Speaking"; });
    } catch (error) {
      if (!abort.signal.aborted) throw error;
    } finally {
      stopSpeaking();
      const stopHadFocus = document.activeElement === stop;
      stop.hidden = true;
      listen.hidden = false;
      listen.disabled = false;
      if (stopHadFocus) listen.focus();
    }
  }

  async function saveFile() {
    status.textContent = "Making the file…";
    const file = await (await speech("mp3")).arrayBuffer();
    if (!gone) await shell("save_speech", file);
  }

  async function chooseDefault() {
    const chosen = voice.selectedOptions[0].textContent;
    await gateway("PUT", "/v1/admin/speech/voice", { model: draft.model, voice: voice.value });
    await refresh();
    await loadVoices();
    notify(`${chosen} is now the default voice.`);
  }

  function showButtons() {
    const empty = !text.value.trim() || !list;
    listen.disabled = save.disabled = busy || empty;
    model.disabled = busy;
    const isDefault = installed.some((entry) => entry.id === draft.model && entry.default) && voice.value === list?.default_voice;
    makeDefault.hidden = !list || isDefault;
    makeDefault.disabled = busy;
    left.textContent = text.value.length < LONGEST_TEXT
      ? `${text.value.length} of ${LONGEST_TEXT} characters`
      : `This is the longest text it can speak at once, ${LONGEST_TEXT} characters. Anything after it was left out.`;
  }

  function showLanguages() {
    // Some voices speak only a few of their model's languages.
    const own = list.voices.find((entry) => entry.id === voice.value)?.languages ?? [];
    const codes = own.length ? own : list.languages;
    language.replaceChildren(...options([["auto", "Work it out from the text"], ...byName(codes)]));
    language.value = draft.language;
    languageField.hidden = codes.length < 2;
  }

  async function loadVoices() {
    const wanted = draft.model;
    const loaded = await gateway("GET", `/v1/audio/voices?model=${encodeURIComponent(wanted)}`);
    if (gone || wanted !== draft.model) return;
    list = loaded;
    voice.replaceChildren(...options(list.voices.map((entry) =>
      [entry.id, entry.name.startsWith(entry.id) ? entry.name : `${entry.name} (${entry.id})`])));
    voice.value = draft.voice || list.default_voice;
    showLanguages();
    showButtons();
  }

  async function refresh() {
    clearTimeout(timer);
    let models = [];
    try {
      models = await gateway("GET", "/v1/admin/speech/models");
      if (gone) return;
      installed = models.filter((entry) => entry.state === "installed" && entry.runtime_available);
      speaker.hidden = !installed.length;
      heading.textContent = installed.length ? "Voice models" : "Choose a voice model to start";
      keyed(rows, models, (entry) => entry.id, (entry) => voiceRow(entry, change));
      const now = JSON.stringify(installed.map((entry) => entry.id));
      if (now !== shown) {
        if (!installed.some((entry) => entry.id === draft.model)) {
          const first = installed.find((entry) => entry.default) ?? installed[0];
          Object.assign(draft, { model: first?.id ?? "", voice: "", language: "auto" });
          list = null;
        }
        model.replaceChildren(...options(installed.map((entry) => [entry.id, entry.label])));
        model.value = draft.model;
        modelField.hidden = installed.length < 2;
        if (installed.length) await loadVoices();
        shown = now;
      }
      if (!busy) showButtons();
    } catch {
      // The gateway is restarting or gone. The shell notices, and shows why.
    }
    if (gone) return;
    clearTimeout(timer);
    timer = setTimeout(refresh, models.some((entry) => entry.state === "downloading") ? DOWNLOADING_MS : IDLE_MS);
  }

  async function change(method, id, verb) {
    await gateway(method, path(id, verb));
    await refresh();
  }

  root.append(
    h("header", {}, h("h1", {}, "Voices"), h("p", {}, "Turn text into speech on this computer. The text and the audio are not kept.")),
    speaker, heading, rows,
  );
  refresh();
  return () => {
    gone = true;
    clearTimeout(timer);
    stopSpeaking();
  };
}
