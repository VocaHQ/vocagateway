import { onShellEvent, shell } from "./api.js";
import { action, h, keyed, notify } from "./dom.js";
import { activeModel, library, onLibraryChange, ready } from "./library.js";
import { modelRow } from "./models.js";
import { record } from "./recorder.js";

const clock = (seconds) => {
  const whole = Math.round(seconds);
  const [hours, minutes] = [Math.floor(whole / 3600), Math.floor(whole / 60) % 60];
  const tail = String(whole % 60).padStart(2, "0");
  return hours ? `${hours}:${String(minutes).padStart(2, "0")}:${tail}` : `${minutes}:${tail}`;
};

async function copy(text) {
  await navigator.clipboard.writeText(text);
  notify("Copied.");
}

function jobCard(job) {
  const busy = job.state === "waiting" || job.state === "working";
  const status = {
    waiting: "Waiting",
    working: job.seconds ? `${clock(job.seconds)} done` : "Listening",
    done: clock(job.seconds),
    failed: job.text ? "Stopped early" : "Failed",
  }[job.state];
  const button = (label, run) =>
    h("button", { type: "button", "aria-label": `${label}: ${job.name}`, onclick: action(run) }, label);
  return h("li", { class: "job" },
    h("div", { class: "job-head" },
      h("h3", {}, job.name),
      h("span", { class: "note" }, status),
      h("div", { class: "buttons" },
        job.text && !busy && button("Copy", () => copy(job.text)),
        job.text && !busy && button("Save", () => shell("save_transcript", { id: job.id })),
        button(busy ? "Cancel" : "Remove", () => shell("remove_job", { id: job.id })),
      ),
    ),
    job.state === "working" &&
      h("progress", { "aria-label": `Transcribing ${job.name}`, ...(job.progress !== null && { value: job.progress }) }),
    job.text && h("p", { class: "transcript", lang: "" }, job.text),
    job.error && h("p", { class: "error" }, job.error),
  );
}

function languageChoices(health) {
  const names = new Intl.DisplayNames([navigator.language, "en"], { type: "language" });
  const choices = health.languages.map((code) => {
    try {
      return [code, names.of(code) ?? code];
    } catch {
      return [code, code];
    }
  });
  choices.sort((a, b) => a[1].localeCompare(b[1]));
  if (!health.requires_explicit_language) choices.unshift(["auto", "Detect automatically"]);
  return choices;
}

export function transcribe(root) {
  let recording = null;
  let ticker;
  let gone = false;

  const time = h("strong", { class: "time" }, "0:00");
  const starter = h("ul", { class: "rows" });
  const setup = h("section", { hidden: true },
    h("h2", {}, "Choose a speech model to start"),
    h("p", {}, "It downloads once, then works without the internet."),
    starter,
    h("p", {}, h("a", { href: "#models" }, "See all models")),
  );
  const idle = h("div", { class: "drop-content" },
    h("p", { class: "lead" }, "Drop audio or video here"),
    h("p", {}, "Any length and any common format. It stays on this computer."),
    h("div", { class: "buttons" },
      h("button", { type: "button", class: "primary", onclick: action(() => shell("choose_files")) }, "Choose files"),
      h("button", { type: "button", onclick: action(start) }, "Record"),
    ),
  );
  const live = h("div", { class: "drop-content", hidden: true },
    h("p", { class: "lead" }, h("span", { class: "recording-dot" }), "Recording ", time),
    h("div", { class: "buttons" },
      h("button", { type: "button", class: "primary", onclick: action(finish) }, "Stop and transcribe"),
      h("button", { type: "button", onclick: discard }, "Discard"),
    ),
  );
  const drop = h("section", { class: "drop", "aria-label": "Add audio" }, idle, live);
  const language = h("select", {
    onchange: () => shell("set_language", { language: language.value }).catch((error) => notify(String(error))),
  });
  const languageField = h("label", { class: "field" }, "Spoken language ", language);
  const work = h("div", { hidden: true }, drop, languageField);
  const list = h("ul", { class: "jobs" });

  async function start() {
    const started = await record();
    if (gone) return started.cancel();
    recording = started;
    const began = Date.now();
    time.textContent = "0:00";
    ticker = setInterval(() => { time.textContent = clock((Date.now() - began) / 1000); }, 500);
    showRecording();
  }

  function showRecording() {
    idle.hidden = Boolean(recording);
    live.hidden = !recording;
    drop.querySelector(".drop-content:not([hidden]) button").focus();
  }

  function endRecording() {
    clearInterval(ticker);
    const ended = recording;
    recording = null;
    return ended;
  }

  async function finish() {
    const now = new Date();
    const name = `Recording ${[now.getHours(), now.getMinutes()].map((part) => String(part).padStart(2, "0")).join(":")}`;
    const bytes = await endRecording().stop().finally(showRecording);
    await shell("add_recording", bytes, { headers: { name } });
  }

  function discard() {
    endRecording().cancel();
    showRecording();
  }

  async function showJobs() {
    const jobs = await shell("jobs");
    keyed(list, jobs.reverse(), (job) => job.id, jobCard);
  }

  let shownLanguages = "";
  function update() {
    const usable = ready();
    setup.hidden = usable;
    work.hidden = !usable;
    if (!usable) {
      keyed(starter, library.models.filter((model) => model.recommended || model.state !== "not_installed"),
        (model) => model.id, modelRow);
      return;
    }
    const model = activeModel();
    languageField.hidden = library.health.languages.length < 2 || Boolean(model?.detects_language_automatically);
    const choices = languageChoices(library.health);
    if (JSON.stringify(choices) === shownLanguages) return;
    shownLanguages = JSON.stringify(choices);
    language.replaceChildren(...choices.map(([code, name]) => h("option", { value: code }, name)));
    shell("app_state").then((state) => {
      const known = choices.some(([code]) => code === state.language);
      language.value = known ? state.language : choices[0][0];
      // The saved language may belong to another model, which this one refuses.
      if (!known) return shell("set_language", { language: language.value });
    });
  }

  root.append(h("header", {}, h("h1", {}, "Transcribe")), setup, work, list);
  showJobs();
  const stopLibrary = onLibraryChange(update);
  const stopEvents = [
    onShellEvent("jobs-changed", showJobs),
    onShellEvent("files-over", (over) => drop.classList.toggle("over", over)),
  ];
  return () => {
    gone = true;
    if (recording) endRecording().cancel();
    stopLibrary();
    stopEvents.forEach(async (stop) => (await stop)());
  };
}
