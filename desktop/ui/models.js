import { action, confirm, h, keyed } from "./dom.js";
import { cancel, download, library, onLibraryChange, remove, use } from "./library.js";

const FILTERS = { recommended: "Recommended", installed: "Installed", all: "All" };
const MANY_LANGUAGES = 3;

export const size = (bytes) =>
  bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 1e6))} MB`;

function languages(model) {
  const names = model.language_names;
  return names.length > MANY_LANGUAGES ? `${names.length} languages` : names.join(", ") || model.languages;
}

function buttons(model) {
  const button = (label, run, kind) =>
    h("button", { type: "button", class: kind, "aria-label": `${label}: ${model.label}`, onclick: action(run) }, label);
  if (model.state === "downloading") return [button("Cancel", () => cancel(model.id))];
  if (model.state === "not_installed") {
    if (model.runtime_requirement) return [];
    return [button("Download", () => download(model.id), "primary")];
  }
  const uninstall = button("Delete", async () => {
    if (await confirm({ title: `Delete ${model.label}?`, detail: `This frees ${size(model.size_bytes)} on this computer. You can download it again later.`, act: "Delete" })) await remove(model.id);
  });
  if (model.active) return [h("span", { class: "in-use" }, "In use"), uninstall];
  return [button("Use", () => use(model.id), "primary"), uninstall];
}

/** One model with its size, languages and whatever can be done with it. */
export function modelRow(model) {
  const total = model.total_bytes ?? model.size_bytes;
  const arrived = model.downloaded_bytes >= total;
  const progress = arrived ? undefined : (model.progress ?? undefined);
  return h("li", { class: "row" },
    h("div", { class: "grow" },
      h("h3", {}, model.label),
      h("p", {}, model.quality),
      h("p", { class: "facts" },
        h("span", {}, size(model.size_bytes)),
        h("span", { title: model.language_names.join(", ") }, languages(model)),
        h("span", {}, `Speed ${model.speed_rating}/5`),
        h("span", {}, `Accuracy ${model.accuracy_rating}/5`),
        !model.commercial_use && h("span", {}, "Personal use only"),
      ),
      model.state === "downloading" && h("div", { class: "progress" },
        h("progress", { "aria-label": `Downloading ${model.label}`, ...(progress !== undefined && { value: progress }) }),
        h("span", {}, arrived
          ? "Unpacking"
          : model.downloaded_bytes ? `${size(model.downloaded_bytes)} of ${size(total)}` : "Starting"),
      ),
      model.error && h("p", { class: "error" }, model.error),
      model.state === "not_installed" && model.runtime_requirement &&
        h("p", { class: "note" }, `Needs ${model.runtime_requirement}, which is not included in this app.`),
    ),
    h("div", { class: "buttons" }, buttons(model)),
  );
}

function matches(model, filter, words) {
  if (model.retired && model.state !== "installed") return false;
  const text = [model.label, model.family, model.engine, ...model.language_names, ...model.language_codes];
  const haystack = text.join(" ").toLowerCase();
  if (!words.every((word) => haystack.includes(word))) return false;
  if (filter === "installed") return model.state !== "not_installed";
  // A search looks everywhere: "Hindi" should not come up empty here.
  return filter === "all" || words.length > 0 || model.recommended;
}

export function models(root) {
  let filter = "recommended";
  const list = h("ul", { class: "rows" });
  const empty = h("p", { class: "empty" });
  const search = h("input", {
    type: "search", placeholder: "Search by name or language", "aria-label": "Search models", oninput: () => update(),
  });
  const tabs = Object.entries(FILTERS).map(([name, label]) =>
    h("button", { type: "button", onclick: () => { filter = name; update(); } }, label));

  function update() {
    const words = search.value.toLowerCase().split(/\s+/).filter(Boolean);
    const shown = library.models.filter((model) => matches(model, filter, words));
    keyed(list, shown, (model) => model.id, modelRow);
    tabs.forEach((tab, index) => tab.setAttribute("aria-pressed", Object.keys(FILTERS)[index] === filter));
    empty.hidden = !library.loaded || shown.length > 0;
    empty.textContent = words.length ? `No model matches “${search.value}”.` : "No models are installed yet.";
  }

  root.append(
    h("header", {}, h("h1", {}, "Models"), h("p", {}, "Speech models run on this computer. Bigger ones are usually more accurate and slower.")),
    h("div", { class: "toolbar" }, h("div", { class: "segments", role: "group", "aria-label": "Show" }, tabs), search),
    list,
    empty,
  );
  update();
  return onLibraryChange(update);
}
