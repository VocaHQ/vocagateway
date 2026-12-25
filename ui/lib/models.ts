import type { Model } from "./types.ts";

export type Filters = {
  search: string;
  engine: string;
  language: string;
  installed: boolean;
  recommended: boolean;
  streaming: boolean;
  sort: "suggested" | "speed" | "accuracy" | "size";
};

export const NO_FILTERS: Filters = {
  search: "",
  engine: "",
  language: "",
  installed: false,
  recommended: false,
  streaming: false,
  sort: "suggested",
};

const rank = (model: Model) =>
  model.active ? 0 : model.state === "downloading" ? 1 : model.state === "installed" ? 2
    : model.recommended ? 3 : 4;

const ORDER: Record<Filters["sort"], (a: Model, b: Model) => number> = {
  suggested: () => 0,
  speed: (a, b) => b.speed_rating - a.speed_rating || a.size_bytes - b.size_bytes,
  accuracy: (a, b) => b.accuracy_rating - a.accuracy_rating || b.speed_rating - a.speed_rating,
  size: (a, b) => a.size_bytes - b.size_bytes,
};

export function selectModels(models: Model[], filters: Filters): Model[] {
  const words = filters.search.toLowerCase().split(/\s+/).filter(Boolean);
  const matches = (model: Model) => {
    if (model.retired && model.state === "not_installed") return false;
    if (filters.engine && model.engine !== filters.engine) return false;
    if (filters.installed && model.state !== "installed") return false;
    if (filters.recommended && !model.recommended) return false;
    if (filters.streaming && !model.supports_streaming) return false;
    // No codes means the gateway does not know, so the model stays visible.
    if (
      filters.language &&
      model.language_codes.length > 0 &&
      !model.language_codes.includes(filters.language)
    )
      return false;
    if (!words.length) return true;
    const text = [model.label, model.family, model.vendor ?? "", model.engine, model.quality, ...model.language_names]
      .join(" ")
      .toLowerCase();
    return words.every((word) => text.includes(word));
  };
  const byChoice = ORDER[filters.sort];
  return models
    .filter(matches)
    .sort((a, b) => (filters.sort === "suggested" ? rank(a) - rank(b) : byChoice(a, b)));
}
