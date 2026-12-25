export function bytes(value: number): string {
  if (value >= 1e9) return `${(value / 1e9).toFixed(1)} GB`;
  return `${Math.round(value / 1e6)} MB`;
}

export function duration(milliseconds: number | null | undefined): string {
  if (milliseconds == null) return "–";
  if (milliseconds >= 1000) return `${(milliseconds / 1000).toFixed(2)} s`;
  return `${Math.round(milliseconds)} ms`;
}

export function uptime(seconds: number): string {
  const hours = Math.floor(seconds / 3600);
  if (hours >= 48) return `${Math.floor(hours / 24)} days`;
  if (hours) return `${hours} h ${Math.floor((seconds % 3600) / 60)} min`;
  return seconds >= 60 ? `${Math.floor(seconds / 60)} min` : `${seconds} s`;
}

export function clock(seconds: number): string {
  return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
}

const names = new Intl.DisplayNames(["en"], { type: "language" });

export function languageName(code: string): string {
  if (code === "hinglish_roman") return "Hinglish (Roman)";
  try {
    return names.of(code) ?? code;
  } catch {
    return code;
  }
}

/** "sherpa-onnx:streaming-zipformer-en" reads better without its engine. */
export function engineLabel(name: string): string {
  const separator = name.indexOf(":");
  return separator > 0 ? name.slice(separator + 1) : name;
}
