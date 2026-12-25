import type { CleanupOutcome } from "./types.ts";

// What a reason means for the person reading it, and what to do about it.
const ADVICE: Record<string, string> = {
  unsupported_language:
    "Cleanup needs to know the language. Pick one instead of “Detect language”, or set a default on the Cleanup page.",
  model_unavailable: "No cleanup model is loaded. Download one on the Cleanup page.",
  model_loading: "The cleanup model is still loading. Try again in a moment.",
  busy: "Another correction was running. The transcript is fine, just not corrected.",
  timeout: "The correction ran out of time. Raise the time limit or load the model first.",
  input_too_long: "The transcript is too long to correct.",
  unsafe_edit:
    "The model changed a number, a name or a negation, so its answer was discarded and the plain transcript kept.",
  invalid_output: "The model gave an unusable answer, so the plain transcript was kept.",
  context_too_small: "The cleanup server’s context is too small. Restart it with a larger --ctx-size.",
  raw_style: "The Raw style is never corrected.",
  empty_input: "There was nothing to correct.",
  runtime_error: "The cleanup runtime failed. The Cleanup page shows why.",
};

export function describeCleanup(outcome: CleanupOutcome | null, edits: number): string {
  if (!outcome) return "";
  if (outcome.status === "applied") return edits === 1 ? "1 word changed." : `${edits} words changed.`;
  if (outcome.status === "unchanged") return "Nothing needed changing.";
  if (outcome.status === "disabled") return "Cleanup is off.";
  return ADVICE[outcome.reason ?? ""] ?? "Cleanup did not run.";
}
