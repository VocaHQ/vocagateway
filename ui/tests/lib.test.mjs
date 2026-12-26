import { readFile } from "node:fs/promises";
import assert from "node:assert/strict";
import { test } from "node:test";

import { externalize } from "../scripts/externalize.mjs";
import { diffWords } from "../lib/diff.ts";
import { bytes, clock, duration, engineLabel, span, times } from "../lib/format.ts";
import { NO_FILTERS, selectModels } from "../lib/models.ts";
import { byModel, niceCeiling, percentile, speed, stages, successRate, summarise } from "../lib/stats.ts";
import { example, isLocal, LANGUAGES, speechExample } from "../lib/examples.ts";
import { samples } from "../lib/player.ts";
import { isLinuxWebKit, wav } from "../lib/recorder.ts";
import { filterLogs, logText } from "../lib/logs.ts";

const model = (id, extra = {}) => ({
  id, label: id, engine: "sherpa-onnx", family: "F", vendor: null, quality: "", size_bytes: 1,
  language_names: [], language_codes: [], state: "not_installed", active: false,
  recommended: false, retired: false, supports_streaming: false, speed_rating: 0,
  accuracy_rating: 0, ...extra,
});
const ids = (models, filters = {}) =>
  selectModels(models, { ...NO_FILTERS, ...filters }).map((entry) => entry.id);

test("no inline script survives, and order and external scripts are kept", () => {
  const { page, files } = externalize(
    '<script src="/a.js" async=""></script><script id="x">one()</script><script>two("$&")</script>',
    "/inline",
  );
  assert.doesNotMatch(page, /<script[^>]*>[^<]/i);
  assert.match(page, /^<script src="\/a\.js" async=""><\/script><script id="x" src="\/inline\//);
  assert.deepEqual([...files.values()], ["one()", 'two("$&")']);
});

test("the model in use comes first, then downloaded, then suggested", () => {
  const models = [
    model("other"), model("suggested", { recommended: true }),
    model("installed", { state: "installed" }), model("active", { state: "installed", active: true }),
  ];
  assert.deepEqual(ids(models), ["active", "installed", "suggested", "other"]);
});

test("a language filter keeps models whose languages are unknown", () => {
  const models = [
    model("hindi", { language_codes: ["hi"] }), model("french", { language_codes: ["fr"] }),
    model("custom"),
  ];
  assert.deepEqual(ids(models, { language: "hi" }), ["hindi", "custom"]);
});

test("search needs every word, and a retired model shows only when downloaded", () => {
  const models = [
    model("Parakeet Ultra", { vendor: "Moondream" }), model("Parakeet", { vendor: "NVIDIA" }),
    model("old", { retired: true }), model("old kept", { retired: true, state: "installed" }),
  ];
  assert.deepEqual(ids(models, { search: "parakeet nvidia" }), ["Parakeet"]);
  assert.deepEqual(ids(models, { search: "old" }), ["old kept"]);
});

test("the comparison marks only the words that differ", () => {
  const { before, after } = diffWords("i cant go", "I can't go");
  assert.deepEqual(before.map((piece) => piece.changed), [true, true, false]);
  assert.deepEqual(after.map((piece) => piece.changed), [true, true, false]);
});

test("numbers read naturally", () => {
  assert.equal(bytes(1_400_000_000), "1.4 GB");
  assert.equal(duration(null), "–");
  assert.equal(duration(1234), "1.23 s");
  assert.equal(clock(65.4), "1:05");
  assert.equal(engineLabel("sherpa-onnx:tiny"), "tiny");
});

test("only WebKit on Linux records WAV", () => {
  const webkit = "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15";
  assert.equal(isLinuxWebKit(`Mozilla/5.0 (X11; Linux aarch64) ${webkit}`), true);
  assert.equal(isLinuxWebKit(`Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) ${webkit}`), false);
  for (const chrome of ["X11; Linux x86_64", "Linux; Android 10; K"]) {
    const agent = `Mozilla/5.0 (${chrome}) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36`;
    assert.equal(isLinuxWebKit(agent), false);
  }
  assert.equal(isLinuxWebKit("Mozilla/5.0 (X11; Linux x86_64; rv:140.0) Gecko/20100101 Firefox/140.0"), false);
});

test("a WAV holds every sample after a header that describes it", () => {
  const file = new DataView(wav([Int16Array.of(1, -2), Int16Array.of(3)], 16_000));
  const text = (offset) => String.fromCharCode(...new Uint8Array(file.buffer, offset, 4));
  assert.deepEqual([text(0), text(8), text(36)], ["RIFF", "WAVE", "data"]);
  assert.equal(file.byteLength, 50);
  assert.equal(file.getUint32(4, true), 42);
  assert.equal(file.getUint32(24, true), 16_000);
  assert.equal(file.getUint32(40, true), 6);
  assert.deepEqual([44, 46, 48].map((offset) => file.getInt16(offset, true)), [1, -2, 3]);
});

const job = (sequence, change = {}) => ({
  sequence, uptime_seconds: sequence, outcome: "completed", total_ms: 1000, normalization_ms: 100,
  model_load_ms: 0, inference_ms: 800, audio_duration_ms: 5000, engine: "a:one", ...change,
});

test("live streams and failures do not change the speed", () => {
  const jobs = [
    job(1),
    job(2, { outcome: "live", total_ms: 60_000, audio_duration_ms: null }),
    job(3, { outcome: "failed", total_ms: 9000, audio_duration_ms: null }),
  ];
  assert.deepEqual(summarise(jobs), { count: 1, typical: 1000, slow: 1000, speed: 5 });
  assert.deepEqual(summarise([]), { count: 0, typical: null, slow: null, speed: null });
});

test("a percentile is one of the readings", () => {
  const values = [10, 1, 2, 3, 4, 5, 6, 7, 8, 9];
  assert.equal(percentile(values, 0.5), 5);
  assert.equal(percentile(values, 0.9), 9);
  assert.equal(percentile([7], 0.5), 7);
});

test("models are compared fastest first", () => {
  const rows = byModel([job(1), job(2, { engine: "b:two", total_ms: 500 }), job(3)]);
  assert.deepEqual(rows.map((row) => [row.engine, row.count, row.speed]), [["b:two", 1, 10], ["a:one", 2, 5]]);
});

test("the stages of a recording add up to the time it took", () => {
  assert.equal(stages(job(1)).reduce((sum, stage) => sum + stage.value, 0), 1000);
  assert.equal(stages(job(1)).at(-1).value, 100);
  assert.equal(speed(job(1, { audio_duration_ms: 0 })), null);
});

test("one failure never reads as a perfect record", () => {
  assert.equal(successRate(999, 1), 99);
  assert.equal(successRate(5, 0), 100);
  assert.equal(successRate(0, 0), null);
});

test("an axis ends on a round number", () => {
  assert.deepEqual([1, 180, 1000, 1001, 5200].map(niceCeiling), [1, 200, 1000, 2000, 10000]);
  assert.equal(span(724_000), "12 min 4 s");
  assert.equal(times(12.4), "12×");
});

test("every API example is in the documentation", async () => {
  const docs = await readFile(new URL("../../docs/api.md", import.meta.url), "utf8");
  for (const write of [example, speechExample])
    for (const language of LANGUAGES)
      assert.ok(docs.includes(write(language, "http://127.0.0.1:8765")), `${write.name} ${language}`);
});

test("an address that only works on this machine is recognised", () => {
  assert.deepEqual(["localhost", "127.0.0.1", "[::1]", "192.168.1.20", "gateway.example.com"].map(isLocal), [true, true, true, false, false]);
});

test("a sample split between two chunks is put back together", () => {
  const bytes = new Uint8Array(new Int16Array([16384, -32768, 8192]).buffer);
  const first = samples(bytes.slice(0, 3), new Uint8Array());
  const second = samples(bytes.slice(3), first.odd);
  assert.deepEqual([...first.levels, ...second.levels], [0.5, -1, 0.25]);
  assert.equal(second.odd.length, 0);
});

test("logs are filtered, newest first, and written as lines", () => {
  const entry = (id, level, message, count = 1) => ({ id, time: "2026-12-26T10:00:00Z", level, area: "models", message, count });
  const entries = [entry(1, "info", "Downloaded A."), entry(2, "warning", "Dropped."), entry(3, "error", "Failed.", 4)];
  assert.deepEqual(filterLogs(entries, "all", "").map(({ id }) => id), [3, 2, 1]);
  assert.deepEqual(filterLogs(entries, "warning", "").map(({ id }) => id), [3, 2]);
  assert.deepEqual(filterLogs(entries, "error", "").map(({ id }) => id), [3]);
  assert.deepEqual(filterLogs(entries, "all", "MODELS down").map(({ id }) => id), [1]);
  assert.equal(logText(entries.slice(2)), "2026-12-26T10:00:00Z ERROR models: Failed. (4 times)\n");
});
