import assert from "node:assert/strict";
import { test } from "node:test";

import { externalize } from "../scripts/externalize.mjs";
import { diffWords } from "../lib/diff.ts";
import { bytes, clock, duration, engineLabel } from "../lib/format.ts";
import { NO_FILTERS, selectModels } from "../lib/models.ts";
import { isLinuxWebKit, wav } from "../lib/recorder.ts";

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
