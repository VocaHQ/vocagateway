import assert from "node:assert/strict";
import { test } from "node:test";

import { externalize } from "../scripts/externalize.mjs";
import { diffWords } from "../lib/diff.ts";
import { bytes, clock, duration, engineLabel } from "../lib/format.ts";
import { NO_FILTERS, selectModels } from "../lib/models.ts";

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
