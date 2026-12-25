// Copies the static export to app/webui/dist, where the gateway serves it.
import { cp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { externalize } from "./externalize.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const target = process.env.VOCAGATEWAY_UI_DIST ?? join(root, "..", "app", "webui", "dist");
const INLINE = "_next/static/inline";

const { page, files } = externalize(
  await readFile(join(root, "out", "index.html"), "utf8"),
  `/assets/dist/${INLINE}`,
);

await rm(target, { recursive: true, force: true });
await mkdir(join(target, INLINE), { recursive: true });
await cp(join(root, "out", "_next"), join(target, "_next"), { recursive: true });
for (const [name, code] of files) await writeFile(join(target, INLINE, name), code);
await writeFile(join(target, "index.html"), page);
console.log(`Published ${files.size} bootstrap scripts and the app to ${target}`);
