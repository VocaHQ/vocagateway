import { createHash } from "node:crypto";

const INLINE_SCRIPT = /<script(?![^>]*\ssrc=)([^>]*)>([\s\S]*?)<\/script>/g;

/**
 * Move every inline script of an exported page into its own file.
 *
 * Next.js inlines its bootstrap data. The gateway's Content-Security-Policy only
 * allows scripts from its own origin, and that policy protects a page holding a
 * bearer token, so the page changes rather than the policy. Plain script tags
 * run in document order, which is the order Next.js relies on.
 */
export function externalize(html, prefix) {
  const files = new Map();
  const page = html.replace(INLINE_SCRIPT, (_, attributes, code) => {
    const name = `inline-${createHash("sha256").update(code).digest("hex").slice(0, 16)}.js`;
    files.set(name, code);
    return `<script${attributes} src="${prefix}/${name}"></script>`;
  });
  return { page, files };
}
