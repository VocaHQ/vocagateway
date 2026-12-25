export type Piece = { text: string; changed: boolean };

// The table is quadratic. A dictation is short; past this, show plain text.
const TOKEN_LIMIT = 400;

const tokens = (text: string) => text.match(/\S+\s*/g) ?? [];

/** Word-level comparison: which words of each text the other does not have. */
export function diffWords(before: string, after: string): { before: Piece[]; after: Piece[] } {
  const a = tokens(before);
  const b = tokens(after);
  if (a.length > TOKEN_LIMIT || b.length > TOKEN_LIMIT) {
    return {
      before: [{ text: before, changed: false }],
      after: [{ text: after, changed: false }],
    };
  }
  const same = (i: number, j: number) => a[i]!.trim() === b[j]!.trim();
  const width = b.length + 1;
  const table = new Uint32Array((a.length + 1) * width);
  const at = (i: number, j: number) => table[i * width + j]!;
  for (let i = a.length - 1; i >= 0; i -= 1) {
    for (let j = b.length - 1; j >= 0; j -= 1) {
      table[i * width + j] = same(i, j)
        ? at(i + 1, j + 1) + 1
        : Math.max(at(i + 1, j), at(i, j + 1));
    }
  }
  const left = a.map((text) => ({ text, changed: true }));
  const right = b.map((text) => ({ text, changed: true }));
  let i = 0;
  let j = 0;
  while (i < a.length && j < b.length) {
    if (same(i, j)) {
      left[i]!.changed = false;
      right[j]!.changed = false;
      i += 1;
      j += 1;
    } else if (at(i + 1, j) >= at(i, j + 1)) i += 1;
    else j += 1;
  }
  return { before: left, after: right };
}
