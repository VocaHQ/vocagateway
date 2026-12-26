// Plays raw speech as it arrives, so a long text starts at once.
export const RATE = 24_000;
// Enough for the first chunk to be scheduled before it should sound.
const HEAD_START = 0.05;

/**
 * 16-bit samples as the numbers Web Audio wants. A chunk can end in the middle
 * of a sample; the odd byte is returned to go before the next chunk.
 */
export function samples(chunk: Uint8Array, odd: Uint8Array): { levels: Float32Array<ArrayBuffer>; odd: Uint8Array } {
  const bytes = new Uint8Array(odd.length + chunk.length);
  bytes.set(odd);
  bytes.set(chunk, odd.length);
  const view = new DataView(bytes.buffer);
  const levels = new Float32Array(bytes.length >> 1);
  for (let index = 0; index < levels.length; index++) levels[index] = view.getInt16(index * 2, true) / 32768;
  return { levels, odd: bytes.slice(levels.length * 2) };
}

/** Resolves when the last sound has been heard, or when `signal` stops it. */
export async function play(
  context: AudioContext,
  audio: Response,
  signal: AbortSignal,
  onFirst: () => void,
): Promise<void> {
  if (!audio.body) throw new Error("This browser cannot play speech as it arrives.");
  const reader = audio.body.getReader();
  let odd = new Uint8Array();
  let end = 0;
  let last: Promise<unknown> = Promise.resolve();
  for (;;) {
    const { done, value } = await reader.read();
    if (done || signal.aborted) break;
    const next = samples(value, odd);
    odd = new Uint8Array(next.odd);
    if (!next.levels.length) continue;
    if (!end) onFirst();
    const buffer = context.createBuffer(1, next.levels.length, RATE);
    buffer.copyToChannel(next.levels, 0);
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    end = Math.max(end, context.currentTime + HEAD_START);
    source.start(end);
    end += buffer.duration;
    last = new Promise((resolve) => source.addEventListener("ended", resolve));
  }
  // A closed context never says that its sounds ended.
  await Promise.race([last, new Promise((resolve) => signal.addEventListener("abort", resolve))]);
}
