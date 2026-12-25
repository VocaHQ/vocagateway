// MediaRecorder, or plain WAV where that comes back empty.

const TYPES = ["audio/mp4", "audio/webm;codecs=opus", "audio/webm", "audio/ogg"];
const SAMPLE_RATE = 16_000; // What speech models listen at.
const HEADER_BYTES = 44;

export type Recording = { stop: () => void };

/**
 * WebKit on Linux, which the desktop app runs in there. Its MediaRecorder accepts
 * a format and can then return nothing.
 */
export const isLinuxWebKit = (agent: string) =>
  /Linux/.test(agent) && /AppleWebKit/.test(agent) && !/Chrome|Chromium|Android/.test(agent);

export function wav(chunks: Int16Array[], sampleRate: number): ArrayBuffer {
  const dataBytes = chunks.reduce((total, chunk) => total + chunk.byteLength, 0);
  const file = new Uint8Array(HEADER_BYTES + dataBytes);
  const header = new DataView(file.buffer);
  const text = (offset: number, value: string) => file.set(new TextEncoder().encode(value), offset);
  text(0, "RIFF");
  header.setUint32(4, HEADER_BYTES - 8 + dataBytes, true);
  text(8, "WAVEfmt ");
  header.setUint32(16, 16, true);
  header.setUint16(20, 1, true); // PCM
  header.setUint16(22, 1, true); // mono
  header.setUint32(24, sampleRate, true);
  header.setUint32(28, sampleRate * 2, true);
  header.setUint16(32, 2, true);
  header.setUint16(34, 16, true);
  text(36, "data");
  header.setUint32(40, dataBytes, true);
  let offset = HEADER_BYTES;
  for (const chunk of chunks) {
    file.set(new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength), offset);
    offset += chunk.byteLength;
  }
  return file.buffer;
}

/** Records `stream` until `stop()`, then releases it and hands over the clip. */
export async function record(stream: MediaStream, done: (clip: Blob) => void): Promise<Recording> {
  const release = () => stream.getTracks().forEach((track) => track.stop());
  try {
    return await (isLinuxWebKit(navigator.userAgent) ? recordWav : recordCompressed)(stream, (clip) => {
      release();
      done(clip);
    });
  } catch (problem) {
    release();
    throw problem;
  }
}

function recordCompressed(stream: MediaStream, done: (clip: Blob) => void): Recording {
  const type = TYPES.find((candidate) => MediaRecorder.isTypeSupported(candidate));
  if (!type) throw new Error("No recording format in common.");
  const chunks: Blob[] = [];
  const recorder = new MediaRecorder(stream, { mimeType: type });
  recorder.ondataavailable = (event) => chunks.push(event.data);
  recorder.onstop = () => done(new Blob(chunks, { type: type.split(";")[0]! }));
  recorder.start();
  return { stop: () => { if (recorder.state === "recording") recorder.stop(); } };
}

async function recordWav(stream: MediaStream, done: (clip: Blob) => void): Promise<Recording> {
  const context = new AudioContext({ sampleRate: SAMPLE_RATE });
  try {
    await context.audioWorklet.addModule(new URL("./capture-worklet.js", import.meta.url));
    const capture = new AudioWorkletNode(context, "capture");
    const chunks: Int16Array[] = [];
    capture.port.onmessage = ({ data }: MessageEvent<Int16Array | null>) => {
      if (data) {
        chunks.push(data);
        return;
      }
      void context.close();
      done(new Blob([wav(chunks, context.sampleRate)], { type: "audio/wav" }));
    };
    // Connected through to the end, or the web view would not run it. It is silent.
    context.createMediaStreamSource(stream).connect(capture).connect(context.destination);
    await context.resume();
    let stopping = false;
    return {
      stop: () => {
        if (stopping) return;
        stopping = true;
        capture.port.postMessage("stop");
      },
    };
  } catch (problem) {
    void context.close();
    throw problem;
  }
}
