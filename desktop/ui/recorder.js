/**
 * Records the microphone as WAV. MediaRecorder would be shorter, but the web
 * view on some Linux systems accepts a format and then returns nothing.
 */
const SAMPLE_RATE = 16000; // What speech models listen at.
const HEADER_BYTES = 44;

function wav(chunks, sampleRate) {
  const dataBytes = chunks.reduce((total, chunk) => total + chunk.byteLength, 0);
  const file = new Uint8Array(HEADER_BYTES + dataBytes);
  const header = new DataView(file.buffer);
  const text = (offset, value) => file.set(new TextEncoder().encode(value), offset);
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
    file.set(new Uint8Array(chunk.buffer), offset);
    offset += chunk.byteLength;
  }
  return file.buffer;
}

async function openMicrophone() {
  if (!navigator.mediaDevices || !window.AudioWorkletNode) {
    throw new Error("Recording is not available on this system.");
  }
  try {
    return await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (error) {
    throw new Error(
      ["NotFoundError", "OverconstrainedError"].includes(error.name)
        ? "No microphone was found."
        : "The microphone could not be used. Check that VocaGateway may use it in your system's privacy settings.",
    );
  }
}

/** Starts recording. `stop()` resolves to the WAV file, `cancel()` drops it. */
export async function record() {
  const stream = await openMicrophone();
  const context = new AudioContext({ sampleRate: SAMPLE_RATE });
  const release = () => {
    stream.getTracks().forEach((track) => track.stop());
    context.close();
  };
  const chunks = [];
  let finished;
  try {
    await context.audioWorklet.addModule("capture-worklet.js");
    const capture = new AudioWorkletNode(context, "capture");
    capture.port.onmessage = ({ data }) => (data ? chunks.push(data) : finished());
    // Connected through to the end, or the web view would not run it. It is silent.
    context.createMediaStreamSource(stream).connect(capture).connect(context.destination);
    await context.resume();
    return {
      stop: async () => {
        await new Promise((resolve) => {
          finished = resolve;
          capture.port.postMessage("stop");
        });
        release();
        const recorded = chunks.some((chunk) => chunk.some((sample) => sample !== 0));
        if (!recorded) throw new Error("The microphone was silent. Check that the right one is chosen and not muted.");
        return wav(chunks, context.sampleRate);
      },
      cancel: release,
    };
  } catch {
    release();
    throw new Error("Recording is not available on this system.");
  }
}
