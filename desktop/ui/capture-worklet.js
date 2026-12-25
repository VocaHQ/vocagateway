const CHUNK = 4096;

/** Passes on the first channel as 16-bit samples, a quarter second at a time. */
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.chunk = new Int16Array(CHUNK);
    this.filled = 0;
    // Asked to stop: hand over the rest, then say that was all.
    this.port.onmessage = () => {
      this.port.postMessage(this.chunk.slice(0, this.filled));
      this.port.postMessage(null);
      this.filled = 0;
    };
  }

  process([[samples]]) {
    for (const sample of samples ?? []) {
      this.chunk[this.filled++] = Math.max(-1, Math.min(1, sample)) * 0x7fff;
      if (this.filled === CHUNK) {
        this.port.postMessage(this.chunk);
        this.filled = 0;
      }
    }
    return true;
  }
}

registerProcessor("capture", Capture);
