// Runs only during an explicitly started microphone recording.
class JSTPCMRecorder extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.limit = options.processorOptions.maxSamples;
    this.count = 0;
    this.buffer = new Float32Array(2048);
    this.used = 0;
    this.finished = false;
    this.port.onmessage = e => {
      if (e.data === "stop") this.finish();
    };
  }
  flush() {
    if (!this.used) return;
    const samples = this.buffer.slice(0, this.used);
    this.port.postMessage({type:"samples", samples}, [samples.buffer]);
    this.used = 0;
  }
  finish() {
    if (this.finished) return;
    this.finished = true;
    this.flush();
    this.port.postMessage({type:"done"});
  }
  process(inputs, outputs) {
    // Never monitor the microphone through the speakers.
    for (const output of outputs) for (const channel of output) channel.fill(0);
    if (this.finished) return false;
    const channels = inputs[0];
    if (!channels || !channels.length) return true;
    const length = channels[0].length;
    for (let i=0; i<length && this.count<this.limit; i++) {
      let sum=0;
      for (const c of channels) sum += c[i] || 0;
      this.buffer[this.used++] = sum / channels.length;
      this.count++;
      if (this.used===this.buffer.length) this.flush();
    }
    if (this.count>=this.limit) this.finish();
    return !this.finished;
  }
}
registerProcessor("jst-pcm-recorder", JSTPCMRecorder);
