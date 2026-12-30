class Tap extends AudioWorkletProcessor {
  constructor() { super(); this.b = new Float32Array(1600); this.n = 0; }
  process([input]) {
    if (!input.length) return true;
    for (let i = 0; i < input[0].length; i++) {
      let v = 0; for (const c of input) v += c[i];
      this.b[this.n++] = v / input.length;
      if (this.n === 1600) { this.port.postMessage(this.b.slice()); this.n = 0; }
    }
    return true;
  }
}
registerProcessor("tap", Tap);
