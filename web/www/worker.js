// Full search off the main thread: it can take seconds. The page sends the compiled module once,
// then {seq, level, pos, budget} per position, and terminates this worker when a newer position comes.
let ex, ready, level;

onmessage = ({ data }) => {
  if (data.module) {
    ready = WebAssembly.instantiate(data.module).then((inst) => (ex = inst.exports));
    return;
  }
  ready.then(() => {
    if (data.level !== level) {
      const b = new TextEncoder().encode(data.level), p = ex.alloc(b.length);
      new Uint8Array(ex.memory.buffer, p, b.length).set(b);
      ex.load(p, b.length);
      level = data.level;
    }
    ex.set_pos(...data.pos);
    const t = performance.now();
    const lost = ex.search_lost(data.budget);
    postMessage({ seq: data.seq, lost, states: ex.searched(), ms: performance.now() - t });
  });
};
