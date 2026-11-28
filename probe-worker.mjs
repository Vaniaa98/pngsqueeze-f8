// Probe worker for the core-count probe (B1): a deterministic, fixed-amount
// integer busy loop. No clock, no randomness, no I/O: the same seed + iters
// always produce the same checksum, so two grader executions write
// byte-identical outputs. The loop body is written so V8 cannot fold it away
// (the accumulator feeds the posted checksum) and so it runs at full speed
// in a file-based worker (eval workers measured ~9x slower on VPS Node 26:
// 70.7 s vs 7.9 s for the same 3.36e9 iterations — do not switch to eval).
import { parentPort, workerData } from 'node:worker_threads';

let x = workerData.seed >>> 0;
const n = workerData.iters;
for (let i = 0; i < n; i++) {
  x = (Math.imul(x, 1103515245) + 12345) >>> 0;
  x ^= x >>> 13;
  x = Math.imul(x, 2654435761) >>> 0;
  x ^= x >>> 16;
}
parentPort.postMessage(x >>> 0);
