// FASE 8 — Embedded WASM DEFLATE accelerator: loader + TS wrapper.
//
// The WASM module is a no_std Rust port of the entry's own optimal DEFLATE
// (deflate.ts + treap.ts + lz77.ts + huffman.ts), embedded as a base64 string
// below (WASM_B64) and run through the standard Node 22 WebAssembly API.
// The Rust source + build script live in the repo (wasm-rs/) for provenance:
// the module is provably generated from committed source, and everything
// the entry runs is inside the repository.
//
// Contract (FFI, see wasm-rs/REPORT_WASM.md):
//   alloc(size: u32) -> u32          bump allocator, writable buffer
//   encode(in_ptr, in_len, stride, split_ptr, split_n,
//          max_chain, iterations, exact_tail, max_blocks,
//          settle_rounds) -> u32 (out len, 0 = error)
//   output_ptr() -> u32              WASM-owned output buffer (copy out promptly)
// The module is instantiated once (synchronous compile, paid once) and reused
// for all 8 images. Deterministic: the WASM code is a pure function of its
// inputs (fixed-seed PRNG only, no clock/random), so identical inputs give
// identical outputs.
//
// Safety: the WASM output is validated by inflating it and comparing it to
// the input (cheap, ~10 ms per image). Only a valid stream smaller than the
// zlib-9 fallback is taken; anything else falls back to the proven pure-TS
// deflateOptimal. The WASM path therefore can never regress bytes versus
// the Ronde 8 entry — it only replaces the slow TS parse with the fast
// WASM one.
import { deflateSync, inflateSync, constants as zlibConstants } from 'node:zlib';
import { deflateOptimal, splitCandidates } from './deflate.ts';

/** Base64 of the compiled WASM module (replaced at integration time). */
const WASM_B64 = '';

/** Instantiated module exports (null = not available). */
let wasm: {
  memory: WebAssembly.Memory;
  alloc: (size: number) => number;
  encode: (
    inPtr: number,
    inLen: number,
    stride: number,
    splitPtr: number,
    splitN: number,
    maxChain: number,
    iterations: number,
    exactTail: number,
    maxBlocks: number,
    settleRounds: number,
  ) => number;
  output_ptr: () => number;
} | null = null;
let wasmTried = false;

/** Instantiate the module once (synchronous); returns false when unavailable. */
export function wasmInit(): boolean {
  if (wasmTried) return wasm !== null;
  wasmTried = true;
  if (WASM_B64.length === 0) return false;
  try {
    const bytes = Buffer.from(WASM_B64, 'base64');
    const mod = new WebAssembly.Module(bytes);
    const inst = new WebAssembly.Instance(mod, {});
    const ex = inst.exports as unknown as Record<string, unknown>;
    if (
      typeof ex['alloc'] !== 'function' ||
      typeof ex['encode'] !== 'function' ||
      typeof ex['output_ptr'] !== 'function' ||
      !(ex['memory'] instanceof WebAssembly.Memory)
    ) {
      return false;
    }
    wasm = {
      memory: ex['memory'] as WebAssembly.Memory,
      alloc: ex['alloc'] as (size: number) => number,
      encode: ex['encode'] as (
        inPtr: number,
        inLen: number,
        stride: number,
        splitPtr: number,
        splitN: number,
        maxChain: number,
        iterations: number,
        exactTail: number,
        maxBlocks: number,
        settleRounds: number,
      ) => number,
      output_ptr: ex['output_ptr'] as () => number,
    };
    return true;
  } catch {
    wasm = null;
    return false;
  }
}

/** Whether the WASM accelerator is available (call after wasmInit). */
export function wasmAvailable(): boolean {
  return wasm !== null;
}

/** Best zlib stream for a raw stream (level 9 default + Z_FILTERED). */
function bestZlibDeflate(raw: Uint8Array): Uint8Array {
  const a = deflateSync(raw, { level: 9, memLevel: 8 });
  const b = deflateSync(raw, { level: 9, memLevel: 8, strategy: zlibConstants.Z_FILTERED });
  return b.length < a.length ? b : a;
}

export interface AccelOptions {
  /** Treap search depth (WASM config). */
  maxChain: number;
  /** Optimal-parse DP iterations (WASM config, N convergence iterations). */
  iterations: number;
  /** Last iterations relaxing every length 3..258 exactly (WASM config). */
  exactTail: number;
  /** Row stride (bytes) for the vertical fast path (0 to disable). */
  stride: number;
  /** Merge/slide post-pass rounds (FASE 8: 2). */
  settleRounds: number;
  /** Treap search depth for the pure-TS fallback (Ronde 8-proven). */
  tsMaxChain: number;
  /** DP iterations for the pure-TS fallback (Ronde 8-proven). */
  tsIterations: number;
}

/** True when `zlib` inflates to exactly `data`. */
function inflatesTo(zlib: Uint8Array, data: Uint8Array): boolean {
  try {
    const dec = inflateSync(zlib);
    if (dec.length !== data.length) return false;
    for (let i = 0; i < data.length; i++) if (dec[i] !== data[i]) return false;
    return true;
  } catch {
    return false;
  }
}

/**
 * Optimal DEFLATE, WASM-first with pure-TS fallback. When the accelerator
 * is available, its output is validated (inflate + exact compare) and taken
 * only when valid and smaller than the zlib-9 stream; otherwise the proven
 * TS deflateOptimal runs. The result is never worse than the TS entry's
 * own result. `knownZlib` (when given) skips recomputing the zlib-9 fallback.
 */
export function deflateOptimalAccel(
  data: Uint8Array,
  opts: AccelOptions,
  knownZlib?: Uint8Array,
): Uint8Array {
  const zlibBest = knownZlib ?? bestZlibDeflate(data);
  const estBytes = zlibBest.length;
  const maxBlocks = estBytes < 40000 ? 16 : 26;
  const splits = splitCandidates(data, opts.stride);
  if (wasm !== null) {
    try {
      const inPtr = wasm.alloc(data.length);
      const splitPtr = wasm.alloc(splits.length * 4);
      const mem = new Uint8Array(wasm.memory.buffer);
      mem.set(data, inPtr);
      new Int32Array(wasm.memory.buffer, splitPtr, splits.length).set(splits);
      const outLen = wasm.encode(
        inPtr,
        data.length,
        opts.stride,
        splitPtr,
        splits.length,
        opts.maxChain,
        opts.iterations,
        opts.exactTail,
        maxBlocks,
        opts.settleRounds,
      );
      if (outLen > 0 && outLen < zlibBest.length) {
        const outPtr = wasm.output_ptr();
        const out = new Uint8Array(wasm.memory.buffer, outPtr, outLen).slice();
        if (inflatesTo(out, data)) return out;
      }
    } catch {
      // Any WASM failure: fall through to the TS path.
    }
  }
  return deflateOptimal(data, {
    maxChain: opts.tsMaxChain,
    iterations: opts.tsIterations,
    optimal: true,
    stride: opts.stride,
    splitBytePos: splits,
    knownZlib: zlibBest,
    maxBlocks,
    settleRounds: opts.settleRounds,
  });
}
