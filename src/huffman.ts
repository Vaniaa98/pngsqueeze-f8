// Length-limited Huffman coding (exact Package-Merge) + DEFLATE dynamic-block
// headers (DP-optimal RLE) + bit writer. Pure TypeScript, zero dependencies,
// fully deterministic.
//
// Huffman lengths come from the exact Package-Merge algorithm (Larmore &
// Hirschberg): it builds the length-limited optimal prefix code directly, so
// no overflow repair or fallback is ever needed. A dynamic header's code
// lengths are RLE-encoded by a shortest-path DP over the length sequence
// (raw symbol / repeat-16 / zero-17 / zero-18), re-run a few times with the
// code-length-code lengths from the previous round as the cost model, so the
// header itself is (near-)optimal. Counts can first be RLE-smoothed
// (Zopfli-style: average counts inside runs of similar values so the code
// lengths form long constant runs, which the header RLE then compresses).
// Codes are canonical (RFC 1951 §3.2.2).

export const MAX_BITS = 15;

import { DIST_SYM_EXTRA, LEN_SYM_EXTRA } from './lz77.ts';

/** Growing LSB-first bit writer over a Uint8Array. */
export class BitWriter {
  buf: Uint8Array;
  pos: number;
  bitbuf: number;
  bitcnt: number;
  constructor(capacity: number) {
    this.buf = new Uint8Array(capacity);
    this.pos = 0;
    this.bitbuf = 0;
    this.bitcnt = 0;
  }
  ensure(n: number): void {
    if (this.pos + n + 8 > this.buf.length) {
      const nb = new Uint8Array(Math.max(this.buf.length * 2, this.pos + n + 1024));
      nb.set(this.buf.subarray(0, this.pos));
      this.buf = nb;
    }
  }
  writeBits(value: number, len: number): void {
    this.bitbuf |= (value & ((1 << len) - 1)) << this.bitcnt;
    this.bitcnt += len;
    while (this.bitcnt >= 8) {
      this.ensure(1);
      this.buf[this.pos++] = this.bitbuf & 0xff;
      this.bitbuf >>>= 8;
      this.bitcnt -= 8;
    }
  }
  /** Write `len` bits of `value` in reverse order (Huffman codes are emitted MSB-first). */
  writeCode(code: number, len: number): void {
    let rev = 0;
    for (let i = 0; i < len; i++) rev = (rev << 1) | ((code >> i) & 1);
    this.writeBits(rev, len);
  }
  alignByte(): void {
    if (this.bitcnt > 0) {
      this.ensure(1);
      this.buf[this.pos++] = this.bitbuf & 0xff;
      this.bitbuf = 0;
      this.bitcnt = 0;
    }
  }
  bytes(): Uint8Array {
    this.alignByte();
    return this.buf.subarray(0, this.pos);
  }
}

/**
 * Optimal length-limited code lengths for `freqs` (zeros allowed), capped at
 * `maxLen` bits. Exact Package-Merge: sort the active symbols by count, then
 * build `maxLen` levels; level 0 is the leaves, each higher level packages
 * adjacent pairs of the level below (smallest first) and merges those
 * packages with the leaves. The code length of a symbol is the number of
 * times it is selected when the smallest 2m-2 items of the top level are
 * expanded back down to leaves. Returns a Uint8Array of lengths (0 for
 * unused symbols). A single active symbol gets length 1; no active symbols
 * yields a single dummy length-1 code on symbol 0 (DEFLATE requires at
 * least one code in the distance alphabet).
 *
 * Scratch workspace is preallocated once (module level) and reused, so no
 * per-call allocation: the function is pure and deterministic, and the
 * workspace is only ever written before it is read within a call.
 */
const PM_MAX_M = 288;
const PM_MAX_BITS = 15;
// A level holds at most ~2m items (leaves + packages), converging to 2m;
// packages per level at most m. Size for the worst case m = PM_MAX_M.
const PM_LEVEL_CAP = 2 * PM_MAX_M;
const pmIds = new Int32Array(PM_MAX_BITS * PM_LEVEL_CAP);
const pmW = new Float64Array(PM_MAX_BITS * PM_LEVEL_CAP);
const pmPkgW = new Float64Array(PM_MAX_BITS * PM_MAX_M);
const pmPkgL = new Int32Array(PM_MAX_BITS * PM_MAX_M);
const pmPkgR = new Int32Array(PM_MAX_BITS * PM_MAX_M);
const pmNeed = new Int32Array(PM_LEVEL_CAP);
const pmNextNeed = new Int32Array(PM_LEVEL_CAP);
const pmLeafW = new Float64Array(PM_MAX_M);
const pmLeafCount = new Uint8Array(PM_MAX_M);
const pmSyms = new Int32Array(PM_MAX_M);
const pmLevelLen = new Int32Array(PM_MAX_BITS);
const pmLevelPkg = new Int32Array(PM_MAX_BITS);

export function huffmanLengths(freqs: Uint32Array | Int32Array, maxLen: number): Uint8Array {
  const n = freqs.length;
  const lens = new Uint8Array(n);
  let m = 0;
  for (let i = 0; i < n; i++) if (freqs[i] > 0) pmSyms[m++] = i;
  if (m === 0) {
    lens[0] = 1;
    return lens;
  }
  if (m === 1) {
    lens[pmSyms[0]] = 1;
    return lens;
  }
  if (m === 2) {
    lens[pmSyms[0]] = 1;
    lens[pmSyms[1]] = 1;
    return lens;
  }
  // Sort the active symbols by (count, symbol). Insertion sort is fine for
  // m <= 288 and keeps the workspace deterministic; use a copy + sort on a
  // small JS array for clarity (m is small).
  const syms: number[] = [];
  for (let i = 0; i < m; i++) syms.push(pmSyms[i]);
  syms.sort((a, b) => freqs[a] - freqs[b] || a - b);
  for (let i = 0; i < m; i++) {
    pmSyms[i] = syms[i];
    pmLeafW[i] = freqs[syms[i]];
  }
  // Level 0: the leaves.
  const base0 = 0;
  for (let i = 0; i < m; i++) {
    pmIds[base0 + i] = i;
    pmW[base0 + i] = pmLeafW[i];
  }
  pmLevelLen[0] = m;
  pmLevelPkg[0] = 0;
  for (let l = 1; l < maxLen; l++) {
    const prevBase = (l - 1) * PM_LEVEL_CAP;
    const prevLen = pmLevelLen[l - 1];
    const numPkg = prevLen >> 1;
    const pkgBase = l * PM_MAX_M;
    for (let k = 0; k < numPkg; k++) {
      const a = k * 2;
      const b = a + 1;
      pmPkgL[pkgBase + k] = a;
      pmPkgR[pkgBase + k] = b;
      pmPkgW[pkgBase + k] = pmW[prevBase + a] + pmW[prevBase + b];
    }
    pmLevelPkg[l] = numPkg;
    // Merge sorted leaves with sorted packages into this level.
    const curBase = l * PM_LEVEL_CAP;
    let i = 0;
    let j = 0;
    let o = 0;
    while (i < m && j < numPkg) {
      if (pmLeafW[i] <= pmPkgW[pkgBase + j]) {
        pmIds[curBase + o] = i;
        pmW[curBase + o] = pmLeafW[i];
        i++;
      } else {
        pmIds[curBase + o] = -(j + 1);
        pmW[curBase + o] = pmPkgW[pkgBase + j];
        j++;
      }
      o++;
    }
    while (i < m) {
      pmIds[curBase + o] = i;
      pmW[curBase + o] = pmLeafW[i];
      i++;
      o++;
    }
    while (j < numPkg) {
      pmIds[curBase + o] = -(j + 1);
      pmW[curBase + o] = pmPkgW[pkgBase + j];
      j++;
      o++;
    }
    pmLevelLen[l] = o;
  }
  // Take the smallest 2m-2 items of the top level and expand them down to
  // leaves, counting how many times each leaf is selected: that count is
  // its code length.
  for (let i = 0; i < m; i++) pmLeafCount[i] = 0;
  const take = 2 * m - 2;
  const topBase = (maxLen - 1) * PM_LEVEL_CAP;
  const topLen = pmLevelLen[maxLen - 1];
  let need = pmNeed;
  let nextNeed = pmNextNeed;
  need.fill(0, 0, topLen);
  for (let i = 0; i < take && i < topLen; i++) need[i] = 1;
  let needLen = topLen;
  for (let l = maxLen - 1; l >= 0; l--) {
    const base = l * PM_LEVEL_CAP;
    const pkgBase = l * PM_MAX_M;
    const prevLen = l > 0 ? pmLevelLen[l - 1] : 0;
    nextNeed.fill(0, 0, prevLen);
    for (let i = 0; i < needLen; i++) {
      const mult = need[i];
      if (mult === 0) continue;
      const id = pmIds[base + i];
      if (id >= 0) {
        pmLeafCount[id] += mult;
      } else {
        const p = -id - 1;
        nextNeed[pmPkgL[pkgBase + p]] += mult;
        nextNeed[pmPkgR[pkgBase + p]] += mult;
      }
    }
    if (l > 0) {
      const tmp = need;
      need = nextNeed;
      nextNeed = tmp;
      needLen = prevLen;
    }
  }
  for (let i = 0; i < m; i++) lens[pmSyms[i]] = pmLeafCount[i];
  return lens;
}

/**
 * Zopfli-style RLE count smoothing: average the frequencies inside runs of
 * similar values so the resulting code lengths form long constant runs,
 * which the dynamic header's RLE then encodes cheaply. Runs already long
 * enough to RLE well (5+ zeros, 7+ equal non-zeros) are left alone; shorter
 * groups of similar counts (same zero/non-zero status, |diff| < 4) are
 * replaced by their rounded mean. Returns a new array; the input is kept.
 * `length` is the number of counts to consider (trailing zeros trimmed).
 */
export function optimizeCountsForRle(counts: Uint32Array | Int32Array, length: number): Uint32Array {
  const out = Uint32Array.from(counts);
  let n = length;
  while (n > 0 && out[n - 1] === 0) n--;
  if (n === 0) return out;
  const goodForRle = new Uint8Array(n);
  let symbol = out[0];
  let stride = 0;
  for (let i = 0; i <= n; i++) {
    if (i === n || out[i] !== symbol) {
      if ((symbol === 0 && stride >= 5) || (symbol !== 0 && stride >= 7)) {
        for (let k = i - stride; k < i; k++) goodForRle[k] = 1;
      }
      stride = 1;
      if (i < n) symbol = out[i];
    } else {
      stride++;
    }
  }
  stride = 0;
  let limit = out[0];
  let sum = 0;
  for (let i = 0; i <= n; i++) {
    if (
      i === n ||
      goodForRle[i] !== 0 ||
      (out[i] === 0 && limit !== 0) ||
      (out[i] !== 0 && limit === 0) ||
      Math.abs(out[i] - limit) >= 4
    ) {
      if (stride >= 4 || (stride >= 3 && sum === 0)) {
        let count = Math.floor((sum + stride / 2) / stride);
        if (count < 1) count = 1;
        if (sum === 0) count = 0;
        for (let k = i - stride; k < i; k++) out[k] = count;
      }
      stride = 0;
      sum = 0;
      if (i < n - 3) {
        limit = Math.floor((out[i] + out[i + 1] + out[i + 2] + out[i + 3] + 2) / 4);
      } else if (i < n) {
        limit = out[i];
      } else {
        limit = 0;
      }
    }
    if (i < n) {
      stride++;
      sum += out[i];
      if (stride >= 4) limit = Math.floor((sum + stride / 2) / stride);
    }
  }
  return out;
}

/**
 * Laplace +1 smoothing on used symbols (a symbol seen once counts twice;
 * a symbol seen 1000 times barely moves). Unused symbols stay 0.
 * Deterministic. `out` receives the smoothed frequencies.
 */
export function smoothCounts(freqs: Uint32Array, out: Uint32Array): void {
  for (let i = 0; i < freqs.length; i++) {
    const f = freqs[i];
    out[i] = f > 0 ? f + 1 : 0;
  }
}

/** Canonical Huffman codes from lengths: {codes, lens}. codes[s] is the code value (MSB-first). */
export function canonicalCodes(lens: Uint8Array): { codes: Uint32Array; lens: Uint8Array } {
  const n = lens.length;
  const codes = new Uint32Array(n);
  const blCount = new Int32Array(MAX_BITS + 1);
  for (let i = 0; i < n; i++) if (lens[i] > 0) blCount[lens[i]]++;
  const nextCode = new Int32Array(MAX_BITS + 1);
  let code = 0;
  for (let bits = 1; bits <= MAX_BITS; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  for (let s = 0; s < n; s++) {
    const l = lens[s];
    if (l > 0) codes[s] = nextCode[l]++;
  }
  return { codes, lens };
}

/** Order the code-length-code lengths are transmitted in (RFC 1951 §3.2.7). */
export const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

export interface DynamicTreePlan {
  hlit: number;
  hdist: number;
  hclen: number;
  clLengths: Uint8Array;
  rleSyms: Uint8Array;
  rleExtra: Uint8Array;
  rleCount: number;
  headerBits: number;
}

/**
 * DP-optimal RLE encoding of a dynamic header's code-length sequence.
 * The sequence is litLens[0..hlit) followed by distLens[0..hdist). A
 * shortest-path DP over the sequence picks, at each position, the cheapest
 * of: emit the raw length; repeat the previous length 3-6 times (code 16,
 * +2 extra bits); repeat zeros 3-10 times (code 17, +3) or 11-138 times
 * (code 18, +7). The DP is re-run `dpIters` times; after each round the
 * symbol costs are replaced by the code-length-code lengths just built, so
 * the cost model converges on the real header cost. The best (smallest
 * exact header bits) plan across rounds wins. Deterministic.
 */
export function planDynamicHeader(
  litLens: Uint8Array,
  distLens: Uint8Array,
  dpIters = 3,
): DynamicTreePlan {
  let hlit = 286;
  while (hlit > 257 && litLens[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLens[hdist - 1] === 0) hdist--;
  const totalLen = hlit + hdist;
  const seq = new Uint8Array(totalLen);
  for (let i = 0; i < hlit; i++) seq[i] = litLens[i];
  for (let i = 0; i < hdist; i++) seq[hlit + i] = distLens[i];
  // Initial code-length-code symbol costs (heuristic before the first exact tree).
  const clCost = new Float64Array(19);
  for (let i = 0; i < 16; i++) clCost[i] = 4.0;
  clCost[16] = 3.5;
  clCost[17] = 3.5;
  clCost[18] = 3.5;
  let bestPlan: DynamicTreePlan | null = null;
  const dp = new Float64Array(totalLen + 1);
  const prevPos = new Int16Array(totalLen + 1);
  const stepSym = new Uint8Array(totalLen + 1);
  const stepExtra = new Uint8Array(totalLen + 1);
  const clCounts = new Int32Array(19);
  for (let iter = 0; iter < dpIters; iter++) {
    dp.fill(1e30);
    dp[0] = 0;
    for (let i = 0; i < totalLen; i++) {
      const base = dp[i];
      if (base >= 1e29) continue;
      const v = seq[i];
      // Option 1: emit the raw length.
      const cRaw = base + clCost[v];
      if (cRaw < dp[i + 1]) {
        dp[i + 1] = cRaw;
        prevPos[i + 1] = i;
        stepSym[i + 1] = v;
        stepExtra[i + 1] = 0;
      }
      // Option 2: repeat the previous length 3..6 times (code 16).
      if (i > 0 && v === seq[i - 1]) {
        const maxRep = Math.min(6, totalLen - i);
        let run = 0;
        while (run < maxRep && seq[i + run] === v) run++;
        for (let r = 3; r <= run; r++) {
          const c16 = base + clCost[16] + 2;
          if (c16 < dp[i + r]) {
            dp[i + r] = c16;
            prevPos[i + r] = i;
            stepSym[i + r] = 16;
            stepExtra[i + r] = r - 3;
          }
        }
      }
      // Option 3: zeros, 3..10 times (code 17) or 11..138 times (code 18).
      if (v === 0) {
        const maxZ = Math.min(138, totalLen - i);
        let run = 0;
        while (run < maxZ && seq[i + run] === 0) run++;
        const max17 = run < 10 ? run : 10;
        for (let r = 3; r <= max17; r++) {
          const c17 = base + clCost[17] + 3;
          if (c17 < dp[i + r]) {
            dp[i + r] = c17;
            prevPos[i + r] = i;
            stepSym[i + r] = 17;
            stepExtra[i + r] = r - 3;
          }
        }
        for (let r = 11; r <= run; r++) {
          const c18 = base + clCost[18] + 7;
          if (c18 < dp[i + r]) {
            dp[i + r] = c18;
            prevPos[i + r] = i;
            stepSym[i + r] = 18;
            stepExtra[i + r] = r - 11;
          }
        }
      }
    }
    // Backtrack the RLE tokens.
    const revSyms: number[] = [];
    const revExtra: number[] = [];
    let cur = totalLen;
    while (cur > 0) {
      revSyms.push(stepSym[cur]);
      revExtra.push(stepExtra[cur]);
      cur = prevPos[cur];
    }
    const rleCount = revSyms.length;
    const rleSyms = new Uint8Array(rleCount);
    const rleExtra = new Uint8Array(rleCount);
    clCounts.fill(0);
    for (let k = 0; k < rleCount; k++) {
      const s = revSyms[rleCount - 1 - k];
      rleSyms[k] = s;
      rleExtra[k] = revExtra[rleCount - 1 - k];
      clCounts[s]++;
    }
    const clLengths = huffmanLengths(clCounts, 7);
    let hclen = 19;
    while (hclen > 4 && clLengths[CL_ORDER[hclen - 1]] === 0) hclen--;
    // Exact header bits: 5 (HLIT) + 5 (HDIST) + 4 (HCLEN) + 3*hclen + RLE tokens.
    let bits = 14 + 3 * hclen;
    for (let s = 0; s < 19; s++) {
      const c = clCounts[s];
      if (c > 0) {
        bits += c * clLengths[s];
        if (s === 16) bits += c * 2;
        else if (s === 17) bits += c * 3;
        else if (s === 18) bits += c * 7;
      }
    }
    if (bestPlan === null || bits < bestPlan.headerBits) {
      bestPlan = { hlit, hdist, hclen, clLengths, rleSyms, rleExtra, rleCount, headerBits: bits };
    }
    // Next round's costs: the exact code-length-code lengths just built
    // (unused symbols cost 7.5, so the DP can drop rare symbols).
    for (let s = 0; s < 19; s++) {
      clCost[s] = clLengths[s] > 0 ? clLengths[s] : 7.5;
    }
  }
  return bestPlan as DynamicTreePlan;
}

/** Exact data bits of a symbol distribution under code lengths (EOB 256 included in llCounts).
 * Includes the length and distance EXTRA bits (RFC 1951 §3.2.5): a match's
 * cost is its length-code length + length extra bits + its distance-code
 * length + distance extra bits. Omitting the extra bits underprices
 * match-heavy parses by ~half their true cost (measured on i006: eval
 * 663,062 bits vs 1,351,824 real) and makes every exact-bits decision
 * (keep-best parse, merge/slide) prefer parses that are actually worse. */
function dataBitsFromCounts(llCounts: Uint32Array, dCounts: Uint32Array, litLens: Uint8Array, distLens: Uint8Array): number {
  let bits = 0;
  for (let i = 0; i < 286; i++) {
    if (llCounts[i] > 0) bits += llCounts[i] * (litLens[i] + (i >= 257 ? LEN_SYM_EXTRA[i - 257] : 0));
  }
  for (let i = 0; i < 30; i++) if (dCounts[i] > 0) bits += dCounts[i] * (distLens[i] + DIST_SYM_EXTRA[i]);
  return bits;
}

export interface DynamicBlockModel {
  litLens: Uint8Array;
  distLens: Uint8Array;
  header: DynamicTreePlan;
  totalBits: number; // includes the 3-bit block header (BFINAL + BTYPE)
}

/**
 * Best dynamic-Huffman tree for a block's exact symbol counts (llCounts must
 * include llCounts[256] = 1 for end-of-block). Tries the raw counts and, when
 * `tryRleSmooth`, the RLE-smoothed counts; each is built with exact
 * Package-Merge lengths and a DP-optimal header, and the strictly smaller
 * exact total (3-bit block header + header + data) wins. Deterministic.
 */
export function buildBestDynamicBlock(
  llCounts: Uint32Array,
  dCounts: Uint32Array,
  tryRleSmooth = true,
  headerDpIters = 3,
): DynamicBlockModel {
  const evalCounts = (llC: Uint32Array, dC: Uint32Array): DynamicBlockModel => {
    const litLens = huffmanLengths(llC, 15);
    const distLens = huffmanLengths(dC, 15);
    const header = planDynamicHeader(litLens, distLens, headerDpIters);
    const totalBits = 3 + header.headerBits + dataBitsFromCounts(llC, dC, litLens, distLens);
    return { litLens, distLens, header, totalBits };
  };
  let best = evalCounts(llCounts, dCounts);
  if (tryRleSmooth) {
    const llS = optimizeCountsForRle(llCounts, 286);
    const dS = optimizeCountsForRle(dCounts, 30);
    // The smoothed model must still price the REAL counts (the header is
    // built from the smoothed lengths, the data from the real symbols).
    const litLens = huffmanLengths(llS, 15);
    const distLens = huffmanLengths(dS, 15);
    const header = planDynamicHeader(litLens, distLens, headerDpIters);
    const totalBits = 3 + header.headerBits + dataBitsFromCounts(llCounts, dCounts, litLens, distLens);
    if (totalBits < best.totalBits) {
      best = { litLens, distLens, header, totalBits };
    }
  }
  return best;
}

/**
 * Write a dynamic-Huffman block header for literal/length lengths `litLens`
 * (286 entries) and distance lengths `distLens` (30 entries), using the
 * DP-optimal RLE plan. The header itself is Huffman-coded with the
 * code-length code (order 16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15).
 */
export function writeDynamicHeader(w: BitWriter, litLens: Uint8Array, distLens: Uint8Array): void {
  const h = planDynamicHeader(litLens, distLens, 3);
  writeHeaderPlan(w, h);
}

/** Write a precomputed dynamic-header plan (from planDynamicHeader). */
export function writeHeaderPlan(w: BitWriter, h: DynamicTreePlan): void {
  w.writeBits(h.hlit - 257, 5);
  w.writeBits(h.hdist - 1, 5);
  w.writeBits(h.hclen - 4, 4);
  for (let k = 0; k < h.hclen; k++) w.writeBits(h.clLengths[CL_ORDER[k]], 3);
  const clCodes = canonicalCodes(h.clLengths);
  for (let i = 0; i < h.rleCount; i++) {
    const s = h.rleSyms[i];
    w.writeCode(clCodes.codes[s], clCodes.lens[s]);
    if (s === 16) w.writeBits(h.rleExtra[i], 2);
    else if (s === 17) w.writeBits(h.rleExtra[i], 3);
    else if (s === 18) w.writeBits(h.rleExtra[i], 7);
  }
}

/** Adler-32 checksum (zlib trailer). */
export function adler32(data: Uint8Array): number {
  let a = 1;
  let b = 0;
  const MOD = 65521;
  let i = 0;
  const n = data.length;
  while (i < n) {
    const chunk = Math.min(n - i, 5552);
    for (let k = 0; k < chunk; k++) {
      a += data[i++];
      b += a;
    }
    a %= MOD;
    b %= MOD;
  }
  return ((b << 16) | a) >>> 0;
}
