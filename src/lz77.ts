// LZ77 match finding + greedy (lazy) parse + optimal (shortest-path DP) parse.
// Pure TypeScript, zero dependencies, fully deterministic.
//
// Match finding: hash chains over a 32 KiB window (head + windowed prev),
// plus two O(1) fast paths precomputed in one backward pass each:
//   - runLen[pos]: length of the run of equal bytes starting at pos (dist 1);
//   - upLen[pos]:  length of the match between data[pos..] and data[pos-stride..]
//                  (vertical run, dist = row stride).
// The DP considers, per position, the literal plus each candidate match at
// every length-code boundary up to its length (cost is stepwise in length, so
// only boundary lengths can be optimal ends). Costs come from a Huffman
// length model (fixed lengths first, then fitted lengths from a greedy pass).

// ---- DEFLATE length / distance code tables (RFC 1951 §3.2.5) ----
export const LEN_SYM = new Int32Array(259);
export const LEN_EXTRA_BITS = new Int32Array(259);
export const LEN_EXTRA_VAL = new Int32Array(259);
export const DIST_SYM = new Int32Array(32769);
export const DIST_EXTRA_BITS = new Int32Array(32769);
export const DIST_EXTRA_VAL = new Int32Array(32769);
/** Lengths at which the length code (or its extra bits) changes. */
export const LEN_BOUNDARIES = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
/** Extra bits per length symbol 257..285 (RFC 1951 §3.2.5). */
export const LEN_SYM_EXTRA = new Int32Array(29);
/** Extra bits per distance symbol 0..29 (RFC 1951 §3.2.5). */
export const DIST_SYM_EXTRA = new Int32Array(30);
{
  const lenBase = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
  const lenExtra = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
  for (let s = 0; s < 29; s++) {
    LEN_SYM_EXTRA[s] = lenExtra[s];
    const base = lenBase[s];
    const next = s === 28 ? 259 : lenBase[s + 1];
    for (let l = base; l < next; l++) {
      LEN_SYM[l] = 257 + s;
      LEN_EXTRA_BITS[l] = lenExtra[s];
      LEN_EXTRA_VAL[l] = l - base;
    }
  }
  const distBase = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
  const distExtra = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
  for (let s = 0; s < 30; s++) {
    DIST_SYM_EXTRA[s] = distExtra[s];
    const base = distBase[s];
    const next = s === 29 ? 32769 : distBase[s + 1];
    for (let d = base; d < next; d++) {
      DIST_SYM[d] = s;
      DIST_EXTRA_BITS[d] = distExtra[s];
      DIST_EXTRA_VAL[d] = d - base;
    }
  }
}

/** Fixed Huffman code lengths (RFC 1951 §3.2.6) for the initial cost model. */
export const FIXED_LIT_LEN = new Float64Array(288);
export const FIXED_DIST_LEN = new Float64Array(30);
{
  for (let i = 0; i < 144; i++) FIXED_LIT_LEN[i] = 8;
  for (let i = 144; i < 256; i++) FIXED_LIT_LEN[i] = 9;
  for (let i = 256; i < 280; i++) FIXED_LIT_LEN[i] = 7;
  for (let i = 280; i < 288; i++) FIXED_LIT_LEN[i] = 8;
  for (let i = 0; i < 30; i++) FIXED_DIST_LEN[i] = 5;
}

/** Cost (bits) of a match of length `len` at distance `dist` under a cost model. */
export function matchCost(len: number, dist: number, litLen: Float64Array, distLen: Float64Array): number {
  return litLen[LEN_SYM[len]] + LEN_EXTRA_BITS[len] + distLen[DIST_SYM[dist]] + DIST_EXTRA_BITS[dist];
}

/** A match candidate: length + distance. */
export interface Cand {
  len: number;
  dist: number;
}

/** Sentinel distance for "no match yet" in the sublen table (larger than any real distance). */
const INF_DIST = 1 << 29;
/** Maximum frontier points emitted from one chain walk (plus the 2 fast paths). */
const MAX_FRONTIER = 8;

const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;
const WINDOW = 32768;
const MAX_MATCH = 258;
const MIN_MATCH = 3;

/** Hash of the 3 bytes at `pos` (0 when fewer than 3 bytes remain). */
function hash3(data: Uint8Array, pos: number): number {
  return (((data[pos] << 10) ^ (data[pos + 1] << 5) ^ data[pos + 2]) * 0x9e3779b1) >>> 17 & HASH_MASK;
}

/**
 * Streaming match finder over one filtered stream. Positions are inserted in
 * increasing order (insert(pos) after the parse has passed it); a query at
 * `pos` only ever sees positions < pos. Run / vertical fast paths come from
 * precomputed arrays (O(1) each).
 */
export class Matcher {
  data: Uint8Array;
  n: number;
  stride: number;
  head: Int32Array;
  prev: Int32Array;
  runLen: Uint16Array;
  upLen: Uint16Array;
  maxChain: number;
  /** sublen[L] = smallest distance of a chain match of length >= L (INF if none). Scratch, reused. */
  sublen: Int32Array;
  /** Largest L with a finite sublen entry from the previous candidates() call (range to reset). */
  sublenMax: number;
  /** Scratch frontier points for one candidates() call. */
  fpts: Cand[];
  /** Scratch scores (fixed-model cost per byte) for frontier selection. */
  fscore: Float64Array;
  /** Scratch picked indices for frontier selection. */
  fpick: Int32Array;
  constructor(data: Uint8Array, stride: number, maxChain: number) {
    this.data = data;
    this.n = data.length;
    this.stride = stride;
    this.maxChain = maxChain;
    this.head = new Int32Array(HASH_SIZE).fill(-1);
    this.prev = new Int32Array(WINDOW).fill(-1);
    this.sublen = new Int32Array(MAX_MATCH + 1).fill(INF_DIST);
    this.sublenMax = 0;
    this.fpts = [];
    for (let i = 0; i < 256; i++) this.fpts.push({ len: 0, dist: 0 });
    this.fscore = new Float64Array(256);
    this.fpick = new Int32Array(MAX_FRONTIER);
    // runLen[pos]: run of equal bytes starting at pos (cap 258), backward pass.
    this.runLen = new Uint16Array(this.n + 1);
    for (let p = this.n - 1; p >= 0; p--) {
      this.runLen[p] = data[p] === data[p + 1] ? Math.min(MAX_MATCH, this.runLen[p + 1] + 1) : 1;
    }
    // upLen[pos]: LCP of data[pos..] and data[pos-stride..] (cap 258), backward pass.
    this.upLen = new Uint16Array(this.n + 1);
    if (stride > 0) {
      for (let p = this.n - 1; p >= stride; p--) {
        this.upLen[p] = data[p] === data[p - stride] ? Math.min(MAX_MATCH, this.upLen[p + 1] + 1) : 0;
      }
    }
  }
  insert(pos: number): void {
    if (pos + 2 >= this.n) return;
    const h = hash3(this.data, pos);
    this.prev[pos & (WINDOW - 1)] = this.head[h];
    this.head[h] = pos;
  }
  /**
   * Candidates at `pos` (positions < pos only). Returns up to 3 candidates:
   * longest hash-chain match, dist-1 run, dist-stride vertical run.
   * `out` is reused (length set to the number of candidates).
   */
  candidates(pos: number, out: Cand[]): number {
    let count = 0;
    const d = this.data;
    const n = this.n;
    if (pos + MIN_MATCH > n) return 0;
    // Fast path 1: dist-1 run (only when continuing a run).
    let runL = 0;
    if (pos > 0 && d[pos] === d[pos - 1]) {
      const l = this.runLen[pos];
      if (l >= MIN_MATCH) {
        out[count++] = { len: l, dist: 1 };
        runL = l;
      }
    }
    // Fast path 2: dist-stride vertical run.
    let upL = 0;
    if (this.stride > 0 && pos >= this.stride) {
      const l = this.upLen[pos];
      if (l >= MIN_MATCH) {
        out[count++] = { len: l, dist: this.stride };
        upL = l;
      }
    }
    // Hash chain with full sublen tracking (zopfli-style): for each length
    // L, sublen[L] = the smallest distance achieving a match of length >= L.
    // This fixes the 4-bucket matcher's blind spot: it kept only the LONGEST
    // match per distance range, so a slightly shorter match at a much smaller
    // (cheaper) distance was dropped. The chain walk only spends byte
    // compares on a candidate when it can improve sublen: cap = (largest L
    // already covered at this distance) + 1, found by binary search on the
    // non-decreasing sublen array. The chain search is skipped only on a long
    // dist-1 RUN (>= 32: the cheapest possible match, distance code 0 + 0
    // extra bits). A long VERTICAL match (dist=rowStride) must NOT skip the
    // chain: its distance code is expensive, so a hash-chain match at a
    // smaller distance can be cheaper overall — even a 128-byte vertical
    // match loses to a chain match on rich/alpha (measured: a >=128
    // vertical skip regressed i002 +3.7KB and i007 +7.4KB vs run-only).
    // (The old code skipped on any vertical >= 32, which hid better chain
    // matches on rich/alpha — the Fase-2 diagnostic accidentally proved
    // it: a wrong stride disabled the vertical path and the numbers
    // improved.)
    const h = hash3(d, pos);
    let cand = this.head[h];
    let chain = 0;
    const maxLen = Math.min(MAX_MATCH, n - pos);
    const longFast = runL >= 32;
    // Reset the sublen range touched by the previous call.
    const m = this.sublen;
    for (let L = 3; L <= this.sublenMax; L++) m[L] = INF_DIST;
    let curMax = 0;
    if (!longFast) {
      while (cand >= 0 && chain < this.maxChain) {
        const dist = pos - cand;
        if (dist > WINDOW) break;
        chain++;
        if (dist !== 1 && dist !== this.stride) {
          // cap: smallest length this candidate must reach to improve sublen
          // (largest L with m[L] <= dist, plus one). Binary search; m is
          // non-decreasing on [3..maxLen] (INF beyond curMax).
          let lo = 3;
          let hi = maxLen;
          let ans = 2;
          while (lo <= hi) {
            const mid = (lo + hi) >> 1;
            if (m[mid] <= dist) {
              ans = mid;
              lo = mid + 1;
            } else {
              hi = mid - 1;
            }
          }
          const cap = ans + 1;
          if (cap <= maxLen) {
            let l = 0;
            while (l < cap && d[pos + l] === d[cand + l]) l++;
            if (l >= cap) {
              // Useful: get the full length, then update sublen (downward
              // scan stops at the first length already covered at <= dist;
              // m stays non-decreasing, so all shorter lengths are covered).
              while (l < maxLen && d[pos + l] === d[cand + l]) l++;
              for (let L = l; L >= 3 && m[L] > dist; L--) m[L] = dist;
              if (l > curMax) curMax = l;
            }
          }
        }
        cand = this.prev[cand & (WINDOW - 1)];
      }
    }
    this.sublenMax = curMax;
    // Pareto collapse: scan lengths down from curMax; emit (L, m[L]) when
    // its distance is strictly smaller than every longer length's, i.e. no
    // other candidate is both longer and no farther. A dominated pair can
    // never be the DP's choice (a longer match at the same or smaller
    // distance costs no more per byte and covers more). The frontier is
    // usually small; if it exceeds MAX_FRONTIER, keep the best few by
    // fixed-model cost per byte (the fast paths already cover dist 1 and
    // dist stride, so frontier points never duplicate them).
    let fcount = 0;
    let best = INF_DIST;
    for (let L = curMax; L >= 3 && fcount < 256; L--) {
      const md = m[L];
      if (md < best) {
        this.fpts[fcount].len = L;
        this.fpts[fcount].dist = md;
        fcount++;
        best = md;
      }
    }
    if (fcount > MAX_FRONTIER) {
      for (let i = 0; i < fcount; i++) {
        const c = this.fpts[i];
        this.fscore[i] = matchCost(c.len, c.dist, FIXED_LIT_LEN, FIXED_DIST_LEN) / c.len;
      }
      // Pick the MAX_FRONTIER smallest scores (stable, deterministic).
      const picked = this.fpick;
      for (let k = 0; k < MAX_FRONTIER; k++) {
        let bi = -1;
        let bs = Infinity;
        for (let i = 0; i < fcount; i++) {
          if (this.fscore[i] < bs) {
            bs = this.fscore[i];
            bi = i;
          }
        }
        picked[k] = bi;
        this.fscore[bi] = Infinity;
      }
      picked.sort((a, b) => a - b);
      for (let k = 0; k < MAX_FRONTIER; k++) {
        const c = this.fpts[picked[k]];
        out[count++] = { len: c.len, dist: c.dist };
      }
    } else {
      for (let i = 0; i < fcount; i++) {
        const c = this.fpts[i];
        out[count++] = { len: c.len, dist: c.dist };
      }
    }
    return count;
  }
}

/** A parsed token stream: parallel arrays (literal: len 0, dist 0, sym = byte). Grows as needed. */
export class Tokens {
  sym: Int32Array;
  len: Int32Array;
  dist: Int32Array;
  count: number;
  constructor(capacity: number) {
    this.sym = new Int32Array(capacity);
    this.len = new Int32Array(capacity);
    this.dist = new Int32Array(capacity);
    this.count = 0;
  }
  grow(): void {
    const nc = Math.max(16, this.sym.length * 2);
    const ns = new Int32Array(nc);
    ns.set(this.sym.subarray(0, this.count));
    this.sym = ns;
    const nl = new Int32Array(nc);
    nl.set(this.len.subarray(0, this.count));
    this.len = nl;
    const nd = new Int32Array(nc);
    nd.set(this.dist.subarray(0, this.count));
    this.dist = nd;
  }
  pushLit(b: number): void {
    if (this.count >= this.sym.length) this.grow();
    const c = this.count++;
    this.sym[c] = b;
    this.len[c] = 0;
    this.dist[c] = 0;
  }
  pushMatch(len: number, dist: number): void {
    if (this.count >= this.sym.length) this.grow();
    const c = this.count++;
    this.sym[c] = LEN_SYM[len];
    this.len[c] = len;
    this.dist[c] = dist;
  }
  /** Symbol frequencies: litFreq[0..285], distFreq[0..29] (includes end-of-block 256). */
  frequencies(litFreq: Uint32Array, distFreq: Uint32Array): void {
    litFreq.fill(0);
    distFreq.fill(0);
    for (let i = 0; i < this.count; i++) {
      if (this.len[i] === 0) {
        litFreq[this.sym[i]]++;
      } else {
        litFreq[this.sym[i]]++;
        distFreq[DIST_SYM[this.dist[i]]]++;
      }
    }
    litFreq[256]++;
  }
}

/**
 * Greedy lazy parse with a cost model: at each position, the best match (by
 * cost per byte); if the match at pos+1 is better, emit a literal and take
 * the match there. Returns tokens + fills the frequency arrays.
 */
export function greedyParse(
  data: Uint8Array,
  stride: number,
  maxChain: number,
  litLen: Float64Array,
  distLen: Float64Array,
): { tokens: Tokens; litFreq: Uint32Array; distFreq: Uint32Array } {
  const n = data.length;
  const m = new Matcher(data, stride, maxChain);
  const tokens = new Tokens(Math.min(n, 1 << 20));
  const cands: Cand[] = [];
  const cands1: Cand[] = [];
  for (let i = 0; i < 7; i++) {
    cands.push({ len: 0, dist: 0 });
    cands1.push({ len: 0, dist: 0 });
  }
  let pos = 0;
  // Best match (by cost) at `p`, or null.
  const bestAt = (p: number, out: Cand[]): number => {
    const cnt = m.candidates(p, out);
    let bi = -1;
    let bc = Infinity;
    for (let i = 0; i < cnt; i++) {
      const c = out[i];
      const cost = matchCost(c.len, c.dist, litLen, distLen) / c.len;
      if (cost < bc) {
        bc = cost;
        bi = i;
      }
    }
    return bi;
  };
  while (pos < n) {
    const bi = bestAt(pos, cands);
    let takeLen = 0;
    let takeDist = 0;
    if (bi >= 0) {
      takeLen = cands[bi].len;
      takeDist = cands[bi].dist;
      // Lazy: is the match at pos+1 better (per byte)?
      if (pos + 1 < n) {
        const bj = bestAt(pos + 1, cands1);
        if (bj >= 0) {
          const c1 = matchCost(cands1[bj].len, cands1[bj].dist, litLen, distLen) / cands1[bj].len;
          const c0 = matchCost(takeLen, takeDist, litLen, distLen) / takeLen;
          if (c1 < c0) {
            takeLen = 0;
          }
        }
      }
    }
    if (takeLen >= MIN_MATCH) {
      tokens.pushMatch(takeLen, takeDist);
      for (let k = 0; k < takeLen; k++) m.insert(pos + k);
      pos += takeLen;
    } else {
      tokens.pushLit(data[pos]);
      m.insert(pos);
      pos++;
    }
  }
  const litFreq = new Uint32Array(288);
  const distFreq = new Uint32Array(30);
  tokens.frequencies(litFreq, distFreq);
  return { tokens, litFreq, distFreq };
}

/**
 * Optimal (shortest-path DP) parse with a cost model. For each position the
 * transitions are: literal, plus each candidate match at every length-code
 * boundary up to its length. Returns tokens + frequencies.
 * `maxChain` bounds the hash-chain search; `stride` is the row stride for
 * the vertical fast path (0 to disable).
 */
export function optimalParse(
  data: Uint8Array,
  stride: number,
  maxChain: number,
  litLen: Float64Array,
  distLen: Float64Array,
): { tokens: Tokens; litFreq: Uint32Array; distFreq: Uint32Array } {
  const n = data.length;
  const m = new Matcher(data, stride, maxChain);
  const cost = new Float64Array(n + 1);
  cost.fill(Infinity);
  cost[0] = 0;
  const prevLen = new Uint16Array(n + 1);
  const prevDist = new Uint16Array(n + 1);
  const cands: Cand[] = [];
  for (let i = 0; i < 7; i++) cands.push({ len: 0, dist: 0 });
  for (let pos = 0; pos < n; pos++) {
    const base = cost[pos];
    if (base === Infinity) {
      m.insert(pos);
      continue;
    }
    // Literal transition.
    const litC = base + litLen[data[pos]];
    if (litC < cost[pos + 1]) {
      cost[pos + 1] = litC;
      prevLen[pos + 1] = 1;
      prevDist[pos + 1] = 0;
    }
    // Match transitions. Per candidate, consider the full length plus the
    // largest few length-code boundaries below it (at most 8 lengths): cost
    // is stepwise in length, and only lengths near the full length can be
    // optimal ends. (Inlined, no closure: a closure per candidate per
    // position costs millions of allocations on multi-MB streams.)
    const cnt = m.candidates(pos, cands);
    for (let ci = 0; ci < cnt; ci++) {
      const c = cands[ci];
      const d = c.dist;
      const dCost = distLen[DIST_SYM[d]] + DIST_EXTRA_BITS[d];
      let L = c.len;
      let nc = base + litLen[LEN_SYM[L]] + LEN_EXTRA_BITS[L] + dCost;
      let np = pos + L;
      if (nc < cost[np]) {
        cost[np] = nc;
        prevLen[np] = L;
        prevDist[np] = d;
      }
      let nb = 0;
      for (let bi = LEN_BOUNDARIES.length - 1; bi >= 0 && nb < 7; bi--) {
        L = LEN_BOUNDARIES[bi];
        if (L >= c.len) continue;
        nc = base + litLen[LEN_SYM[L]] + LEN_EXTRA_BITS[L] + dCost;
        np = pos + L;
        if (nc < cost[np]) {
          cost[np] = nc;
          prevLen[np] = L;
          prevDist[np] = d;
        }
        nb++;
      }
    }
    m.insert(pos);
  }
  // Backtrack.
  const tokens = new Tokens(Math.min(n, 1 << 20));
  const rev: Array<[number, number]> = [];
  let p = n;
  while (p > 0) {
    const L = prevLen[p];
    const D = prevDist[p];
    if (L <= 0) throw new Error('optimalParse: unreachable position ' + p);
    rev.push([L, D]);
    p -= L;
  }
  // Reverse into forward order, emitting tokens.
  for (let i = rev.length - 1; i >= 0; i--) {
    const [L, D] = rev[i];
    const start = p;
    if (D === 0) {
      tokens.pushLit(data[start]);
    } else {
      tokens.pushMatch(L, D);
    }
    p += L;
  }
  const litFreq = new Uint32Array(288);
  const distFreq = new Uint32Array(30);
  tokens.frequencies(litFreq, distFreq);
  return { tokens, litFreq, distFreq };
}
