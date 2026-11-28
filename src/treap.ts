// Streaming suffix-treap (binary-tree) match finder + per-block match graph.
// Pure TypeScript, zero dependencies, fully deterministic.
//
// A suffix treap is a binary search tree over the suffixes in a 32 KiB
// sliding window, keyed by suffix content. Positions are grouped into hash
// buckets (16-bit hash of the first 3 bytes); the most recent position of a
// bucket is the root of that bucket's tree. Searching for a position walks
// the tree from the root, comparing suffixes; the walk keeps the longest
// common prefix (LCP) with the left and right subtree representatives, so
// each node's match length is found by extending from a known lower bound
// instead of from zero. Because positions enter in increasing order, the
// walk yields, for every match length 3..258, the SMALLEST distance that
// achieves it — exactly the information a shortest-path DP needs, and far
// richer than a hash chain of any fixed depth (a chain can miss a short
// match at a small distance behind a long match at a large distance).
//
// Run-jumps make the comparisons cheap: precomputed `same` arrays give the
// length of the equal-byte run starting at any position, so when a match
// extends into a run of equal bytes the comparison jumps over the whole
// run instead of byte by byte. The same trick applies to pixel runs
// (distance = bytes per pixel) and vertical runs (distance = row stride).
//
// The finder builds, once per block, a compact match graph: for every
// position, the Pareto frontier of (length, distance) pairs — the smallest
// distance for each length, collapsed so only one point survives per
// distance-symbol class (two points with the same distance symbol cost the
// same under any Huffman tree, so only the longest of the class matters).
// Long runs also get a fast-skip tag so the DP can jump 258 bytes in one
// step instead of walking the run. The DP iterations then consume this
// graph without ever searching for matches again.

import { DIST_SYM } from './lz77.ts';

export const TREAP_WINDOW = 32768;
export const TREAP_MAX_MATCH = 258;
export const TREAP_HASH_BITS = 16;
const TREAP_HASH_SIZE = 1 << TREAP_HASH_BITS;
const TREAP_HASH_MASK = TREAP_HASH_SIZE - 1;

/** 16-bit hash of the 3 bytes at `pos` (0 when fewer than 3 bytes remain). */
function hash3(data: Uint8Array, pos: number, n: number): number {
  if (pos + 2 >= n) return 0;
  return (((data[pos] << 8) ^ (data[pos + 1] << 4) ^ data[pos + 2]) * 0x9e3779b1) >>> 16 & TREAP_HASH_MASK;
}

/** Length of the equal-byte run starting at each position (cap 258), backward pass. */
export function computeSameRuns(data: Uint8Array): Uint16Array {
  const n = data.length;
  const same = new Uint16Array(n + 1);
  for (let p = n - 1; p >= 0; p--) {
    same[p] = data[p] === data[p + 1] ? Math.min(TREAP_MAX_MATCH, same[p + 1] + 1) : 1;
  }
  return same;
}

/** Length of the equal-pixel run starting at each position (cap 258), backward pass.
 * bppSame[p] = number of consecutive positions q >= p with data[q] == data[q-bpp],
 * i.e. how far a dist=bpp match starting at p extends. Zero for p < bpp. */
export function computeBppSameRuns(data: Uint8Array, bpp: number): Uint16Array {
  const n = data.length;
  const same = new Uint16Array(n + 1);
  for (let p = n - 1; p >= 0; p--) {
    if (p < bpp || data[p] !== data[p - bpp]) {
      same[p] = 0;
    } else {
      same[p] = Math.min(TREAP_MAX_MATCH, same[p + 1] + 1);
    }
  }
  return same;
}

/** Length of the vertical (dist = rowBytes) run starting at each position (cap 258). */
export function computeUpSameRuns(data: Uint8Array, rowBytes: number): Uint16Array {
  const n = data.length;
  const up = new Uint16Array(n + 1);
  if (rowBytes > 0) {
    for (let p = n - 1; p >= rowBytes; p--) {
      up[p] = data[p] === data[p - rowBytes] ? Math.min(TREAP_MAX_MATCH, up[p + 1] + 1) : 0;
    }
  }
  return up;
}

/** Fast-skip kinds: 0 = none, 1 = dist-1 run, 2 = vertical run, 3 = dist-bpp run. */
export const SKIP_NONE = 0;
export const SKIP_RUN1 = 1;
export const SKIP_VERTICAL = 2;
export const SKIP_PIXEL = 3;

/** Compact per-block match graph (flat arrays, built once, read by the DP). */
export interface MatchGraph {
  /** Start index of position p's frontier in ptsLen/ptsDist (length blockLen+1). */
  ptr: Int32Array;
  /** Frontier lengths (flat, pareto-collapsed, ascending by length). */
  ptsLen: Uint16Array;
  /** Frontier distances (flat, parallel to ptsLen). */
  ptsDist: Uint16Array;
  /** Fast-skip kind per position (0 none, 1 dist-1, 2 vertical, 3 dist-bpp). */
  skipKind: Uint8Array;
  /** Distance to use for a fast skip (the match distance). */
  skipDist: Uint16Array;
  /** Vertical (dist = rowBytes) run length per position (the DP's bonus edge). */
  bonusLen: Uint16Array;
  /** Vertical distance per position (rowBytes, or 0 when no bonus). */
  bonusDist: Uint16Array;
  /** First position of the block (absolute stream offset). */
  start: number;
  /** Length of the block in bytes. */
  len: number;
}

/**
 * Streaming suffix-treap match finder. One instance serves a whole stream:
 * `buildGraph` advances it to a block and returns that block's match graph.
 * All arrays are preallocated once (static workspace pool) and reused.
 */
export class TreapFinder {
  /** Two child pointers per window slot (left = 2*slot, right = 2*slot+1). */
  son: Int32Array;
  /** Most recent position per hash bucket (tree root). */
  head: Int32Array;
  /** Scratch: smallest distance for each length 3..258 during one search. */
  sub: Uint16Array;
  /** Scratch: pareto points (len/dist) collected during one search. */
  paretoLen: Uint16Array;
  paretoDist: Uint16Array;
  /** Maximum tree-walk depth per search (bounds worst-case time). */
  depth: number;
  /** Next position to insert (the finder has inserted [0, nextPos)). */
  nextPos: number;
  constructor(depth = 2000) {
    this.son = new Int32Array(TREAP_WINDOW * 2);
    this.head = new Int32Array(TREAP_HASH_SIZE).fill(-1);
    this.sub = new Uint16Array(TREAP_MAX_MATCH + 1);
    this.paretoLen = new Uint16Array(TREAP_MAX_MATCH + 1);
    this.paretoDist = new Uint16Array(TREAP_MAX_MATCH + 1);
    this.depth = depth;
    this.nextPos = 0;
  }
  /** Reset for a new stream (same arrays, zeroed heads). */
  reset(): void {
    this.head.fill(-1);
    this.nextPos = 0;
  }

  /**
   * Search the treap for matches at `pos` and insert `pos` as the new root
   * of its hash bucket. Returns the longest match length found (0 if none).
   * Fills `this.sub` so that sub[L] = smallest distance achieving a match
   * of length >= L (for L = 3..bestLen). The caller reads sub[] right after
   * the call (it is overwritten by the next search).
   *
   * Insertion: the new node becomes the root. Two pending slots track where
   * the cut-off subtrees re-attach: `ptr1` receives the next smaller-suffix
   * subtree (left child), `ptr0` the next greater-suffix subtree (right
   * child). Walking down, each node is attached to the pending slot on its
   * side, and the pending slot moves into that node's opposite child — so
   * the final attachment is exactly the BST split of the old tree around
   * the new suffix.
   */
  find(
    data: Uint8Array,
    same: Uint16Array,
    bppSame: Uint16Array,
    bpp: number,
    pos: number,
  ): number {
    const n = data.length;
    const son = this.son;
    const cyc = (pos & (TREAP_WINDOW - 1)) << 1;
    const lenLimit = n - pos < TREAP_MAX_MATCH ? n - pos : TREAP_MAX_MATCH;
    if (lenLimit < 3) {
      son[cyc] = -1;
      son[cyc + 1] = -1;
      return 0;
    }
    const h = (((data[pos] << 16) | (data[pos + 1] << 8) | data[pos + 2]) * 2654435761) >>> (32 - TREAP_HASH_BITS);
    const head = this.head;
    let cur = head[h];
    head[h] = pos;
    const sub = this.sub;
    const minPos = pos >= TREAP_WINDOW ? pos - TREAP_WINDOW + 1 : 0;
    let ptr0 = cyc + 1; // slot receiving the next greater-suffix subtree
    let ptr1 = cyc; // slot receiving the next smaller-suffix subtree
    let len0 = 0;
    let len1 = 0;
    let best = 2;
    let depth = this.depth;
    for (;;) {
      if (cur < minPos || depth-- === 0) {
        son[ptr0] = -1;
        son[ptr1] = -1;
        break;
      }
      const pair = (cur & (TREAP_WINDOW - 1)) << 1;
      let len = len0 < len1 ? len0 : len1;
      if (data[cur + len] === data[pos + len]) {
        len++;
        // Extend, jumping across runs: a byte run (same) or a pixel run
        // (bppSame, which needs the previous pixel inside the common prefix)
        // agrees for the shorter run's length.
        while (len < lenLimit) {
          const sp = same[pos + len];
          if (sp >= 8) {
            if (data[cur + len] !== data[pos + len]) break;
            const sc = same[cur + len];
            len += sp < sc ? sp : sc;
            continue;
          }
          const bp = bppSame[pos + len];
          if (bp >= 8 && len >= bpp) {
            const bc = bppSame[cur + len];
            if (bc > 0) {
              len += bp < bc ? bp : bc;
              continue;
            }
          }
          if (data[cur + len] !== data[pos + len]) break;
          len++;
        }
        if (len > lenLimit) len = lenLimit;
        if (len > best) {
          const d = pos - cur;
          for (let k = best + 1; k <= len; k++) sub[k] = d;
          best = len;
        }
        if (len >= lenLimit) {
          son[ptr1] = son[pair];
          son[ptr0] = son[pair + 1];
          break;
        }
      }
      if (data[cur + len] < data[pos + len]) {
        son[ptr1] = cur;
        ptr1 = pair + 1;
        cur = son[ptr1];
        len1 = len;
      } else {
        son[ptr0] = cur;
        ptr0 = pair;
        cur = son[ptr0];
        len0 = len;
      }
    }
    return best >= 3 ? best : 0;
  }

  /**
   * Build the match graph for the block [blockStart, blockEnd) of `data`.
   * Advances the treap from its current position to blockEnd. `rowBytes`
   * is the filtered-stream row stride (0 to disable the vertical path).
   */
  buildGraph(
    data: Uint8Array,
    same: Uint16Array,
    bppSame: Uint16Array,
    upSame: Uint16Array,
    blockStart: number,
    blockEnd: number,
    rowBytes: number,
    bpp: number,
  ): MatchGraph {
    const blockLen = blockEnd - blockStart;
    const n = data.length;
    // Advance the treap to blockStart (insert every position before it).
    while (this.nextPos < blockStart) {
      this.find(data, same, bppSame, bpp, this.nextPos);
      this.nextPos++;
    }
    const ptr = new Int32Array(blockLen + 1);
    // Frontier points in growable typed arrays (NOT JS number[]: a
    // number[] holds 8-byte doubles and, for a 3.7 MB block, the transient
    // arrays alone cost ~100 MB of peak RSS before Uint16Array.from()
    // copies them. Growable Uint16Arrays peak at ~2x the final size).
    let ptsCap = Math.max(1024, blockLen);
    let ptsLen = new Uint16Array(ptsCap);
    let ptsDist = new Uint16Array(ptsCap);
    let ptsN = 0;
    const ptsPush = (l: number, d: number): void => {
      if (ptsN >= ptsCap) {
        ptsCap *= 2;
        const nl = new Uint16Array(ptsCap);
        nl.set(ptsLen.subarray(0, ptsN));
        ptsLen = nl;
        const nd = new Uint16Array(ptsCap);
        nd.set(ptsDist.subarray(0, ptsN));
        ptsDist = nd;
      }
      ptsLen[ptsN] = l;
      ptsDist[ptsN] = d;
      ptsN++;
    };
    const skipKind = new Uint8Array(blockLen);
    const skipDist = new Uint16Array(blockLen);
    const bonusLen = new Uint16Array(blockLen);
    const bonusDist = new Uint16Array(blockLen);
    const maxLenAt = (pos: number): number => Math.min(TREAP_MAX_MATCH, n - pos);
    for (let bi = 0; bi < blockLen; bi++) {
      const pos = blockStart + bi;
      const maxLen = maxLenAt(pos);
      ptr[bi] = ptsN;
      if (maxLen < 3) {
        this.find(data, same, bppSame, bpp, pos);
        this.nextPos = pos + 1;
        continue;
      }
      const best = this.find(data, same, bppSame, bpp, pos);
      this.nextPos = pos + 1;
      // Fast paths (long runs) — these dominate the treap result.
      let skip = SKIP_NONE;
      let skipD = 0;
      const run1 = same[pos];
      const runB = bpp >= 2 ? bppSame[pos] : 0;
      const runU = rowBytes > 0 && pos >= rowBytes ? upSame[pos] : 0;
      if (run1 >= TREAP_MAX_MATCH && pos > 0 && data[pos] === data[pos - 1]) {
        skip = SKIP_RUN1;
        skipD = 1;
      } else if (runB >= TREAP_MAX_MATCH && bpp >= 2 && pos >= bpp) {
        skip = SKIP_PIXEL;
        skipD = bpp;
      } else if (runU >= 524 && best >= TREAP_MAX_MATCH) {
        skip = SKIP_VERTICAL;
        skipD = rowBytes;
      }
      skipKind[bi] = skip;
      skipDist[bi] = skipD;
      // Vertical bonus edge (kept separate from the treap frontier: the DP
      // only takes it when its distance-symbol cost is strictly cheaper
      // than the treap frontier's, which the frontier alone cannot express).
      if (runU >= 3 && rowBytes > 0) {
        bonusLen[bi] = Math.min(runU, maxLen);
        bonusDist[bi] = rowBytes;
      }
      // Pareto collapse of sub[]: walk lengths down from best; emit a point
      // each time the distance is strictly smaller than every longer
      // length's distance. Then collapse by distance symbol: only the
      // longest length per symbol survives (same symbol = same cost).
      if (best >= 3) {
        let pc = 0;
        let bestD = 65535;
        for (let L = best; L >= 3; L--) {
          const d = this.sub[L];
          if (d > 0 && d < bestD) {
            this.paretoLen[pc] = L;
            this.paretoDist[pc] = d;
            pc++;
            bestD = d;
          }
        }
        // pareto points are longest-first; collapse by symbol keeping the
        // longest per symbol, then store ascending by length.
        let lastSym = -1;
        const emit: Array<[number, number]> = [];
        for (let i = 0; i < pc; i++) {
          const L = this.paretoLen[i];
          const d = this.paretoDist[i];
          const s = DIST_SYM[d];
          if (s !== lastSym) {
            emit.push([L, d]);
            lastSym = s;
          }
        }
        for (let i = emit.length - 1; i >= 0; i--) {
          ptsPush(emit[i][0], emit[i][1]);
        }
      }
    }
    ptr[blockLen] = ptsN;
    return {
      ptr,
      ptsLen: ptsLen.subarray(0, ptsN),
      ptsDist: ptsDist.subarray(0, ptsN),
      skipKind,
      skipDist,
      bonusLen,
      bonusDist,
      start: blockStart,
      len: blockLen,
    };
  }
}
