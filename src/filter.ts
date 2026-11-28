// Filter screening and Viterbi dynamic-programming filter search for png-squeeze.
// Pure TypeScript, zero dependencies, fully deterministic (no clock, no randomness).
//
// A PNG row is stored behind one filter byte (0 None, 1 Sub, 2 Up, 3 Average,
// 4 Paeth). Which filter each row uses is free, and it decides how well the
// filtered bytes compress. This module screens filter choices:
//   - fixed 0..4 for every row;
//   - 'minsum'  (per row, least signed-sum of filtered bytes);
//   - 'pairs'   (per row, fewest distinct neighbouring byte pairs);
//   - 'bigram'  (per row, least bigram-entropy cost under a model built from
//                the image's own minsum-filtered stream);
//   - 'brute'   (per row, each filter compressed by zlib level 4 after the
//                32 KiB written before it, the smallest kept).
// And a Viterbi DP that picks the globally best filter sequence for a row
// series, charging a switch penalty when the filter changes, so the search
// weighs the entropy/bigram cost of a row against breaking the continuity
// the DEFLATE dictionary relies on.
import { deflateSync } from 'node:zlib';
import { filterRow, signedSum } from './png.ts';

export type FilterChoice = number | 'minsum' | 'pairs' | 'bigram' | 'brute';

/** Brute-force row search: dictionary of the 32 KiB written before the row. */
export const BRUTE_CONTEXT = 32768;
export const BRUTE_LEVEL = 4;

/** Fewest-distinct-pairs cost: distinct neighbouring byte pairs in a filtered row. */
export function pairsOf(row: Uint8Array, seen: Uint32Array, stamp: number): number {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

/**
 * Bigram cost table from an image's minsum-filtered stream: table[(a<<8)|b] =
 * -log2 P(b | a) with add-0.1 smoothing. Built once per image; a row's bigram
 * cost is the sum of its consecutive pairs' table entries.
 */
export function bigramTableOf(samples: Uint8Array, width: number, height: number, bpp: number): Float64Array {
  const ref = filtered(samples, width, height, bpp, 'minsum');
  const counts = new Uint32Array(65536);
  const rowCounts = new Uint32Array(256);
  for (let i = 1; i < ref.length; i++) {
    counts[(ref[i - 1] << 8) | ref[i]]++;
    rowCounts[ref[i - 1]]++;
  }
  const table = new Float64Array(65536);
  for (let a = 0; a < 256; a++) {
    const denom = rowCounts[a] + 25.6;
    for (let b = 0; b < 256; b++) table[(a << 8) | b] = -Math.log2((counts[(a << 8) | b] + 0.1) / denom);
  }
  return table;
}

/** Bigram-entropy cost of one row (filter byte + filtered bytes). */
function bigramCostOf(row: Uint8Array, table: Float64Array): number {
  let c = 0;
  for (let i = 1; i < row.length; i++) c += table[(row[i - 1] << 8) | row[i]];
  return c;
}

/**
 * The filtered data of `samples` (height rows of width*bpp), each row behind its
 * filter byte, by `choice`. 'bigram' needs `bigramTable` (built by
 * bigramTableOf). Writes into `raw` when given (reused across choices of the
 * same size). The lower filter wins every per-row tie.
 */
export function filtered(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  choice: FilterChoice,
  raw?: Uint8Array,
  bigramTable?: Float64Array,
): Uint8Array {
  const stride = width * bpp;
  const out = raw !== undefined ? raw : new Uint8Array(height * (stride + 1));
  const trial: Uint8Array[] = [];
  for (let t = 0; t < 5; t++) trial.push(new Uint8Array(stride + 1));
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      out[at] = choice;
      filterRow(choice, cur, prev, bpp, out.subarray(at + 1, at + 1 + stride));
      continue;
    }
    const before = out.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      trial[t][0] = t;
      let cost: number;
      if (choice === 'minsum') cost = signedSum(trial[t].subarray(1));
      else if (choice === 'pairs') cost = pairsOf(trial[t].subarray(1), seen, ++stamp);
      else if (choice === 'bigram') cost = bigramCostOf(trial[t], bigramTable as Float64Array);
      else {
        // memLevel 8, like the final stream: memLevel 9 measures worse here.
        cost = deflateSync(
          trial[t],
          before.length === 0
            ? { level: BRUTE_LEVEL, memLevel: 8 }
            : { level: BRUTE_LEVEL, memLevel: 8, dictionary: before },
        ).length;
      }
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    out.set(trial[type], at);
  }
  return out;
}

/**
 * Filtered data from an explicit per-row filter array (e.g. a Viterbi result).
 */
export function filteredWithRowFilters(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  rowFilters: Uint8Array,
  raw?: Uint8Array,
): Uint8Array {
  const stride = width * bpp;
  const out = raw !== undefined ? raw : new Uint8Array(height * (stride + 1));
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    out[at] = rowFilters[y];
    filterRow(rowFilters[y], cur, prev, bpp, out.subarray(at + 1, at + 1 + stride));
  }
  return out;
}

/**
 * Viterbi DP filter search: the filter sequence (one type per row) minimising
 *   sum over rows of rowCost(y, f)  +  lambda * (number of filter switches),
 * where rowCost(y, f) is the zlib level-`level` size of row y filtered by f,
 * compressed after the brute-force stream's preceding 32 KiB. The reference
 * context is the brute stream (the per-row greedy best), not the minsum
 * stream: minsum is a poor reference here (it scores far worse than filter 0
 * on rich/grey images, so a minsum context misleads the row costs). The
 * switch penalty keeps the search from flipping filters row to row, which
 * breaks the DEFLATE dictionary continuity that the per-row greedy (brute)
 * choice ignores. Returns the filter type per row. Deterministic.
 */
export function viterbiFilters(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  lambda: number,
  level: number,
): Uint8Array {
  const stride = width * bpp;
  const ref = filtered(samples, width, height, bpp, 'brute');
  const trial: Uint8Array[] = [];
  for (let t = 0; t < 5; t++) trial.push(new Uint8Array(stride + 1));
  const back = new Int8Array(height * 5);
  let dpPrev = new Float64Array(5);
  let dpCur = new Float64Array(5);
  // Row 0: no dictionary, no switch yet.
  const cur0 = samples.subarray(0, stride);
  for (let f = 0; f < 5; f++) {
    filterRow(f, cur0, null, bpp, trial[f].subarray(1));
    trial[f][0] = f;
    dpPrev[f] = deflateSync(trial[f], { level, memLevel: 8 }).length;
    back[f] = -1;
  }
  for (let y = 1; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = samples.subarray((y - 1) * stride, y * stride);
    const refAt = y * (stride + 1);
    const dict = ref.subarray(Math.max(0, refAt - BRUTE_CONTEXT), refAt);
    const costs = new Float64Array(5);
    for (let f = 0; f < 5; f++) {
      filterRow(f, cur, prev, bpp, trial[f].subarray(1));
      trial[f][0] = f;
      costs[f] = deflateSync(
        trial[f],
        dict.length === 0 ? { level, memLevel: 8 } : { level, memLevel: 8, dictionary: dict },
      ).length;
    }
    for (let f = 0; f < 5; f++) {
      let best = Infinity;
      let bestP = 0;
      for (let p = 0; p < 5; p++) {
        const v = dpPrev[p] + (p === f ? 0 : lambda);
        if (v < best) {
          best = v;
          bestP = p;
        }
      }
      dpCur[f] = costs[f] + best;
      back[y * 5 + f] = bestP;
    }
    const tmp = dpPrev;
    dpPrev = dpCur;
    dpCur = tmp;
  }
  const out = new Uint8Array(height);
  let f = 0;
  for (let k = 1; k < 5; k++) if (dpPrev[k] < dpPrev[f]) f = k;
  for (let y = height - 1; y >= 0; y--) {
    out[y] = f;
    f = back[y * 5 + f];
    if (f < 0) break;
  }
  return out;
}

/**
 * Greedy band filter: one filter type per band of `bandSize` rows, chosen
 * greedily by the real zlib cost of the band compressed after the stream
 * built so far (unlike the Viterbi, which uses a fixed reference context).
 * A band choice is more stable than a per-row greedy choice: rows inside a
 * band share character, and picking per row by local cost is noisy. Returns
 * the filter type per row. Deterministic.
 * `phaseStart` shifts the band grid: bands start at row `phaseStart`, then
 * every `bandSize` rows (the first band is rows [0, phaseStart) when
 * phaseStart > 0). Two phase starts (0 and bandSize/2) explore different
 * band alignments (dual-start multi-band search).
 */
export function bandFilters(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  bandSize: number,
  level: number,
  phaseStart = 0,
): Uint8Array {
  const stride = width * bpp;
  const out = new Uint8Array(height);
  const ref = new Uint8Array(height * (stride + 1));
  const trial = new Uint8Array(bandSize * (stride + 1));
  const dict = new Uint8Array(BRUTE_CONTEXT);
  let refLen = 0;
  // Band boundaries: [0, phaseStart) first (when phaseStart > 0), then
  // phaseStart, phaseStart + bandSize, ... .
  const bounds: number[] = [0];
  if (phaseStart > 0 && phaseStart < height) bounds.push(phaseStart);
  for (let y = phaseStart + bandSize; y < height; y += bandSize) bounds.push(y);
  bounds.push(height);
  for (let bi = 0; bi < bounds.length - 1; bi++) {
    const y0 = bounds[bi];
    const y1 = bounds[bi + 1];
    const rows = y1 - y0;
    let bestF = 0;
    let bestSize = Infinity;
    for (let f = 0; f <= 4; f++) {
      let n = 0;
      for (let y = y0; y < y1; y++) {
        trial[n++] = f;
        const cur = samples.subarray(y * stride, (y + 1) * stride);
        const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
        filterRow(f, cur, prev, bpp, trial.subarray(n, n + stride));
        n += stride;
      }
      const dictLen = Math.min(BRUTE_CONTEXT, refLen);
      dict.set(ref.subarray(refLen - dictLen, refLen));
      const size = deflateSync(
        trial.subarray(0, n),
        dictLen === 0
          ? { level, memLevel: 8 }
          : { level, memLevel: 8, dictionary: dict.subarray(0, dictLen) },
      ).length;
      if (size < bestSize) {
        bestSize = size;
        bestF = f;
      }
    }
    for (let y = y0; y < y1; y++) {
      out[y] = bestF;
      ref[refLen++] = bestF;
      const cur = samples.subarray(y * stride, (y + 1) * stride);
      const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
      filterRow(bestF, cur, prev, bpp, ref.subarray(refLen, refLen + stride));
      refLen += stride;
    }
  }
  return out;
}

/**
 * Band-mix filter search: combine a pool of full filter streams band by
 * band. For each band, the pool stream whose slice compresses smallest
 * (zlib at `level`, with the 32 KiB of already-chosen output as preset
 * dictionary) wins the band; the stream at pool index `skipIdx` (the fixed
 * Average filter, which never wins a band) is never chosen. A switch
 * penalty is charged when a band changes stream. After the pass, every
 * boundary where neighbours differ gets its cut position refined
 * coarse-to-fine (steps 6, 2, 1 over the two-band span, scored at
 * `snapLevel` with the same dictionary), so a transition lands on an
 * exact scanline instead of a band grid line. Deterministic.
 *
 * Sizing must use level 9: level-4 band costs mislead (measured on the
 * practice set — level-4 mixing loses on i001/i005/i007/i008, level-9
 * mixing wins on i002/i003/i006/i007 and i005 palette). The pool streams
 * are the form's own screened choices (fixed 0..4, minsum, pairs,
 * bigram-entropy, brute), so the mix can only add candidates the
 * screening already weighed.
 */
export function mixBandStreams(
  pool: Uint8Array[],
  skipIdx: number,
  width: number,
  height: number,
  bpp: number,
  bandRows: number,
  phaseStart: number,
  switchPenalty: number,
  level: number,
  snapLevel: number,
): Uint8Array {
  const stride = width * bpp;
  const rowBytes = stride + 1;
  const out = new Uint8Array(height * rowBytes);
  const bounds: number[] = [0];
  if (phaseStart > 0 && phaseStart < height) bounds.push(phaseStart);
  for (let y = phaseStart + bandRows; y < height; y += bandRows) bounds.push(y);
  bounds.push(height);
  const nb = bounds.length - 1;
  const picked = new Int32Array(nb);
  const bandBytes = (stream: Uint8Array, y0: number, y1: number, prefix: Uint8Array, lv: number): number => {
    const slice = stream.subarray(y0 * rowBytes, y1 * rowBytes);
    return deflateSync(
      slice,
      prefix.length > 0
        ? { level: lv, memLevel: 8, dictionary: prefix }
        : { level: lv, memLevel: 8 },
    ).length;
  };
  for (let b = 0; b < nb; b++) {
    const y0 = bounds[b];
    const y1 = bounds[b + 1];
    const off0 = y0 * rowBytes;
    const prefix = out.subarray(Math.max(0, off0 - BRUTE_CONTEXT), off0);
    let bestI = -1;
    let bestLen = Infinity;
    for (let k = 0; k < pool.length; k++) {
      if (k === skipIdx) continue;
      let len = bandBytes(pool[k], y0, y1, prefix, level);
      if (b > 0 && k !== picked[b - 1]) len += switchPenalty;
      if (len < bestLen) {
        bestLen = len;
        bestI = k;
      }
    }
    picked[b] = bestI;
    out.set(pool[bestI].subarray(off0, y1 * rowBytes), off0);
  }
  // Refine band boundaries (scanline snapping), coarse to fine.
  const span = new Uint8Array(bandRows * 2 * rowBytes);
  for (let b = 0; b < nb - 1; b++) {
    const a = picked[b];
    const c = picked[b + 1];
    if (a === c) continue;
    const yS = bounds[b];
    const yM = bounds[b + 1];
    const yE = bounds[b + 2];
    const offS = yS * rowBytes;
    const prefix = out.subarray(Math.max(0, offS - BRUTE_CONTEXT), offS);
    const spanRows = yE - yS;
    const cutSize = (cut: number): number => {
      const leftBytes = (cut - yS) * rowBytes;
      const rightBytes = (yE - cut) * rowBytes;
      if (leftBytes > 0) span.set(pool[a].subarray(yS * rowBytes, cut * rowBytes), 0);
      if (rightBytes > 0) span.set(pool[c].subarray(cut * rowBytes, yE * rowBytes), leftBytes);
      return bandBytes(span, 0, spanRows, prefix, snapLevel);
    };
    let bestCut = yM;
    let bestSize = cutSize(yM);
    for (const step of [6, 2, 1]) {
      const lo = Math.max(yS, bestCut - step * 2);
      const hi = Math.min(yE, bestCut + step * 2);
      for (let cut = lo; cut <= hi; cut += step) {
        if (cut === bestCut) continue;
        const s = cutSize(cut);
        if (s < bestSize) {
          bestSize = s;
          bestCut = cut;
        }
      }
    }
    if (bestCut !== yM) {
      if (bestCut > yS) out.set(pool[a].subarray(yS * rowBytes, bestCut * rowBytes), offS);
      if (yE > bestCut) out.set(pool[c].subarray(bestCut * rowBytes, yE * rowBytes), bestCut * rowBytes);
    }
  }
  return out;
}

/**
 * 1-row coordinate-descent polish: sweep row by row (1-2 passes); for each
 * row, try every other filter and keep it when the window of that row plus
 * the next `windowRows` rows (compressed after the preceding 32 KiB of the
 * current stream) gets smaller. The window cost captures the effect on the
 * rows below (which a single-row cost ignores), so a switch is only taken
 * when it does not harm the rows beneath it. Deterministic.
 */
export function polishRowFilters(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  rowFilters: Uint8Array,
  level: number,
  windowRows: number,
  passes: number,
): Uint8Array {
  const stride = width * bpp;
  const out = Uint8Array.from(rowFilters);
  // Current filtered stream (rebuilt when a row changes).
  let stream = filteredWithRowFilters(samples, width, height, bpp, out);
  const trial = new Uint8Array(windowRows * (stride + 1));
  const dict = new Uint8Array(BRUTE_CONTEXT);
  const windowCost = (y: number, filterAtY: number): number => {
    const y1 = Math.min(height, y + windowRows);
    let n = 0;
    for (let yy = y; yy < y1; yy++) {
      const f = yy === y ? filterAtY : out[yy];
      trial[n++] = f;
      const cur = samples.subarray(yy * stride, (yy + 1) * stride);
      const prev = yy === 0 ? null : samples.subarray((yy - 1) * stride, yy * stride);
      filterRow(f, cur, prev, bpp, trial.subarray(n, n + stride));
      n += stride;
    }
    const at = y * (stride + 1);
    const dictLen = Math.min(BRUTE_CONTEXT, at);
    dict.set(stream.subarray(at - dictLen, at));
    return deflateSync(
      trial.subarray(0, n),
      dictLen === 0
        ? { level, memLevel: 8 }
        : { level, memLevel: 8, dictionary: dict.subarray(0, dictLen) },
    ).length;
  };
  for (let pass = 0; pass < passes; pass++) {
    let changed = 0;
    for (let y = 0; y < height; y++) {
      const cur = out[y];
      const curCost = windowCost(y, cur);
      let bestF = cur;
      let bestCost = curCost;
      for (let f = 0; f <= 4; f++) {
        if (f === cur) continue;
        const c = windowCost(y, f);
        if (c < bestCost) {
          bestCost = c;
          bestF = f;
        }
      }
      if (bestF !== cur) {
        out[y] = bestF;
        changed++;
        // Rebuild the stream so later rows see the new context.
        stream = filteredWithRowFilters(samples, width, height, bpp, out);
      }
    }
    if (changed === 0) break;
  }
  return out;
}
