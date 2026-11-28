// Palette analysis and ordering for png-squeeze.
// Pure TypeScript, zero dependencies, fully deterministic (seeded PRNG only).
//
// A palette image (at most 256 colours) is written as colour type 3: one byte
// per pixel, the index into the palette. Which colour sits at which index is
// free, and it matters: the filtered bytes (and the DEFLATE stream behind
// them) compress best when neighbouring pixels hold close indices. This module
// analyses an image into its colours and orders the palette, by count, by
// luminance, and by multi-start simulated annealing + swap refinement over the
// neighbour-index cost (horizontal weight 2, vertical weight 1).
//
// FASE 8 — 16-row adaptive palette recombination: the orderings above are
// judged by a proxy (neighbour-index cost), but the real objective is
// compressed bytes. This module therefore also evaluates orderings by the
// REAL 16-row band compression size of the filter-0 index stream (zlib
// level 9, 32 KiB dictionary chaining) plus the PLTE/tRNS chunk bytes, and
// recombines the two best orderings (deterministic order-crossover + pairwise
// swap local search on the real band size). The winning ordering is only a
// candidate: the main pipeline still screens it with real filters and the
// optimal parse, and the final verdict is always the optimal IDAT size.

import { deflateSync } from 'node:zlib';

export interface Colour {
  rgba: [number, number, number, number];
  word: number;
  count: number;
}

/** A pixel's 32-bit key, built from its bytes (endianness-independent). */
export function wordOf(rgba: Uint8Array, d: number): number {
  return rgba[d] | (rgba[d + 1] << 8) | (rgba[d + 2] << 16) | (rgba[d + 3] << 24);
}

/** Whether every pixel is opaque / grey, and the colours when there are at most 256. */
export function analyse(rgba: Uint8Array): { opaque: boolean; grey: boolean; colours: Colour[] | null } {
  const n = rgba.length >>> 2;
  let opaque = true;
  let grey = true;
  const counts = new Map<number, number>();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const w = wordOf(rgba, d);
      const k = counts.get(w);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(w, 1);
      } else {
        counts.set(w, k + 1);
      }
    }
  }
  if (many) return { opaque, grey, colours: null };
  const colours: Colour[] = [];
  counts.forEach((count, word) => {
    colours.push({
      rgba: [word & 0xff, (word >>> 8) & 0xff, (word >>> 16) & 0xff, (word >>> 24) & 0xff],
      word,
      count,
    });
  });
  return { opaque, grey, colours };
}

/**
 * The one fully transparent value (grey or RGB) the image may key by tRNS
 * instead of an alpha channel: every pixel opaque or that exact value at alpha 0,
 * and no opaque pixel of the same value. Null when there is none.
 */
export function transparentKey(rgba: Uint8Array, grey: boolean): number | null {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

/** The image's samples in colour type `ct` (0, 2, 4 or 6) from its RGBA. */
export function samplesOf(rgba: Uint8Array, ct: number): Uint8Array {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

/** Palette entries in trial order: transparent first (by alpha), then by `order`. */
export function paletteOrder(colours: Colour[], order: 'count' | 'luminance'): Colour[] {
  const lum = (c: Colour): number => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  return colours.slice().sort((x, y) => {
    const ta = x.rgba[3] === 255 ? 1 : 0;
    const tb = y.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
}

/** The palette form: { plte, trns, indices } for one ordering of the colours. */
export function paletteForm(rgba: Uint8Array, colours: Colour[], order: 'count' | 'luminance'): { plte: Uint8Array; trns: Uint8Array | null; indices: Uint8Array } {
  const entries = paletteOrder(colours, order);
  return paletteFormWithOrder(rgba, entries);
}

/** The palette form for an explicit ordering of the colours. */
export function paletteFormWithOrder(rgba: Uint8Array, entries: Colour[]): { plte: Uint8Array; trns: Uint8Array | null; indices: Uint8Array } {
  const index = new Map<number, number>();
  for (let i = 0; i < entries.length; i++) index.set(entries[i].word, i);
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  for (let i = 0; i < entries.length; i++) {
    const c = entries[i];
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  }
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const indices = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) indices[i] = index.get(wordOf(rgba, d)) as number;
  return { plte, trns, indices };
}

// ---- simulated annealing palette ordering ----

/** Deterministic PRNG (mulberry32) from a fixed seed. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Entry ids per pixel (0..m-1) for a palette image, plus the entry list.
 * Entry ids are assigned in first-seen order (deterministic).
 */
export function entryIdsOf(rgba: Uint8Array, colours: Colour[]): { ids: Uint8Array; entries: Colour[] } {
  const index = new Map<number, number>();
  for (let i = 0; i < colours.length; i++) index.set(colours[i].word, i);
  const n = rgba.length >>> 2;
  const ids = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) ids[i] = index.get(wordOf(rgba, d)) as number;
  return { ids, entries: colours };
}

/**
 * Co-occurrence weights between palette entries: w[a*m+b] = total weight of
 * neighbouring pixel pairs holding entries a and b (horizontal weight 2,
 * vertical weight 1), symmetric. The ordering cost is
 *   sum over a<b of w[a][b] * |pos[a] - pos[b]|.
 */
export function cooccurrence(ids: Uint8Array, width: number, height: number, m: number): Uint32Array {
  const w = new Uint32Array(m * m);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const a = ids[row + x];
      if (x + 1 < width) {
        const b = ids[row + x + 1];
        if (a !== b) {
          w[a * m + b] += 2;
          w[b * m + a] += 2;
        }
      }
      if (y + 1 < height) {
        const b = ids[row + x + width];
        if (a !== b) {
          w[a * m + b] += 1;
          w[b * m + a] += 1;
        }
      }
    }
  }
  return w;
}

/** Cost of an ordering (order[pos] = entry, pos[entry] = position). */
export function orderCost(w: Uint32Array, m: number, pos: Int32Array): number {
  let cost = 0;
  for (let a = 0; a < m; a++) {
    for (let b = a + 1; b < m; b++) {
      const wij = w[a * m + b];
      if (wij !== 0) {
        const d = pos[a] - pos[b];
        cost += wij * (d < 0 ? -d : d);
      }
    }
  }
  return cost;
}

/**
 * Delta in ordering cost from swapping entries x and y (at positions px, py).
 * Only pairs involving x or y change; the x-y pair itself is unchanged.
 */
function swapDelta(w: Uint32Array, m: number, pos: Int32Array, x: number, y: number): number {
  const px = pos[x];
  const py = pos[y];
  let d = 0;
  for (let k = 0; k < m; k++) {
    if (k === x || k === y) continue;
    const pk = pos[k];
    const wxk = w[x * m + k];
    if (wxk !== 0) {
      const before = px - pk;
      const after = py - pk;
      d += wxk * ((after < 0 ? -after : after) - (before < 0 ? -before : before));
    }
    const wyk = w[y * m + k];
    if (wyk !== 0) {
      const before = py - pk;
      const after = px - pk;
      d += wyk * ((after < 0 ? -after : after) - (before < 0 ? -before : before));
    }
  }
  return d;
}

/**
 * Multi-start simulated annealing + swap refinement over palette orderings.
 * `starts` are initial orders (arrays of entry ids in position order).
 * Returns the best ordering found (entry ids in position order) and its cost.
 * Fixed work budget: `steps` SA steps per start, at most `refinePasses`
 * best-swap refinement passes. Fully deterministic (seeded PRNG).
 */
export function saOrder(
  w: Uint32Array,
  m: number,
  starts: number[][],
  steps: number,
  seed: number,
  refinePasses: number,
): { order: number[]; cost: number } {
  let bestOrder: number[] | null = null;
  let bestCost = Infinity;
  for (let s = 0; s < starts.length; s++) {
    const order = starts[s].slice();
    const pos = new Int32Array(m);
    for (let p = 0; p < m; p++) pos[order[p]] = p;
    let cost = orderCost(w, m, pos);
    const rand = mulberry32(seed + s * 7919);
    // Temperature scale from the starting cost: a swap typically moves the
    // cost by a small fraction of cost/m, so start there and cool to /1000.
    const t0 = Math.max(1, cost / (m * 8));
    const t1 = t0 / 1000;
    for (let step = 0; step < steps; step++) {
      const t = t0 * Math.pow(t1 / t0, step / steps);
      const i = Math.floor(rand() * m);
      let j = Math.floor(rand() * m);
      if (i === j) continue;
      const x = order[i];
      const y = order[j];
      const d = swapDelta(w, m, pos, x, y);
      if (d <= 0 || rand() < Math.exp(-d / t)) {
        order[i] = y;
        order[j] = x;
        pos[x] = j;
        pos[y] = i;
        cost += d;
      }
    }
    // Greedy swap refinement: apply the best improving swap, repeat.
    for (let pass = 0; pass < refinePasses; pass++) {
      let bestD = 0;
      let bestX = -1;
      let bestY = -1;
      for (let i = 0; i < m; i++) {
        for (let j = i + 1; j < m; j++) {
          const d = swapDelta(w, m, pos, order[i], order[j]);
          if (d < bestD) {
            bestD = d;
            bestX = i;
            bestY = j;
          }
        }
      }
      if (bestX < 0) break;
      const x = order[bestX];
      const y = order[bestY];
      order[bestX] = y;
      order[bestY] = x;
      pos[x] = bestY;
      pos[y] = bestX;
      cost += bestD;
    }
    if (cost < bestCost) {
      bestCost = cost;
      bestOrder = order;
    }
  }
  return { order: bestOrder as number[], cost: bestCost };
}

/**
 * Starting orders for the annealer: by count, by luminance, and border-first
 * (the most frequent colour on the image border at index 0, then by count).
 * Transparent entries always stay first so tRNS stays short.
 */
export function saStarts(colours: Colour[], ids: Uint8Array, width: number, height: number): number[][] {
  const m = colours.length;
  const transparentFirst = (a: Colour, b: Colour): number => {
    const ta = a.rgba[3] === 255 ? 1 : 0;
    const tb = b.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && a.rgba[3] !== b.rgba[3]) return a.rgba[3] - b.rgba[3];
    return 0;
  };
  const lum = (c: Colour): number => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  const byCount = colours
    .map((c, i) => i)
    .sort((a, b) => transparentFirst(colours[a], colours[b]) || colours[b].count - colours[a].count || a - b);
  const byLum = colours
    .map((c, i) => i)
    .sort((a, b) => transparentFirst(colours[a], colours[b]) || lum(colours[a]) - lum(colours[b]) || a - b);
  // Most frequent colour on the border (top/bottom rows, left/right columns).
  const borderCount = new Uint32Array(m);
  for (let x = 0; x < width; x++) {
    borderCount[ids[x]]++;
    borderCount[ids[(height - 1) * width + x]]++;
  }
  for (let y = 0; y < height; y++) {
    borderCount[ids[y * width]]++;
    borderCount[ids[y * width + width - 1]]++;
  }
  let borderBest = 0;
  for (let i = 1; i < m; i++) if (borderCount[i] > borderCount[borderBest]) borderBest = i;
  const borderFirst = colours
    .map((c, i) => i)
    .sort((a, b) => {
      const tf = transparentFirst(colours[a], colours[b]);
      if (tf !== 0) return tf;
      const ba = a === borderBest ? 0 : 1;
      const bb = b === borderBest ? 0 : 1;
      if (ba !== bb) return ba - bb;
      return colours[b].count - colours[a].count || a - b;
    });
  return [byCount, byLum, borderFirst];
}

// ---- FASE 8: 16-row adaptive palette recombination ----

/** PLTE + tRNS chunk bytes for an ordering (entries in position order). */
export function paletteChunkBytes(entries: Colour[]): number {
  let transparent = 0;
  for (let i = 0; i < entries.length; i++) if (entries[i].rgba[3] !== 255) transparent = i + 1;
  return 12 + entries.length * 3 + (transparent === 0 ? 0 : 12 + transparent);
}

/**
 * Real 16-row band compression size of a filter-0 index stream: the stream
 * is split into bands of `bandRows` rows; each band is compressed with zlib
 * level 9 using the preceding 32 KiB of the stream as preset dictionary.
 * This is a real compressed size, not an index-difference proxy.
 */
export function bandCompressSize(indices: Uint8Array, width: number, height: number, bandRows = 16): number {
  const rowBytes = width + 1;
  const stream = new Uint8Array(height * rowBytes);
  for (let y = 0; y < height; y++) {
    stream[y * rowBytes] = 0;
    stream.set(indices.subarray(y * width, (y + 1) * width), y * rowBytes + 1);
  }
  let total = 0;
  for (let y0 = 0; y0 < height; y0 += bandRows) {
    const y1 = Math.min(height, y0 + bandRows);
    const slice = stream.subarray(y0 * rowBytes, y1 * rowBytes);
    const dictStart = Math.max(0, y0 * rowBytes - 32768);
    const dict = stream.subarray(dictStart, y0 * rowBytes);
    total += deflateSync(
      slice,
      dict.length === 0 ? { level: 9, memLevel: 8 } : { level: 9, memLevel: 8, dictionary: dict },
    ).length;
  }
  return total;
}

/**
 * Full evaluation of one palette ordering: band compression of its index
 * stream plus the PLTE/tRNS chunk bytes the ordering implies. Lower is better.
 * `ids` are per-pixel entry ids (first-appearance order); `order` is entry
 * ids in position order; `colours` is the entry list.
 */
export function orderBandSize(
  ids: Uint8Array,
  order: number[],
  colours: Colour[],
  width: number,
  height: number,
): number {
  const m = colours.length;
  const pos = new Int32Array(m);
  for (let p = 0; p < m; p++) pos[order[p]] = p;
  const indices = new Uint8Array(ids.length);
  for (let i = 0; i < ids.length; i++) indices[i] = pos[ids[i]];
  const entries = order.map((e) => colours[e]);
  return bandCompressSize(indices, width, height, 16) + paletteChunkBytes(entries);
}

/** Deterministic order-crossover (OX): fixed cuts at m/3 and 2m/3. */
export function recombineOrders(orderA: number[], orderB: number[]): number[] {
  const m = orderA.length;
  const c1 = Math.floor(m / 3);
  const c2 = Math.floor((2 * m) / 3);
  const child = new Array<number>(m).fill(-1);
  const used = new Uint8Array(m);
  for (let p = c1; p < c2; p++) {
    child[p] = orderA[p];
    used[orderA[p]] = 1;
  }
  let q = c2;
  for (let k = 0; k < m; k++) {
    const e = orderB[(c2 + k) % m];
    if (used[e] === 0) {
      child[q % m] = e;
      used[e] = 1;
      q++;
    }
  }
  return child;
}

/**
 * Pairwise swap local search on the REAL band size, restricted to swaps of
 * ADJACENT positions (the classic 2-opt move for linear arrangements):
 * repeatedly apply the best improving adjacent swap until none improves
 * (max 4 passes). Adjacent-only keeps the search affordable (m-1 pairs
 * per pass instead of m*(m-1)/2) while capturing most of the gain — the
 * full-pairwise search measured ~80 s per image for ~20 B, which the 60 s
 * budget cannot afford. Deterministic (fixed scan order).
 */
export function swapRefineBand(
  ids: Uint8Array,
  order: number[],
  colours: Colour[],
  width: number,
  height: number,
  maxPasses = 4,
): { order: number[]; size: number } {
  const m = order.length;
  let cur = order.slice();
  let curSize = orderBandSize(ids, cur, colours, width, height);
  for (let pass = 0; pass < maxPasses; pass++) {
    let bestD = 0;
    let bestI = -1;
    for (let i = 0; i + 1 < m; i++) {
      const trial = cur.slice();
      const t = trial[i];
      trial[i] = trial[i + 1];
      trial[i + 1] = t;
      const s = orderBandSize(ids, trial, colours, width, height);
      if (s - curSize < bestD) {
        bestD = s - curSize;
        bestI = i;
      }
    }
    if (bestI < 0) break;
    const t = cur[bestI];
    cur[bestI] = cur[bestI + 1];
    cur[bestI + 1] = t;
    curSize += bestD;
  }
  return { order: cur, size: curSize };
}

/**
 * FASE 8 palette driver: build the 5 deterministic initial orderings
 * (first-appearance, frequency, luminance, border-edge index-0, multi-start
 * 2D spatial-adjacency 2-opt TSP via saOrder), evaluate ALL of them by the
 * real 16-row band size, recombine the best two (OX + swap refinement on
 * the band size), and return the winning ordering as Colour entries in
 * position order. The winner is only a candidate for the main pipeline
 * (which still screens filters and the optimal parse); the final verdict
 * is always the optimal IDAT size.
 */
export function bestPaletteOrder(
  rgba: Uint8Array,
  colours: Colour[],
  width: number,
  height: number,
  swapPasses = 4,
): { entries: Colour[]; size: number; name: string } {
  const m = colours.length;
  const { ids } = entryIdsOf(rgba, colours);
  const [byCount, byLum, borderFirst] = saStarts(colours, ids, width, height);
  const firstAppearance = colours.map((_, i) => i);
  const w = cooccurrence(ids, width, height, m);
  const tsp = saOrder(w, m, [byCount, byLum, borderFirst], 8000, 1234567, 3).order;
  const candidates: Array<{ order: number[]; name: string }> = [
    { order: firstAppearance, name: 'first-appearance' },
    { order: byCount, name: 'frequency' },
    { order: byLum, name: 'luminance' },
    { order: borderFirst, name: 'border-edge' },
    { order: tsp, name: 'tsp-2opt' },
  ];
  let best: { order: number[]; size: number; name: string } | null = null;
  const ranked: Array<{ order: number[]; size: number; name: string }> = [];
  for (const c of candidates) {
    const size = orderBandSize(ids, c.order, colours, width, height);
    ranked.push({ order: c.order, size, name: c.name });
    if (best === null || size < best.size) best = { order: c.order, size, name: c.name };
  }
  // Recombine the best two distinct orderings (ranked by the sizes above,
  // not re-evaluated). Deterministic order-crossover + pairwise-swap local
  // search on the REAL band size; the winner is the smallest by band size.
  // swapPasses=0 skips the (expensive) swap refinement — used by the
  // pure-TS fallback, where the CPU budget cannot afford it.
  ranked.sort((a, b) => a.size - b.size);
  const parentA = ranked[0].order;
  const parentB = ranked[1].order;
  const child = recombineOrders(parentA, parentB);
  const childSize = orderBandSize(ids, child, colours, width, height);
  const cands = [{ order: child, size: childSize, name: 'recombined' }];
  if (swapPasses > 0) {
    const refined = swapRefineBand(ids, child, colours, width, height, swapPasses);
    cands.push({ order: refined.order, size: refined.size, name: 'recombined+swap' });
  }
  for (const c of cands) {
    if (c.size < best!.size) best = c;
  }
  return { entries: best!.order.map((e) => colours[e]), size: best!.size, name: best!.name };
}
