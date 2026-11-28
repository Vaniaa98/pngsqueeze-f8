// Runtime Exact-Slope Budget Allocator.
//
// Points are earned per byte saved, and a byte saved on one image is worth more
// than a byte saved on another: points = 1000 * (floor - bytes) / (floor - target)
// with floor = 2 * scale and target = scale / 2, so one byte is worth
//   slope = 1000 / (floor - target) = 1000 / (1.5 * scale_bytes)  points.
// This module measures a cheap scale proxy per image (zlib level 6 over the
// filter-0 RGBA scanlines) and turns it into a slope and an effort tier, so the
// program spends its fixed work budget where a byte buys the most points.
// Everything here is deterministic: no clock, no randomness.
import { deflateSync } from 'node:zlib';

/** Raw scanlines of `samples` (height rows of width*bpp), each behind filter byte 0. */
export function filter0Raw(samples: Uint8Array, width: number, height: number, bpp: number): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  for (let y = 0; y < height; y++) raw.set(samples.subarray(y * stride, (y + 1) * stride), y * (stride + 1) + 1);
  return raw;
}

/** Scale proxy: zlib level-6 bytes of the filter-0 RGBA scanlines. */
export function scaleBytesProxy(rgba: Uint8Array, width: number, height: number): number {
  return deflateSync(filter0Raw(rgba, width, height, 4), { level: 6 }).length;
}

/** Exact points-per-byte slope for a scale of `scaleBytes` bytes. */
export function slopeOf(scaleBytes: number): number {
  return 1000 / (1.5 * scaleBytes);
}

/** Effort tier by slope: high >= 0.02, mid >= 0.008, low below that. */
export type Effort = 'high' | 'mid' | 'low';

export function effortOf(slope: number): Effort {
  if (slope >= 0.02) return 'high';
  if (slope >= 0.008) return 'mid';
  return 'low';
}

/** Normalised budget shares (summing to 1) proportional to slope. */
export function budgetShares(slopes: number[]): number[] {
  let sum = 0;
  for (const s of slopes) sum += s;
  return slopes.map((s) => s / sum);
}
