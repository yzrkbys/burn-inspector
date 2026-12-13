/**
 * Pure CPU reference & utility functions for chromatic stripe / AI burn inspection and removal,
 * with per-pixel spatial hybrid adaptation (8-directional ink-enclosure ray-cast + luma decoupling +
 * cross-bilateral cloud guard + horizontal stripe anisotropy selectivity).
 * Shared between Web Worker CPU fallback and Node.js unit tests.
 */

export const STYLE_MODES = Object.freeze({
  HYBRID: 'hybrid',
  ANIME_CEL: 'anime-cel',
  ILLUSTRATION_WATERCOLOR: 'illustration-watercolor',
  OIL_IMPASTO: 'oil-impasto',
  PHOTOREAL: 'photoreal',
});

/**
 * Resolves the two endpoint parameter regimes (cel endpoint vs painterly/photo/cloud endpoint)
 * for a given `styleMode`. In `hybrid` mode, each pixel interpolates smoothly between
 * `bgProfile` (when `celScore == 0`) and `celProfile` (when `celScore == 1`), modulated by local 2D texture.
 */
export function resolveStyleEndpoints(styleMode = STYLE_MODES.HYBRID, lumaSigma = 5.5) {
  const celEndpoint = {
    lumaPreserve: 0.06,
    chromaGuideLumaSigma: lumaSigma,
    stripeSelectivity: 0.0,
  };

  if (styleMode === STYLE_MODES.ANIME_CEL) {
    return {
      useSpatialRayCast: false,
      fixedCelScore: 1.0,
      celEndpoint: { lumaPreserve: 0.0, chromaGuideLumaSigma: lumaSigma, stripeSelectivity: 0.0 },
      bgEndpoint: { lumaPreserve: 0.0, chromaGuideLumaSigma: lumaSigma, stripeSelectivity: 0.0 },
    };
  }
  if (styleMode === STYLE_MODES.ILLUSTRATION_WATERCOLOR) {
    const ep = {
      lumaPreserve: 0.94,
      chromaGuideLumaSigma: Math.min(lumaSigma, 2.9),
      stripeSelectivity: 0.58,
    };
    return { useSpatialRayCast: false, fixedCelScore: 0.0, celEndpoint, bgEndpoint: ep };
  }
  if (styleMode === STYLE_MODES.OIL_IMPASTO) {
    const ep = {
      lumaPreserve: 1.0,
      chromaGuideLumaSigma: Math.min(lumaSigma, 3.4),
      stripeSelectivity: 0.78,
    };
    return { useSpatialRayCast: false, fixedCelScore: 0.0, celEndpoint, bgEndpoint: ep };
  }
  if (styleMode === STYLE_MODES.PHOTOREAL) {
    const ep = {
      lumaPreserve: 0.95,
      chromaGuideLumaSigma: Math.min(lumaSigma, 2.8),
      stripeSelectivity: 0.68,
    };
    return { useSpatialRayCast: false, fixedCelScore: 0.0, celEndpoint, bgEndpoint: ep };
  }

  // Default: STYLE_MODES.HYBRID — per-pixel spatial interpolation between Cel Subject and Cloud/Detail-Safe BG
  return {
    useSpatialRayCast: true,
    fixedCelScore: 0.0,
    celEndpoint,
    bgEndpoint: {
      lumaPreserve: 0.93,
      chromaGuideLumaSigma: Math.min(lumaSigma, 2.8),
      stripeSelectivity: 0.62,
    },
  };
}

export function renderZeroFilterLevels(srcRgba, width, height, refRgb, gain = 15) {
  const pixelCount = width * height;
  const out = new Uint8ClampedArray(pixelCount * 4);
  const r0 = refRgb[0];
  const g0 = refRgb[1];
  const b0 = refRgb[2];

  for (let i = 0; i < pixelCount; i++) {
    const o = i * 4;
    out[o] = (srcRgba[o] - r0) * gain + 128;
    out[o + 1] = (srcRgba[o + 1] - g0) * gain + 128;
    out[o + 2] = (srcRgba[o + 2] - b0) * gain + 128;
    out[o + 3] = srcRgba[o + 3];
  }
  return out;
}

export function renderSineBandingCheck(srcRgba, width, height, period = 10) {
  const pixelCount = width * height;
  const out = new Uint8ClampedArray(pixelCount * 4);
  const freq = (2 * Math.PI) / Math.max(2, period);

  for (let i = 0; i < pixelCount; i++) {
    const o = i * 4;
    const lum = 0.299 * srcRgba[o] + 0.587 * srcRgba[o + 1] + 0.114 * srcRgba[o + 2];
    const v = (Math.sin(lum * freq) * 0.5 + 0.5) * 255;
    out[o] = v;
    out[o + 1] = v;
    out[o + 2] = v;
    out[o + 3] = srcRgba[o + 3];
  }
  return out;
}

export function samplePatchMedianRgb(srcRgba, width, height, cx, cy, halfBox = 12) {
  const x1 = Math.max(0, Math.round(cx) - halfBox);
  const y1 = Math.max(0, Math.round(cy) - halfBox);
  const x2 = Math.min(width - 1, Math.round(cx) + halfBox);
  const y2 = Math.min(height - 1, Math.round(cy) + halfBox);

  const rs = [];
  const gs = [];
  const bs = [];
  const cIdx =
    (Math.min(height - 1, Math.max(0, Math.round(cy))) * width +
      Math.min(width - 1, Math.max(0, Math.round(cx)))) *
    4;
  const cr = srcRgba[cIdx];
  const cg = srcRgba[cIdx + 1];
  const cb = srcRgba[cIdx + 2];

  for (let y = y1; y <= y2; y++) {
    for (let x = x1; x <= x2; x++) {
      const o = (y * width + x) * 4;
      const dr = Math.abs(srcRgba[o] - cr);
      const dg = Math.abs(srcRgba[o + 1] - cg);
      const db = Math.abs(srcRgba[o + 2] - cb);
      if (dr < 18 && dg < 18 && db < 18) {
        rs.push(srcRgba[o]);
        gs.push(srcRgba[o + 1]);
        bs.push(srcRgba[o + 2]);
      }
    }
  }
  if (rs.length === 0) return [cr, cg, cb];
  rs.sort((a, b) => a - b);
  gs.sort((a, b) => a - b);
  bs.sort((a, b) => a - b);
  const mid = rs.length >> 1;
  return [rs[mid], gs[mid], bs[mid]];
}

/**
 * Flood-fills border-connected flat background pixels within tolerance of corner median color,
 * removing rectangular patch-stitching tonal steps (like the vertical seam in Sakura).
 */
export function flattenConnectedBackground(rgba, width, height, tolerance = 16) {
  const out = new Uint8ClampedArray(rgba);
  const corners = [
    samplePatchMedianRgb(rgba, width, height, 8, 8, 6),
    samplePatchMedianRgb(rgba, width, height, width - 9, 8, 6),
    samplePatchMedianRgb(rgba, width, height, width - 9, height - 9, 6),
  ];
  const rs = corners.map((c) => c[0]).sort((a, b) => a - b);
  const gs = corners.map((c) => c[1]).sort((a, b) => a - b);
  const bs = corners.map((c) => c[2]).sort((a, b) => a - b);
  const bgR = rs[1];
  const bgG = gs[1];
  const bgB = bs[1];

  const pixelCount = width * height;
  const visited = new Uint8Array(pixelCount);
  const queue = new Int32Array(pixelCount);
  let head = 0;
  let tail = 0;

  const tryPush = (idx) => {
    if (visited[idx]) return;
    const o = idx * 4;
    const dr = Math.abs(rgba[o] - bgR);
    const dg = Math.abs(rgba[o + 1] - bgG);
    const db = Math.abs(rgba[o + 2] - bgB);
    if (dr <= tolerance && dg <= tolerance && db <= tolerance) {
      visited[idx] = 1;
      queue[tail++] = idx;
    }
  };

  for (let x = 0; x < width; x++) {
    tryPush(x);
    tryPush((height - 1) * width + x);
  }
  for (let y = 0; y < height; y++) {
    tryPush(y * width);
    tryPush(y * width + (width - 1));
  }

  while (head < tail) {
    const idx = queue[head++];
    const x = idx % width;
    const y = (idx / width) | 0;
    if (x > 0) tryPush(idx - 1);
    if (x + 1 < width) tryPush(idx + 1);
    if (y > 0) tryPush(idx - width);
    if (y + 1 < height) tryPush(idx + width);
  }

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      if (!visited[idx]) continue;
      let neighborNonBg = false;
      if (x > 0 && !visited[idx - 1]) neighborNonBg = true;
      else if (x + 1 < width && !visited[idx + 1]) neighborNonBg = true;
      else if (y > 0 && !visited[idx - width]) neighborNonBg = true;
      else if (y + 1 < height && !visited[idx + width]) neighborNonBg = true;

      if (!neighborNonBg) {
        const o = idx * 4;
        out[o] = bgR;
        out[o + 1] = bgG;
        out[o + 2] = bgB;
      }
    }
  }
  return out;
}

function hash01(x, y, c) {
  let h = (x * 374761393 + y * 668265263 + c * 1442695041) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

/**
 * Computes 2D horizontal-structure detail retention percentage (0..100%).
 * Measures horizontal local luma gradients (which reflect real 2D detail like clouds, leaves,
 * brushstrokes, paper grain, and line art while remaining invariant to 1D horizontal stripe removal!).
 */
export function computeDetailRetention(origRgba, cleanedRgba, width, height) {
  if (width < 8 || height < 4) return 100;
  let sumOrig = 0;
  let sumKept = 0;
  const stepY = Math.max(1, Math.floor(height / 360));
  const stepX = Math.max(1, Math.floor(width / 360));

  for (let y = 1; y < height - 1; y += stepY) {
    const row = y * width;
    for (let x = 3; x < width - 3; x += stepX) {
      const iL2 = (row + x - 2) * 4;
      const iR2 = (row + x + 2) * 4;
      const oL = 0.299 * origRgba[iL2] + 0.587 * origRgba[iL2 + 1] + 0.114 * origRgba[iL2 + 2];
      const oR = 0.299 * origRgba[iR2] + 0.587 * origRgba[iR2 + 1] + 0.114 * origRgba[iR2 + 2];
      const origStruct = Math.abs(oR - oL);
      if (origStruct < 1.5) continue; // Ignore sub-LSB dither floor

      const cL = 0.299 * cleanedRgba[iL2] + 0.587 * cleanedRgba[iL2 + 1] + 0.114 * cleanedRgba[iL2 + 2];
      const cR = 0.299 * cleanedRgba[iR2] + 0.587 * cleanedRgba[iR2 + 1] + 0.114 * cleanedRgba[iR2 + 2];
      const cleanStruct = Math.abs(cR - cL);

      sumOrig += origStruct;
      sumKept += Math.min(origStruct, cleanStruct);
    }
  }
  if (sumOrig <= 1e-5) return 100;
  return Number(Math.min(100, (sumKept / sumOrig) * 100).toFixed(1));
}

/**
 * Computes flat-area chromatic noise and horizontal stripe oscillation metrics.
 */
export function computeBurnMetrics(rgba, width, height) {
  let localChromaStdSum = 0;
  let horizStripeEnergy = 0;
  let validPatchCount = 0;

  const tile = 24;
  for (let ty = 0; ty + tile < height; ty += tile) {
    for (let tx = 0; tx + tile < width; tx += tile) {
      let minY = 255;
      let maxY = 0;
      let rgSum = 0, rgSum2 = 0;
      let bgSum = 0, bgSum2 = 0;
      const rowRg = new Float32Array(tile);

      for (let dy = 0; dy < tile; dy++) {
        let rRow = 0;
        for (let dx = 0; dx < tile; dx++) {
          const o = ((ty + dy) * width + (tx + dx)) * 4;
          const lum = 0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2];
          if (lum < minY) minY = lum;
          if (lum > maxY) maxY = lum;
          const rg = rgba[o] - rgba[o + 1];
          const bg = rgba[o + 2] - rgba[o + 1];
          rgSum += rg;
          rgSum2 += rg * rg;
          bgSum += bg;
          bgSum2 += bg * bg;
          rRow += rg;
        }
        rowRg[dy] = rRow / tile;
      }

      if (maxY - minY < 9) {
        const n = tile * tile;
        const varRg = Math.max(0, rgSum2 / n - (rgSum / n) ** 2);
        const varBg = Math.max(0, bgSum2 / n - (bgSum / n) ** 2);
        localChromaStdSum += Math.sqrt(varRg + varBg);

        let osc = 0;
        for (let dy = 0; dy < tile - 8; dy++) {
          const d = rowRg[dy + 8] - rowRg[dy];
          osc += d * d;
        }
        horizStripeEnergy += Math.sqrt(osc / (tile - 8));
        validPatchCount++;
      }
    }
  }

  const chromaStd = validPatchCount > 0 ? localChromaStdSum / validPatchCount : 0;
  const stripeScore = validPatchCount > 0 ? horizStripeEnergy / validPatchCount : 0;
  return {
    chromaStd: Number(chromaStd.toFixed(3)),
    stripeScore: Number(stripeScore.toFixed(3)),
  };
}

const RAY_DIRS = [
  [1, 0], [-1, 0], [0, 1], [0, -1],
  [1, 1], [-1, 1], [1, -1], [-1, -1],
];

/**
 * Computes per-pixel Spatial Cel-Enclosure Score `celScore[idx] in [0, 1]` using an
 * 8-directional ink-enclosure ray-cast:
 *  - `1.0` => Interior of an ink-outlined flat cel-shaded subject (character face, blouse, clothes)
 *  - `0.0` => Open / lineless background (clouds, sky gradients, watercolor, oil impasto, photo)
 *
 * Uses a resolution-scaled ray stride (with 3x3 dilated ink walls so stepped rays never jump over
 * 1px line art!) to maintain fast, scale-consistent O(N) runtime up to 4K.
 */
export function computeSpatialCelMap(Y, width, height) {
  const n = width * height;
  const rawInk = new Uint8Array(n);

  for (let y = 2; y < height - 2; y++) {
    const row = y * width;
    for (let x = 2; x < width - 2; x++) {
      const idx = row + x;
      const c = Y[idx];
      const darkH = Y[idx - 2] - c > 18 && Y[idx + 2] - c > 18;
      const darkV = Y[idx - 2 * width] - c > 18 && Y[idx + 2 * width] - c > 18;
      const sharpStep =
        c < 75 &&
        Math.abs(Y[idx + 1] - Y[idx - 1]) + Math.abs(Y[idx + width] - Y[idx - width]) > 38;
      if (darkH || darkV || sharpStep) {
        rawInk[idx] = 1;
      }
    }
  }

  const rayStep = Math.max(1, Math.min(4, Math.round(Math.min(width, height) / 260)));
  // Dilate ink walls by (rayStep - 1) so stepped rays cannot jump over thin 1px outlines
  let isInk = rawInk;
  if (rayStep > 1) {
    const dil = new Uint8Array(n);
    const r = Math.min(2, rayStep - 1);
    for (let y = r; y < height - r; y++) {
      for (let x = r; x < width - r; x++) {
        if (!rawInk[y * width + x]) continue;
        for (let dy = -r; dy <= r; dy++) {
          const rb = (y + dy) * width;
          for (let dx = -r; dx <= r; dx++) {
            dil[rb + x + dx] = 1;
          }
        }
      }
    }
    isInk = dil;
  }

  const maxReachPx = Math.round(Math.min(width, height) * 0.45);
  const maxSteps = Math.max(16, Math.min(96, Math.ceil(maxReachPx / rayStep)));
  const celScore = new Float32Array(n);

  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 1; x < width - 1; x++) {
      const idx = row + x;
      if (rawInk[idx]) {
        celScore[idx] = 0;
        continue;
      }
      const c0 = Y[idx];
      const hSpan = Math.min(3, x, width - 1 - x);
      const hDiff = Math.abs(Y[idx + hSpan] - Y[idx - hSpan]);
      if (hDiff > 4.5) {
        celScore[idx] = 0;
        continue;
      }

      let enclosedDirs = 0;
      for (let d = 0; d < 8; d++) {
        const dx = RAY_DIRS[d][0] * rayStep;
        const dy = RAY_DIRS[d][1] * rayStep;
        let rx = x;
        let ry = y;
        let hitInk = false;
        for (let s = 1; s <= maxSteps; s++) {
          rx += dx;
          ry += dy;
          if (rx < 0 || rx >= width || ry < 0 || ry >= height) break;
          const rIdx = ry * width + rx;
          if (isInk[rIdx]) {
            hitInk = true;
            break;
          }
          if (Math.abs(Y[rIdx] - c0) > 11.0) {
            break;
          }
        }
        if (hitInk) enclosedDirs++;
      }

      celScore[idx] = Math.min(1, Math.max(0, (enclosedDirs - 3.5) / 2.5));
    }
  }
  return celScore;
}

/**
 * Full CPU implementation of the style-adaptive & spatially hybrid edge/detail-preserving
 * bilateral analyzer & cleanser. Matches the WebGPU compute shader math closely.
 */
export function runBilateralCpu(srcRgba, width, height, options = {}) {
  const {
    radius = 32,
    stride = 4,
    lumaSigma = 5.5,
    chromaSigma = 5.5,
    lumaBoost = 14.0,
    chromaBoost = 24.0,
    dither = true,
    flattenBg = false,
    bgTolerance = 16,
    passes = 1,
    cleanOnly = false,
    styleMode = STYLE_MODES.HYBRID,
  } = options;

  const endpoints = resolveStyleEndpoints(styleMode, lumaSigma);
  const totalPasses = Math.max(1, Math.min(3, Math.round(passes)));

  // Precompute Spatial Cel Map once on the input luminance field
  const pixelCount = width * height;
  const origY = new Float32Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) {
    const o = i * 4;
    origY[i] = 0.299 * srcRgba[o] + 0.587 * srcRgba[o + 1] + 0.114 * srcRgba[o + 2];
  }
  const celMap = endpoints.useSpatialRayCast ? computeSpatialCelMap(origY, width, height) : null;

  let celPixelAccum = 0;
  if (celMap) {
    for (let i = 0; i < pixelCount; i++) {
      if (celMap[i] >= 0.5) celPixelAccum++;
    }
  } else if (endpoints.fixedCelScore >= 0.5) {
    celPixelAccum = pixelCount;
  }
  const celAreaPct = Number(((celPixelAccum / Math.max(1, pixelCount)) * 100).toFixed(1));

  const runSinglePass = (inRgba, applyDither, buildMaps) => {
    const Y = new Float32Array(pixelCount);
    const Cb = new Float32Array(pixelCount);
    const Cr = new Float32Array(pixelCount);

    for (let i = 0; i < pixelCount; i++) {
      const o = i * 4;
      const r = inRgba[o];
      const g = inRgba[o + 1];
      const b = inRgba[o + 2];
      Y[i] = 0.299 * r + 0.587 * g + 0.114 * b;
      Cb[i] = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0;
      Cr[i] = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0;
    }

    let sY = null;
    let sCb = null;
    let sCr = null;
    if (buildMaps) {
      sY = new Float32Array(pixelCount);
      sCb = new Float32Array(pixelCount);
      sCr = new Float32Array(pixelCount);
      for (let y = 0; y < height; y++) {
        const ym = Math.max(0, y - 1);
        const yp = Math.min(height - 1, y + 1);
        for (let x = 0; x < width; x++) {
          const xm = Math.max(0, x - 1);
          const xp = Math.min(width - 1, x + 1);
          const i00 = ym * width + xm, i01 = ym * width + x, i02 = ym * width + xp;
          const i10 = y * width + xm,  i11 = y * width + x,  i12 = y * width + xp;
          const i20 = yp * width + xm, i21 = yp * width + x, i22 = yp * width + xp;
          sY[i11] = (Y[i00] + 2*Y[i01] + Y[i02] + 2*Y[i10] + 4*Y[i11] + 2*Y[i12] + Y[i20] + 2*Y[i21] + Y[i22]) * 0.0625;
          sCb[i11] = (Cb[i00] + 2*Cb[i01] + Cb[i02] + 2*Cb[i10] + 4*Cb[i11] + 2*Cb[i12] + Cb[i20] + 2*Cb[i21] + Cb[i22]) * 0.0625;
          sCr[i11] = (Cr[i00] + 2*Cr[i01] + Cr[i02] + 2*Cr[i10] + 4*Cr[i11] + 2*Cr[i12] + Cr[i20] + 2*Cr[i21] + Cr[i22]) * 0.0625;
        }
      }
    }

    const inv2YL2 = 1.0 / (2.0 * lumaSigma * lumaSigma);
    const inv2C2 = 1.0 / (2.0 * chromaSigma * chromaSigma);
    const spatialSigma = radius * 0.7;
    const inv2S2 = 1.0 / (2.0 * spatialSigma * spatialSigma);

    const offsets = [];
    for (let d = -radius; d <= radius; d += stride) offsets.push(d);
    const nOff = offsets.length;
    const spatialWeights = new Float32Array(nOff * nOff);
    for (let iy = 0; iy < nOff; iy++) {
      for (let ix = 0; ix < nOff; ix++) {
        const dy = offsets[iy];
        const dx = offsets[ix];
        spatialWeights[iy * nOff + ix] = Math.exp(-(dx * dx + dy * dy) * inv2S2);
      }
    }

    const cleaned = new Uint8ClampedArray(pixelCount * 4);
    const naturalBoost = buildMaps ? new Uint8ClampedArray(pixelCount * 4) : null;
    const isolatedMap = buildMaps ? new Uint8ClampedArray(pixelCount * 4) : null;
    const regimeMap = buildMaps ? new Uint8ClampedArray(pixelCount * 4) : null;

    const { celEndpoint, bgEndpoint, fixedCelScore } = endpoints;

    for (let y = 0; y < height; y++) {
      const ym1 = Math.max(0, y - 1);
      const yp1 = Math.min(height - 1, y + 1);
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        const cY = Y[idx];
        const cCb = Cb[idx];
        const cCr = Cr[idx];

        let yMin = 255.0;
        let yMax = 0.0;
        const xm1 = Math.max(0, x - 1);
        const xp1 = Math.min(width - 1, x + 1);
        for (let yy = ym1; yy <= yp1; yy++) {
          const rowOff = yy * width;
          for (let xx = xm1; xx <= xp1; xx++) {
            const v = Y[rowOff + xx];
            if (v < yMin) yMin = v;
            if (v > yMax) yMax = v;
          }
        }
        const localRange = yMax - yMin;
        const edgeProtect = Math.min(1.0, Math.max(0.0, (localRange - 8.0) / 10.0));

        const cel = celMap ? celMap[idx] : fixedCelScore;
        // Local micro-relief boost inside non-cel zones (extra protection on oil impasto / heavy foliage)
        const reliefBoost = (1.0 - cel) * Math.min(1.0, Math.max(0.0, (localRange - 2.5) / 6.0));
        const lumaPreserve = Math.min(
          1.0,
          bgEndpoint.lumaPreserve * (1.0 - cel) + celEndpoint.lumaPreserve * cel + reliefBoost * 0.07
        );
        const chromaGuideSigma =
          bgEndpoint.chromaGuideLumaSigma * (1.0 - cel) + celEndpoint.chromaGuideLumaSigma * cel;
        const stripeSelectivity = Math.min(
          0.85,
          bgEndpoint.stripeSelectivity * (1.0 - cel) + celEndpoint.stripeSelectivity * cel + reliefBoost * 0.14
        );
        const inv2CL2 = 1.0 / (2.0 * chromaGuideSigma * chromaGuideSigma);

        // Horizontal vs Vertical Chroma Anisotropy Gate (luma-affinity weighted so nearby dark line art
        // or silhouette boundaries never poison vHoriz and leave residual stripes along hair/crease edges!):
        let stripeGate = 1.0;
        if (stripeSelectivity > 0.005) {
          let vHoriz = 0.0;
          let wHoriz = 0.0;
          let vVert = 0.0;
          let wVert = 0.0;
          for (let k = -12; k <= 12; k += 4) {
            if (k === 0) continue;
            const hx = Math.max(0, Math.min(width - 1, x + k));
            const hIdx = y * width + hx;
            const hdY = Y[hIdx] - cY;
            const hw = Math.exp(-(hdY * hdY) * 0.008);
            const hdCb = Cb[hIdx] - cCb;
            const hdCr = Cr[hIdx] - cCr;
            vHoriz += (hdCb * hdCb + hdCr * hdCr) * hw;
            wHoriz += hw;

            const vy = Math.max(0, Math.min(height - 1, y + k));
            const vIdx = vy * width + x;
            const vdY = Y[vIdx] - cY;
            const vw = Math.exp(-(vdY * vdY) * 0.008);
            const vdCb = Cb[vIdx] - cCb;
            const vdCr = Cr[vIdx] - cCr;
            vVert += (vdCb * vdCb + vdCr * vdCr) * vw;
            wVert += vw;
          }
          const meanH = wHoriz > 0.2 ? vHoriz / wHoriz : 0.0;
          const meanV = wVert > 0.2 ? vVert / wVert : 0.0;
          const anisoRatio = (meanV + 0.15) / (meanH * 1.35 + meanV + 0.25);
          const dirWeight = Math.min(1.0, Math.max(0.0, (anisoRatio - 0.32) / 0.33));
          stripeGate = 1.0 - stripeSelectivity * (1.0 - dirWeight);
        }

        let accY = 0.0;
        let wSumY = 0.0;
        let accCb = 0.0;
        let accCr = 0.0;
        let wSumC = 0.0;

        for (let iy = 0; iy < nOff; iy++) {
          let ny = y + offsets[iy];
          if (ny < 0) ny = -ny;
          else if (ny >= height) ny = 2 * height - 2 - ny;
          ny = Math.max(0, Math.min(height - 1, ny));
          const rowBase = ny * width;

          for (let ix = 0; ix < nOff; ix++) {
            let nx = x + offsets[ix];
            if (nx < 0) nx = -nx;
            else if (nx >= width) nx = 2 * width - 2 - nx;
            nx = Math.max(0, Math.min(width - 1, nx));

            const nIdx = rowBase + nx;
            const dY = Y[nIdx] - cY;
            const dCb = Cb[nIdx] - cCb;
            const dCr = Cr[nIdx] - cCr;
            const dChroma2 = (dCb * dCb + dCr * dCr) * inv2C2;
            const sw = spatialWeights[iy * nOff + ix];

            const expY = -(dY * dY) * inv2YL2 - dChroma2;
            if (expY > -14.0) {
              const wy = sw * Math.exp(expY);
              accY += Y[nIdx] * wy;
              wSumY += wy;
            }

            const expC = -(dY * dY) * inv2CL2 - dChroma2;
            if (expC > -14.0) {
              const wc = sw * Math.exp(expC);
              accCb += Cb[nIdx] * wc;
              accCr += Cr[nIdx] * wc;
              wSumC += wc;
            }
          }
        }

        const baseY = wSumY > 1e-8 ? accY / wSumY : cY;
        const baseCb = wSumC > 1e-8 ? accCb / wSumC : cCb;
        const baseCr = wSumC > 1e-8 ? accCr / wSumC : cCr;

        const yKeep = Math.max(edgeProtect, lumaPreserve);
        const cCleanWeight = (1.0 - edgeProtect) * stripeGate;

        const finY = baseY * (1.0 - yKeep) + cY * yKeep;
        const finCb = cCb + (baseCb - cCb) * cCleanWeight;
        const finCr = cCr + (baseCr - cCr) * cCleanWeight;

        let cleanR = finY + 1.402 * (finCr - 128.0);
        let cleanG = finY - 0.344136 * (finCb - 128.0) - 0.714136 * (finCr - 128.0);
        let cleanB = finY + 1.772 * (finCb - 128.0);

        if (applyDither && edgeProtect < 0.5) {
          cleanR += (hash01(x, y, 0) - hash01(x, y, 3)) * 0.45;
          cleanG += (hash01(x, y, 1) - hash01(x, y, 4)) * 0.45;
          cleanB += (hash01(x, y, 2) - hash01(x, y, 5)) * 0.45;
        }

        const o = idx * 4;
        const alpha = inRgba[o + 3];
        cleaned[o] = Math.round(cleanR);
        cleaned[o + 1] = Math.round(cleanG);
        cleaned[o + 2] = Math.round(cleanB);
        cleaned[o + 3] = alpha;

        if (buildMaps) {
          const resY = sY[idx] - baseY;
          const resCb = sCb[idx] - baseCb;
          const resCr = sCr[idx] - baseCr;

          const bstY = baseY + resY * lumaBoost;
          const bstCb = baseCb + resCb * chromaBoost;
          const bstCr = baseCr + resCr * chromaBoost;
          naturalBoost[o] = bstY + 1.402 * (bstCr - 128.0);
          naturalBoost[o + 1] = bstY - 0.344136 * (bstCb - 128.0) - 0.714136 * (bstCr - 128.0);
          naturalBoost[o + 2] = bstY + 1.772 * (bstCb - 128.0);
          naturalBoost[o + 3] = alpha;

          const ctxY = 128.0 + (cY - 128.0) * 0.18 + resY * (lumaBoost * 1.15);
          const mapCb = 128.0 + resCb * (chromaBoost * 1.15);
          const mapCr = 128.0 + resCr * (chromaBoost * 1.15);
          isolatedMap[o] = ctxY + 1.402 * (mapCr - 128.0);
          isolatedMap[o + 1] = ctxY - 0.344136 * (mapCb - 128.0) - 0.714136 * (mapCr - 128.0);
          isolatedMap[o + 2] = ctxY + 1.772 * (mapCb - 128.0);
          isolatedMap[o + 3] = alpha;

          // Spatial Regime Diagnostic Map:
          //  - Cyan (#00d4ff): Enclosed Cel-Shaded Subject (full cel cleanup)
          //  - Amber (#ffb028): Lineless Background / Clouds / Texture-Protected Zone
          //  - Crisp White: Protected Line-Art / High-Contrast Edge
          const dimR = inRgba[o] * 0.38;
          const dimG = inRgba[o + 1] * 0.38;
          const dimB = inRgba[o + 2] * 0.38;
          const bgW = (1.0 - cel) * (1.0 - edgeProtect);
          const celW = cel * (1.0 - edgeProtect);
          regimeMap[o] = Math.min(255, Math.round(dimR + 245 * bgW * 0.55 + 240 * edgeProtect * 0.75));
          regimeMap[o + 1] = Math.min(255, Math.round(dimG + 195 * celW * 0.7 + 165 * bgW * 0.5 + 240 * edgeProtect * 0.75));
          regimeMap[o + 2] = Math.min(255, Math.round(dimB + 255 * celW * 0.8 + 35 * bgW * 0.3 + 250 * edgeProtect * 0.75));
          regimeMap[o + 3] = alpha;
        }
      }
    }

    return { cleaned, naturalBoost, isolatedMap, regimeMap };
  };

  const first = runSinglePass(srcRgba, dither && totalPasses === 1, !cleanOnly);
  let cleanedRgba = first.cleaned;
  for (let p = 2; p <= totalPasses; p++) {
    cleanedRgba = runSinglePass(cleanedRgba, dither && p === totalPasses, false).cleaned;
  }

  // Only flatten border-connected background if explicitly enabled AND not in pure photo/painterly/hybrid lineless bg
  if (flattenBg) {
    cleanedRgba = flattenConnectedBackground(cleanedRgba, width, height, bgTolerance);
  }

  if (cleanOnly) {
    return { cleanedRgba };
  }

  const beforeMetrics = computeBurnMetrics(srcRgba, width, height);
  const afterMetrics = computeBurnMetrics(cleanedRgba, width, height);
  const detailRetentionPct = computeDetailRetention(srcRgba, cleanedRgba, width, height);

  return {
    cleanedRgba,
    naturalBoostRgba: first.naturalBoost,
    isolatedMapRgba: first.isolatedMap,
    regimeMapRgba: first.regimeMap,
    celAreaPct,
    detailRetentionPct,
    beforeMetrics,
    afterMetrics,
  };
}
