/**
 * Pure CPU reference & utility functions for chromatic stripe / AI burn inspection and removal,
 * powered by a Structure-Guided Unified Debander:
 *  1. Multi-scale horizontal 2D structure detection (coprime meso-scale + micro-grain probes along row y,
 *     strictly invariant to 1D horizontal stripes and independent of ink-line enclosure).
 *  2. Coherence-gated 1D horizontal luma stripe cancellation (`rowY - muY`).
 *  3. Centered-moment Luminance-Guided Local Linear Chroma Regression
 *     (`Cb_hat = mu_Cb + (Cov(Y, Cb) / (Var(Y) + eps)) * (Y_clean - mu_Y)`),
 *     removing both 1D stripes and 2D mottled color bleed (`色滲み`) at full strength on flat/cel
 *     surfaces (with or without outlines) while preventing color bleed across faint lineless clouds and washes.
 *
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
 * Resolves physical structure-separation & guided-chroma parameters for a given `styleMode`.
 * - `HYBRID` (Auto Structure-Guided): Full cel-strength 1D+2D bleed & luma cleanup on all flat/smooth regions
 *   (characters, hair, clothes, AND open lineless backgrounds), while automatically preserving faint clouds,
 *   sky gradients, paper grain, foliage, and fine textures via meso/micro 2D horizontal structure + Y->Chroma guidance.
 */
export function resolveStyleProfile(styleMode = STYLE_MODES.HYBRID) {
  if (styleMode === STYLE_MODES.ANIME_CEL) {
    return {
      mesoFloor: 999.0,
      mesoCeil: 1000.0,
      microFloor: 999.0,
      microCeil: 1000.0,
      epsGuide: 64.0,
      dabSelectivity: 0.0,
      minDetailKeep: 0.0,
    };
  }
  if (styleMode === STYLE_MODES.ILLUSTRATION_WATERCOLOR) {
    return {
      mesoFloor: 0.65,
      mesoCeil: 1.65,
      microFloor: 0.85,
      microCeil: 1.85,
      epsGuide: 2.0,
      dabSelectivity: 0.0,
      minDetailKeep: 0.25,
    };
  }
  if (styleMode === STYLE_MODES.OIL_IMPASTO) {
    return {
      mesoFloor: 0.55,
      mesoCeil: 1.45,
      microFloor: 0.75,
      microCeil: 1.70,
      epsGuide: 1.8,
      dabSelectivity: 0.75,
      minDetailKeep: 0.82,
    };
  }
  if (styleMode === STYLE_MODES.PHOTOREAL) {
    return {
      mesoFloor: 0.70,
      mesoCeil: 1.70,
      microFloor: 0.85,
      microCeil: 1.85,
      epsGuide: 2.0,
      dabSelectivity: 0.12,
      minDetailKeep: 0.30,
    };
  }

  // Default: STYLE_MODES.HYBRID (Auto Structure-Guided General Mode)
  return {
    mesoFloor: 0.95,
    mesoCeil: 2.15,
    microFloor: 1.15,
    microCeil: 1.95,
    epsGuide: 3.0,
    dabSelectivity: 0.0,
    minDetailKeep: 0.0,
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
      if (origStruct < 1.5) continue;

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

/**
 * Precomputes 1D 5-tap edge-stopped horizontal smoothed luminance `hSmoothY`.
 * - Dampens single-pixel quantization jitter on flat cel areas (< 0.35 LSB)
 * - Remains 100% invariant to 1D horizontal stripes `S(y)` (which are constant along row `y`)
 * - Preserves 2D meso-scale clouds, washes, and brushstrokes without crossing sharp ink lines.
 */
export function computeHorizontalPreSmoothY(Y, width, height, lumaSigma = 5.5) {
  const hSmoothY = new Float32Array(width * height);
  const edgeLimit = lumaSigma * 1.4;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const c0 = Y[row + x];
      let s = c0 * 2.0;
      let w = 2.0;
      for (let dx = -2; dx <= 2; dx++) {
        if (dx === 0) continue;
        const nx = Math.max(0, Math.min(width - 1, x + dx));
        const nyVal = Y[row + nx];
        if (Math.abs(nyVal - c0) < edgeLimit) {
          const kw = Math.abs(dx) === 1 ? 1.5 : 1.0;
          s += nyVal * kw;
          w += kw;
        }
      }
      hSmoothY[row + x] = s / w;
    }
  }
  return hSmoothY;
}

const MESO_PROBES = [-17, -11, -7, -4, 4, 7, 11, 17];
const MICRO_CENTERS = [-5, -2, 0, 2, 5];

/**
 * Computes per-pixel 2D Structure Protection weight `keepY[idx] in [0, 1]` directly from
 * multi-scale horizontal luminance structure (zero dependence on ink outlines):
 *  - `0.0` => Flat / smooth cel or gradient surface (100% full-strength 1D+2D chroma & luma clean)
 *  - `1.0` => Coherent 2D cloud, paper grain, foliage, brushstroke, or skin-pore structure
 *             (2D luma preserved + Luminance-Guided Linear Chroma regression prevents color bleed)
 */
export function computeStructureProtectionMap(Y, width, height, lumaSigma = 5.5, styleMode = STYLE_MODES.HYBRID) {
  const profile = resolveStyleProfile(styleMode);
  const hSmoothY = computeHorizontalPreSmoothY(Y, width, height, lumaSigma);
  const keepMap = new Float32Array(width * height);
  const inv2MesoAff = 1.0 / (2.0 * (lumaSigma * 0.85) ** 2);
  const inv2MicroAff = 1.0 / (2.0 * (lumaSigma * 0.85) ** 2);
  const mesoSpan = Math.max(0.1, profile.mesoCeil - profile.mesoFloor);
  const microSpan = Math.max(0.1, profile.microCeil - profile.microFloor);

  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      const idx = rowOff + x;
      const cY = Y[idx];
      const cHsY = hSmoothY[idx];

      let mesoSum = 0.0;
      let mesoW = 0.0;
      for (let k = 0; k < 8; k++) {
        const nx = Math.max(0, Math.min(width - 1, x + MESO_PROBES[k]));
        const d = Math.abs(hSmoothY[rowOff + nx] - cHsY);
        const wAff = Math.exp(-(d * d) * inv2MesoAff);
        mesoSum += d * wAff;
        mesoW += wAff;
      }
      const mesoMad = mesoW > 0.25 ? mesoSum / mesoW : 0.0;
      const mesoKeep = Math.min(1.0, Math.max(0.0, (mesoMad - profile.mesoFloor) / mesoSpan));

      let microSum = 0.0;
      let microW = 0.0;
      for (let k = 0; k < 5; k++) {
        const cOff = x + MICRO_CENTERS[k];
        const nxL = Math.max(0, Math.min(width - 1, cOff - 1));
        const nxR = Math.max(0, Math.min(width - 1, cOff + 1));
        const yL = Y[rowOff + nxL];
        const yR = Y[rowOff + nxR];
        const rawDiff = Math.max(Math.abs(yL - cY), Math.abs(yR - cY));
        const wAff = Math.exp(-(rawDiff * rawDiff) * inv2MicroAff);
        microSum += Math.abs(yR - yL) * 0.75 * wAff;
        microW += wAff;
      }
      const microMad = microW > 0.25 ? microSum / microW : 0.0;
      const microKeep = Math.min(1.0, Math.max(0.0, (microMad - profile.microFloor) / microSpan));

      keepMap[idx] = Math.max(profile.minDetailKeep, mesoKeep, microKeep);
    }
  }
  return keepMap;
}

/**
 * Full CPU implementation of the Structure-Guided Unified Debander & Burn Analyzer.
 * Matches the WebGPU compute shader math closely (including centered-moment covariance).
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

  const profile = resolveStyleProfile(styleMode);
  const totalPasses = Math.max(1, Math.min(3, Math.round(passes)));
  const pixelCount = width * height;

  const inv2YL2 = 1.0 / (2.0 * lumaSigma * lumaSigma);
  const inv2C2 = 1.0 / (2.0 * chromaSigma * chromaSigma);
  const spatialSigma = radius * 0.7;
  const inv2S2 = 1.0 / (2.0 * spatialSigma * spatialSigma);
  const inv2MesoAff = 1.0 / (2.0 * (lumaSigma * 0.85) ** 2);
  const inv2MicroAff = 1.0 / (2.0 * (lumaSigma * 0.85) ** 2);
  const mesoSpan = Math.max(0.1, profile.mesoCeil - profile.mesoFloor);
  const microSpan = Math.max(0.1, profile.microCeil - profile.microFloor);

  const offsets = [];
  for (let d = -radius; d <= radius; d += stride) offsets.push(d);
  const nOff = offsets.length;
  const spatialWeights1D = new Float32Array(nOff);
  const spatialWeights2D = new Float32Array(nOff * nOff);
  for (let i = 0; i < nOff; i++) {
    spatialWeights1D[i] = Math.exp(-(offsets[i] * offsets[i]) * inv2S2);
  }
  for (let iy = 0; iy < nOff; iy++) {
    for (let ix = 0; ix < nOff; ix++) {
      const dy = offsets[iy];
      const dx = offsets[ix];
      spatialWeights2D[iy * nOff + ix] = Math.exp(-(dx * dx + dy * dy) * inv2S2);
    }
  }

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

    const hSmoothY = computeHorizontalPreSmoothY(Y, width, height, lumaSigma);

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

    const cleaned = new Uint8ClampedArray(pixelCount * 4);
    const naturalBoost = buildMaps ? new Uint8ClampedArray(pixelCount * 4) : null;
    const isolatedMap = buildMaps ? new Uint8ClampedArray(pixelCount * 4) : null;
    const regimeMap = buildMaps ? new Uint8ClampedArray(pixelCount * 4) : null;
    let flatCleanPixels = 0;

    for (let y = 0; y < height; y++) {
      const ym1 = Math.max(0, y - 1);
      const yp1 = Math.min(height - 1, y + 1);
      const rowOff = y * width;

      for (let x = 0; x < width; x++) {
        const idx = rowOff + x;
        const cY = Y[idx];
        const cHsY = hSmoothY[idx];
        const cCb = Cb[idx];
        const cCr = Cr[idx];

        // 1. Sharp Edge / Line-art protection (3x3 local dynamic range)
        let yMin = 255.0;
        let yMax = 0.0;
        const xm1 = Math.max(0, x - 1);
        const xp1 = Math.min(width - 1, x + 1);
        for (let yy = ym1; yy <= yp1; yy++) {
          const rO = yy * width;
          for (let xx = xm1; xx <= xp1; xx++) {
            const v = Y[rO + xx];
            if (v < yMin) yMin = v;
            if (v > yMax) yMax = v;
          }
        }
        const localRange = yMax - yMin;
        const edgeProtect = Math.min(1.0, Math.max(0.0, (localRange - 8.0) / 10.0));

        // 2. Multi-scale Horizontal 2D Structure Detection (strictly invariant to 1D horizontal stripes!)
        let mesoSum = 0.0;
        let mesoW = 0.0;
        for (let k = 0; k < 8; k++) {
          const nx = Math.max(0, Math.min(width - 1, x + MESO_PROBES[k]));
          const d = Math.abs(hSmoothY[rowOff + nx] - cHsY);
          const wAff = Math.exp(-(d * d) * inv2MesoAff);
          mesoSum += d * wAff;
          mesoW += wAff;
        }
        const mesoMad = mesoW > 0.25 ? mesoSum / mesoW : 0.0;
        const mesoKeep = Math.min(1.0, Math.max(0.0, (mesoMad - profile.mesoFloor) / mesoSpan));

        let microSum = 0.0;
        let microW = 0.0;
        for (let k = 0; k < 5; k++) {
          const cOff = x + MICRO_CENTERS[k];
          const nxL = Math.max(0, Math.min(width - 1, cOff - 1));
          const nxR = Math.max(0, Math.min(width - 1, cOff + 1));
          const yL = Y[rowOff + nxL];
          const yR = Y[rowOff + nxR];
          const rawDiff = Math.max(Math.abs(yL - cY), Math.abs(yR - cY));
          const wAff = Math.exp(-(rawDiff * rawDiff) * inv2MicroAff);
          microSum += Math.abs(yR - yL) * 0.75 * wAff;
          microW += wAff;
        }
        const microMad = microW > 0.25 ? microSum / microW : 0.0;
        const microKeep = Math.min(1.0, Math.max(0.0, (microMad - profile.microFloor) / microSpan));

        const keepY = Math.max(profile.minDetailKeep, mesoKeep, microKeep);
        if (keepY < 0.5) {
          flatCleanPixels++;
        }

        // 3. 1D Horizontal Row Bilateral Estimator `rowY` (same row y)
        let rowAccDY = 0.0;
        let rowWSum = 0.0;
        for (let ix = 0; ix < nOff; ix++) {
          let nx = x + offsets[ix];
          if (nx < 0) nx = -nx;
          else if (nx >= width) nx = 2 * width - 2 - nx;
          nx = Math.max(0, Math.min(width - 1, nx));

          const nIdx = rowOff + nx;
          const dY = Y[nIdx] - cY;
          const dCb = Cb[nIdx] - cCb;
          const dCr = Cr[nIdx] - cCr;
          const expo = -(dY * dY) * inv2YL2 - (dCb * dCb + dCr * dCr) * inv2C2;
          if (expo > -14.0) {
            const wy = spatialWeights1D[ix] * Math.exp(expo);
            rowAccDY += dY * wy;
            rowWSum += wy;
          }
        }
        const rowY = rowWSum > 1e-8 ? cY + rowAccDY / rowWSum : cY;

        // 4. Full 2D Bilateral Neighborhood with Centered-Moment (Y, Cb, Cr) Covariance
        let wSum = 0.0;
        let accDY = 0.0;
        let accDCb = 0.0;
        let accDCr = 0.0;
        let accDYY = 0.0;
        let accDYCb = 0.0;
        let accDYCr = 0.0;

        for (let iy = 0; iy < nOff; iy++) {
          let ny = y + offsets[iy];
          if (ny < 0) ny = -ny;
          else if (ny >= height) ny = 2 * height - 2 - ny;
          ny = Math.max(0, Math.min(height - 1, ny));
          const rBase = ny * width;

          for (let ix = 0; ix < nOff; ix++) {
            let nx = x + offsets[ix];
            if (nx < 0) nx = -nx;
            else if (nx >= width) nx = 2 * width - 2 - nx;
            nx = Math.max(0, Math.min(width - 1, nx));

            const nIdx = rBase + nx;
            const dY = Y[nIdx] - cY;
            const dCb = Cb[nIdx] - cCb;
            const dCr = Cr[nIdx] - cCr;
            const expo = -(dY * dY) * inv2YL2 - (dCb * dCb + dCr * dCr) * inv2C2;
            if (expo > -14.0) {
              const w = spatialWeights2D[iy * nOff + ix] * Math.exp(expo);
              wSum += w;
              accDY += dY * w;
              accDCb += dCb * w;
              accDCr += dCr * w;
              accDYY += dY * dY * w;
              accDYCb += dY * dCb * w;
              accDYCr += dY * dCr * w;
            }
          }
        }

        const meanDY = wSum > 1e-8 ? accDY / wSum : 0.0;
        const meanDCb = wSum > 1e-8 ? accDCb / wSum : 0.0;
        const meanDCr = wSum > 1e-8 ? accDCr / wSum : 0.0;
        const muY = cY + meanDY;
        const muCb = cCb + meanDCb;
        const muCr = cCr + meanDCr;

        // Coherence-gated 1D horizontal stripe cancellation in Y:
        // On a 1D horizontal stripe, `cHsY ≈ rowY` while `|rowY - muY|` is large.
        // On a round 2D cloud puff peak, `|cHsY - rowY|` is large so cloud peaks are never shaved off!
        const vDiff = Math.abs(rowY - muY);
        const hDiffPuff = Math.abs(cHsY - rowY);
        const stripeCoherence = vDiff / (vDiff + hDiffPuff * 1.25 + 0.15);
        const stripe1DY = (rowY - muY) * stripeCoherence;

        const destripedY = cY - stripe1DY;
        const clean2DY = muY + (destripedY - muY) * keepY;
        const finY = clean2DY * (1.0 - edgeProtect) + cY * edgeProtect;

        // Luminance-Guided Local Linear Chroma Regression (`Cb_hat = muCb + aCb * (finY - muY)`):
        // - Where keepY == 0 (all flat/cel surfaces & open backgrounds), aCb == 0 => full 2D chroma bleed removal!
        // - Where keepY > 0 (faint clouds, washes, textures), linear Y->Chroma slope prevents color bleed across clouds!
        const varY = wSum > 1e-8 ? Math.max(0.0, accDYY / wSum - meanDY * meanDY) : 0.0;
        const covYCb = wSum > 1e-8 ? accDYCb / wSum - meanDY * meanDCb : 0.0;
        const covYCr = wSum > 1e-8 ? accDYCr / wSum - meanDY * meanDCr : 0.0;
        const invDenom = keepY / (varY + profile.epsGuide);
        const aCb = covYCb * invDenom;
        const aCr = covYCr * invDenom;

        const guidedCb = muCb + aCb * (finY - muY);
        const guidedCr = muCr + aCr * (finY - muY);

        // Optional broken-color 2D paint-dab selectivity (active in Oil Impasto / Photoreal micro-dabbing; 0 in Auto/Cel)
        let chromaCleanW = 1.0 - edgeProtect;
        if (profile.dabSelectivity > 0.005) {
          let vHoriz = 0.0;
          let wHoriz = 0.0;
          let vVert = 0.0;
          let wVert = 0.0;
          for (let k = -12; k <= 12; k += 4) {
            if (k === 0) continue;
            const hx = Math.max(0, Math.min(width - 1, x + k));
            const hIdx = rowOff + hx;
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
          chromaCleanW *= 1.0 - profile.dabSelectivity * (1.0 - dirWeight);
        }

        const finCb = cCb + (guidedCb - cCb) * chromaCleanW;
        const finCr = cCr + (guidedCr - cCr) * chromaCleanW;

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
          // Guided residual inspection: on flat/cel areas (keepY == 0), equals classic `sY - muY`, `sCb - muCb`.
          // On faint clouds/textures (keepY > 0), subtracts guided cloud color slope so real clouds don't false-glow!
          const mapBaseY = muY + (sY[idx] - stripe1DY - muY) * keepY;
          const mapBaseCb = muCb + aCb * (sY[idx] - muY);
          const mapBaseCr = muCr + aCr * (sY[idx] - muY);
          const resY = sY[idx] - mapBaseY;
          const resCb = sCb[idx] - mapBaseCb;
          const resCr = sCr[idx] - mapBaseCr;

          const bstY = mapBaseY + resY * lumaBoost;
          const bstCb = mapBaseCb + resCb * chromaBoost;
          const bstCr = mapBaseCr + resCr * chromaBoost;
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

          // Structure-Guided Diagnostic Map (`⑥ 構造ガイド・保護マップ`):
          //  - Cyan (#00d4ff): Flat / Cel-Strength Full Clean (1D stripes + 2D color bleed removed at 100%)
          //  - Amber (#ffb028): 2D Structure & Guided Chroma Protected (Clouds, Paper Grain, Foliage, Impasto)
          //  - Crisp White: Sharp Line-Art / High-Contrast Edge Protected
          const dimR = inRgba[o] * 0.38;
          const dimG = inRgba[o + 1] * 0.38;
          const dimB = inRgba[o + 2] * 0.38;
          const structW = keepY * (1.0 - edgeProtect);
          const flatW = (1.0 - keepY) * (1.0 - edgeProtect);
          regimeMap[o] = Math.min(255, Math.round(dimR + 245 * structW * 0.55 + 240 * edgeProtect * 0.75));
          regimeMap[o + 1] = Math.min(255, Math.round(dimG + 195 * flatW * 0.7 + 165 * structW * 0.5 + 240 * edgeProtect * 0.75));
          regimeMap[o + 2] = Math.min(255, Math.round(dimB + 255 * flatW * 0.8 + 35 * structW * 0.3 + 250 * edgeProtect * 0.75));
          regimeMap[o + 3] = alpha;
        }
      }
    }

    const celAreaPct = Number(((flatCleanPixels / Math.max(1, pixelCount)) * 100).toFixed(1));
    return { cleaned, naturalBoost, isolatedMap, regimeMap, celAreaPct };
  };

  const first = runSinglePass(srcRgba, dither && totalPasses === 1, !cleanOnly);
  let cleanedRgba = first.cleaned;
  for (let p = 2; p <= totalPasses; p++) {
    cleanedRgba = runSinglePass(cleanedRgba, dither && p === totalPasses, false).cleaned;
  }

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
    celAreaPct: first.celAreaPct,
    detailRetentionPct,
    beforeMetrics,
    afterMetrics,
  };
}
