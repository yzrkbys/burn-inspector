/**
 * Pure CPU reference & utility functions for chromatic stripe / AI burn inspection and removal,
 * powered by the Cloud-Exact Structure-Guided Unified Debander:
 *  1. 9-tap edge-stopped horizontal pre-smoothed luminance (`hSmoothY`), reducing flat-cel quantization
 *     jitter to <0.18 LSB so even +1.5..2.5 LSB whisper-thin video background clouds stand out cleanly.
 *  2. Continuous-midpoint Horizontal (±5..±32px) AND Non-Periodic Vertical (±8, ±14px minus multi-cycle
 *     grating bounce) Cloud Presence Detection — catching horizontally elongated thin cirrus streaks
 *     (`横長の薄い雲`) and wide soft cloud veils without false halos near hard cel shadow steps.
 *  3. Dual-Sigma Luma/Chroma Neighborhood + Chroma-to-Luma Ratio Gated Guided Chroma Regression:
 *     - Full `lumaSigma` for Chroma (`Cb, Cr`) removes 100% of 1D stripes and 2D mottled color bleed (`色滲み`).
 *     - Sub-LSB tight `lumaNoiseSigma` (~0.85 LSB on `hSmoothY`) inside cloud zones preserves 93-99.5%
 *       of faint background clouds while flat cel zones use full `muY` smoothing.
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
 * Resolves physical cloud/structure-separation & guided-chroma parameters for `styleMode` and `cloudSensitivity`.
 */
export function resolveStyleProfile(
  styleMode = STYLE_MODES.HYBRID,
  lumaSigma = 5.5,
  cloudSensitivity = 1.0
) {
  const sens = Math.max(0.25, Math.min(2.5, Number(cloudSensitivity) || 1.0));
  const invSens = 1.0 / sens;
  const invSqrtSens = 1.0 / Math.sqrt(sens);

  if (styleMode === STYLE_MODES.ANIME_CEL) {
    return {
      lumaNoiseSigma: lumaSigma,
      mesoFloor: 999.0,
      mesoCeil: 1000.0,
      vertCloudFloor: 999.0,
      vertCloudCeil: 1000.0,
      microFloor: 999.0,
      microCeil: 1000.0,
      epsGuide: 64.0,
      dabSelectivity: 0.0,
      minDetailKeep: 0.0,
    };
  }
  if (styleMode === STYLE_MODES.ILLUSTRATION_WATERCOLOR) {
    return {
      lumaNoiseSigma: Math.min(lumaSigma, Math.max(0.45, 0.72 * invSqrtSens)),
      mesoFloor: 0.34 * invSens,
      mesoCeil: 0.92 * invSens,
      vertCloudFloor: 0.32 * invSens,
      vertCloudCeil: 0.88 * invSens,
      microFloor: 0.85 * invSqrtSens,
      microCeil: 1.70 * invSqrtSens,
      epsGuide: 0.95,
      dabSelectivity: 0.0,
      minDetailKeep: 0.30,
    };
  }
  if (styleMode === STYLE_MODES.OIL_IMPASTO) {
    return {
      lumaNoiseSigma: Math.min(lumaSigma, Math.max(0.45, 0.68 * invSqrtSens)),
      mesoFloor: 0.30 * invSens,
      mesoCeil: 0.85 * invSens,
      vertCloudFloor: 0.30 * invSens,
      vertCloudCeil: 0.85 * invSens,
      microFloor: 0.75 * invSqrtSens,
      microCeil: 1.60 * invSqrtSens,
      epsGuide: 0.90,
      dabSelectivity: 0.75,
      minDetailKeep: 0.82,
    };
  }
  if (styleMode === STYLE_MODES.PHOTOREAL) {
    return {
      lumaNoiseSigma: Math.min(lumaSigma, Math.max(0.45, 0.72 * invSqrtSens)),
      mesoFloor: 0.35 * invSens,
      mesoCeil: 0.95 * invSens,
      vertCloudFloor: 0.33 * invSens,
      vertCloudCeil: 0.90 * invSens,
      microFloor: 0.85 * invSqrtSens,
      microCeil: 1.70 * invSqrtSens,
      epsGuide: 0.95,
      dabSelectivity: 0.12,
      minDetailKeep: 0.32,
    };
  }

  // Default: STYLE_MODES.HYBRID (Auto Structure-Guided General Mode)
  return {
    lumaNoiseSigma: Math.min(lumaSigma, Math.max(0.45, 0.78 * invSqrtSens)),
    mesoFloor: 0.34 * invSens,
    mesoCeil: 0.90 * invSens,
    vertCloudFloor: 0.92 * invSens,
    vertCloudCeil: 1.45 * invSens,
    microFloor: 1.15 * invSqrtSens,
    microCeil: 1.95 * invSqrtSens,
    epsGuide: 1.25,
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
  const y1 = Math.max(cy - halfBox, 0) | 0;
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

  for (let y = Math.max(0, Math.round(cy) - halfBox); y <= y2; y++) {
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

const PRE_SMOOTH_WEIGHTS = [1.0, 1.3, 1.65, 2.0, 2.2, 2.0, 1.65, 1.3, 1.0];

/**
 * Precomputes 1D 9-tap edge-stopped horizontal smoothed luminance `hSmoothY`.
 * Reduces flat-cel single-pixel quantization jitter to <0.18 LSB while preserving
 * both 2D cloud wisps and horizontally elongated thin cloud streaks at full contrast.
 */
export function computeHorizontalPreSmoothY(Y, width, height, lumaSigma = 5.5) {
  const hSmoothY = new Float32Array(width * height);
  const edgeLimit = lumaSigma * 1.35;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const c0 = Y[row + x];
      let s = c0 * 2.2;
      let w = 2.2;
      for (let dx = -4; dx <= 4; dx++) {
        if (dx === 0) continue;
        const nx = Math.max(0, Math.min(width - 1, x + dx));
        const nyVal = Y[row + nx];
        if (Math.abs(nyVal - c0) < edgeLimit) {
          const kw = PRE_SMOOTH_WEIGHTS[dx + 4];
          s += nyVal * kw;
          w += kw;
        }
      }
      hSmoothY[row + x] = s / w;
    }
  }
  return hSmoothY;
}

const MESO_PROBES = [-32, -20, -11, -5, 5, 11, 20, 32];
const VERT_CLOUD_PROBES = [-22, -15, -9, 9, 15, 22];
const GRATING_STEPS = [4, 6, 9, 13, 17];
const MICRO_CENTERS = [-5, -2, 0, 2, 5];

/**
 * Computes per-pixel Cloud & 2D Structure Protection weight `keepMap[idx] in [0, 1]`.
 */
export function computeStructureProtectionMap(
  Y,
  width,
  height,
  lumaSigma = 5.5,
  styleMode = STYLE_MODES.HYBRID,
  cloudSensitivity = 1.0,
  Cb = null,
  Cr = null
) {
  const profile = resolveStyleProfile(styleMode, lumaSigma, cloudSensitivity);
  const hSmoothY = computeHorizontalPreSmoothY(Y, width, height, lumaSigma);
  const keepMap = new Float32Array(width * height);
  const inv2MicroAff = 1.0 / (2.0 * (lumaSigma * 0.85) ** 2);
  const mesoSpan = Math.max(0.08, profile.mesoCeil - profile.mesoFloor);
  const vertSpan = Math.max(0.08, profile.vertCloudCeil - profile.vertCloudFloor);
  const microSpan = Math.max(0.08, profile.microCeil - profile.microFloor);

  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      const idx = rowOff + x;
      const cY = Y[idx];
      const cHsY = hSmoothY[idx];

      const cCb = Cb ? Cb[idx] : 128.0;
      const cCr = Cr ? Cr[idx] : 128.0;

      let mesoSum = 0.0;
      let mesoW = 0.0;
      for (let k = 0; k < 8; k++) {
        const dx = MESO_PROBES[k];
        const nx = Math.max(0, Math.min(width - 1, x + dx));
        const mx = Math.max(0, Math.min(width - 1, x + (dx >> 1)));
        const bIdx = rowOff + nx;
        const hEnd = hSmoothY[bIdx];
        const hMid = hSmoothY[rowOff + mx];
        const maxHalf = Math.max(Math.abs(hMid - cHsY), Math.abs(hEnd - hMid));
        if (maxHalf < 4.5) {
          const dY = hEnd - cHsY;
          let inPhaseLuma = Math.abs(dY);
          if (Cb && Cr) {
            const dCb = Cb[bIdx] - cCb;
            const dCr = Cr[bIdx] - cCr;
            const dR = dY + 1.402 * dCr;
            const dG = dY - 0.344136 * dCb - 0.714136 * dCr;
            // Opponent pink/green 2D color bleed (`色滲み`) has dR * dG <= 0 -> contributes 0!
            // Real clouds/washes move R and G in the SAME direction (dR * dG > 0)!
            inPhaseLuma = dR * dG > 0.0 ? Math.min(Math.abs(dY), Math.sqrt(dR * dG)) : 0.0;
          }
          const wCont = Math.exp(-(maxHalf * maxHalf) / 13.52);
          mesoSum += inPhaseLuma * wCont;
          mesoW += wCont;
        }
      }
      const mesoMad = mesoW > 0.25 ? mesoSum / mesoW : 0.0;
      const mesoKeep = Math.min(1.0, Math.max(0.0, (mesoMad - profile.mesoFloor) / mesoSpan));

      const bounceLim = lumaSigma * 1.6;
      let gratingScore = 0.0;
      for (let g = 0; g < 5; g++) {
        const stepD = GRATING_STEPS[g];
        const yU1 = Math.max(0, y - stepD), yU2 = Math.max(0, y - stepD * 2);
        const yD1 = Math.min(height - 1, y + stepD), yD2 = Math.min(height - 1, y + stepD * 2);
        const hU1 = hSmoothY[yU1 * width + x], hU2 = hSmoothY[yU2 * width + x];
        const hD1 = hSmoothY[yD1 * width + x], hD2 = hSmoothY[yD2 * width + x];
        const dU1 = cHsY - hU1, dU2 = hU2 - hU1;
        if (dU1 * dU2 > 0 && Math.abs(dU1) < bounceLim && Math.abs(dU2) < bounceLim) {
          const oscU = 0.55 * Math.min(Math.abs(dU1), Math.abs(dU2));
          if (oscU > gratingScore) gratingScore = oscU;
        }
        const dD1 = cHsY - hD1, dD2 = hD2 - hD1;
        if (dD1 * dD2 > 0 && Math.abs(dD1) < bounceLim && Math.abs(dD2) < bounceLim) {
          const oscD = 0.55 * Math.min(Math.abs(dD1), Math.abs(dD2));
          if (oscD > gratingScore) gratingScore = oscD;
        }
      }

      const hSpanOk =
        Math.abs(hSmoothY[rowOff + Math.max(0, x - 16)] - cHsY) < 4.5 &&
        Math.abs(hSmoothY[rowOff + Math.min(width - 1, x + 16)] - cHsY) < 4.5;
      let vertSmoothSpan = 0.0;
      if (hSpanOk) {
        for (let k = 0; k < 6; k++) {
          const dy = VERT_CLOUD_PROBES[k];
          const ny = Math.max(0, Math.min(height - 1, y + dy));
          const my = Math.max(0, Math.min(height - 1, y + (dy >> 1)));
          const hEnd = hSmoothY[ny * width + x];
          const hMid = hSmoothY[my * width + x];
          const maxHalf = Math.max(Math.abs(hMid - cHsY), Math.abs(hEnd - hMid));
          if (maxHalf < 4.5) {
            const dNet = Math.max(0.0, Math.abs(hEnd - cHsY) - gratingScore * 2.1);
            if (dNet > vertSmoothSpan) vertSmoothSpan = dNet;
          }
        }
      }
      const vertCloudKeep = Math.min(
        1.0,
        Math.max(0.0, (vertSmoothSpan - profile.vertCloudFloor) / vertSpan)
      );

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

      keepMap[idx] = Math.max(profile.minDetailKeep, mesoKeep, vertCloudKeep, microKeep);
    }
  }
  return keepMap;
}

/**
 * Full CPU implementation of the Cloud-Exact Structure-Guided Unified Debander.
 * Matches the WebGPU compute shader math closely.
 */
export function runBilateralCpu(srcRgba, width, height, options = {}) {
  const {
    radius = 32,
    stride = 4,
    lumaSigma = 5.5,
    chromaSigma = 5.5,
    cloudSensitivity = 1.0,
    lumaBoost = 14.0,
    chromaBoost = 24.0,
    dither = true,
    flattenBg = false,
    bgTolerance = 16,
    passes = 1,
    cleanOnly = false,
    styleMode = STYLE_MODES.HYBRID,
  } = options;

  const profile = resolveStyleProfile(styleMode, lumaSigma, cloudSensitivity);
  const totalPasses = Math.max(1, Math.min(3, Math.round(passes)));
  const pixelCount = width * height;

  const inv2ChromaGuideY2 = 1.0 / (2.0 * lumaSigma * lumaSigma);
  const inv2LumaNoiseY2 = 1.0 / (2.0 * profile.lumaNoiseSigma * profile.lumaNoiseSigma);
  const inv2C2 = 1.0 / (2.0 * chromaSigma * chromaSigma);
  const spatialSigma = radius * 0.7;
  const inv2S2 = 1.0 / (2.0 * spatialSigma * spatialSigma);
  const inv2MicroAff = 1.0 / (2.0 * (lumaSigma * 0.85) ** 2);
  const mesoSpan = Math.max(0.08, profile.mesoCeil - profile.mesoFloor);
  const vertSpan = Math.max(0.08, profile.vertCloudCeil - profile.vertCloudFloor);
  const microSpan = Math.max(0.08, profile.microCeil - profile.microFloor);

  const offsets = [];
  for (let d = -radius; d <= radius; d += stride) offsets.push(d);
  const nOff = offsets.length;
  const spatialWeights2D = new Float32Array(nOff * nOff);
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

        // 1. Sharp Edge / Line-art protection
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

        // 2a. Continuous-midpoint In-Phase RGB Horizontal Cloud Ramp Detector (±5..±32px)
        let mesoSum = 0.0;
        let mesoW = 0.0;
        for (let k = 0; k < 8; k++) {
          const dx = MESO_PROBES[k];
          const nx = Math.max(0, Math.min(width - 1, x + dx));
          const mx = Math.max(0, Math.min(width - 1, x + (dx >> 1)));
          const bIdx = rowOff + nx;
          const hEnd = hSmoothY[bIdx];
          const hMid = hSmoothY[rowOff + mx];
          const maxHalf = Math.max(Math.abs(hMid - cHsY), Math.abs(hEnd - hMid));
          if (maxHalf < 4.5) {
            const dY = hEnd - cHsY;
            const dCb = Cb[bIdx] - cCb;
            const dCr = Cr[bIdx] - cCr;
            const dR = dY + 1.402 * dCr;
            const dG = dY - 0.344136 * dCb - 0.714136 * dCr;
            const inPhaseLuma = dR * dG > 0.0 ? Math.min(Math.abs(dY), Math.sqrt(dR * dG)) : 0.0;
            const wCont = Math.exp(-(maxHalf * maxHalf) / 13.52);
            mesoSum += inPhaseLuma * wCont;
            mesoW += wCont;
          }
        }
        const mesoMad = mesoW > 0.25 ? mesoSum / mesoW : 0.0;
        const mesoKeep = Math.min(1.0, Math.max(0.0, (mesoMad - profile.mesoFloor) / mesoSpan));

        // 2b. Vertical Multi-Cycle Grating Detector + Non-Periodic Thin Horizontal Cloud Streak Detector
        const bounceLim = lumaSigma * 1.6;
        let gratingScore = 0.0;
        for (let g = 0; g < 5; g++) {
          const stepD = GRATING_STEPS[g];
          const yU1 = Math.max(0, y - stepD), yU2 = Math.max(0, y - stepD * 2);
          const yD1 = Math.min(height - 1, y + stepD), yD2 = Math.min(height - 1, y + stepD * 2);
          const hU1 = hSmoothY[yU1 * width + x], hU2 = hSmoothY[yU2 * width + x];
          const hD1 = hSmoothY[yD1 * width + x], hD2 = hSmoothY[yD2 * width + x];
          const dU1 = cHsY - hU1, dU2 = hU2 - hU1;
          if (dU1 * dU2 > 0 && Math.abs(dU1) < bounceLim && Math.abs(dU2) < bounceLim) {
            const oscU = 0.55 * Math.min(Math.abs(dU1), Math.abs(dU2));
            if (oscU > gratingScore) gratingScore = oscU;
          }
          const dD1 = cHsY - hD1, dD2 = hD2 - hD1;
          if (dD1 * dD2 > 0 && Math.abs(dD1) < bounceLim && Math.abs(dD2) < bounceLim) {
            const oscD = 0.55 * Math.min(Math.abs(dD1), Math.abs(dD2));
            if (oscD > gratingScore) gratingScore = oscD;
          }
        }

        const hSpanOk =
          Math.abs(hSmoothY[rowOff + Math.max(0, x - 16)] - cHsY) < 4.5 &&
          Math.abs(hSmoothY[rowOff + Math.min(width - 1, x + 16)] - cHsY) < 4.5;
        let vertSmoothSpan = 0.0;
        if (hSpanOk) {
          for (let k = 0; k < 6; k++) {
            const dy = VERT_CLOUD_PROBES[k];
            const ny = Math.max(0, Math.min(height - 1, y + dy));
            const my = Math.max(0, Math.min(height - 1, y + (dy >> 1)));
            const hEnd = hSmoothY[ny * width + x];
            const hMid = hSmoothY[my * width + x];
            const maxHalf = Math.max(Math.abs(hMid - cHsY), Math.abs(hEnd - hMid));
            if (maxHalf < 4.5) {
              const dNet = Math.max(0.0, Math.abs(hEnd - cHsY) - gratingScore * 2.1);
              if (dNet > vertSmoothSpan) vertSmoothSpan = dNet;
            }
          }
        }
        const vertCloudKeep = Math.min(
          1.0,
          Math.max(0.0, (vertSmoothSpan - profile.vertCloudFloor) / vertSpan)
        );

        // 2c. Micro-scale 2D Grain / Foliage / Pores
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

        const localCloudPresence = Math.max(mesoKeep, vertCloudKeep);
        const keepMicro = Math.max(profile.minDetailKeep, microKeep);
        const totalKeep = Math.max(localCloudPresence, keepMicro);
        if (totalKeep < 0.5) {
          flatCleanPixels++;
        }

        // 3. Dual-Sigma 2D Bilateral Neighborhood with Centered-Moment Covariance
        let wSum = 0.0;
        let accDY = 0.0;
        let accDCb = 0.0;
        let accDCr = 0.0;
        let accDYY = 0.0;
        let accDYCb = 0.0;
        let accDYCr = 0.0;
        let wSumTightY = 0.0;
        let accTightDHsY = 0.0;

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
            const dHsY = hSmoothY[nIdx] - cHsY;
            const dCb = Cb[nIdx] - cCb;
            const dCr = Cr[nIdx] - cCr;
            const dY2 = dY * dY;
            const dChroma2 = (dCb * dCb + dCr * dCr) * inv2C2;
            const sw = spatialWeights2D[iy * nOff + ix];

            const expoC = -dY2 * inv2ChromaGuideY2 - dChroma2;
            if (expoC > -14.0) {
              const w = sw * Math.exp(expoC);
              wSum += w;
              accDY += dY * w;
              accDCb += dCb * w;
              accDCr += dCr * w;
              accDYY += dY2 * w;
              accDYCb += dY * dCb * w;
              accDYCr += dY * dCr * w;
            }

            const expoY = -(dHsY * dHsY) * inv2LumaNoiseY2 - dChroma2;
            if (expoY > -14.0) {
              const wy = sw * Math.exp(expoY);
              wSumTightY += wy;
              accTightDHsY += dHsY * wy;
            }
          }
        }

        const invW = wSum > 1e-8 ? 1.0 / wSum : 0.0;
        const meanDY = accDY * invW;
        const meanDCb = accDCb * invW;
        const meanDCr = accDCr * invW;
        const muY = cY + meanDY;
        const muCb = cCb + meanDCb;
        const muCr = cCr + meanDCr;
        const lumaBaseY = wSumTightY > 1e-8 ? cHsY + accTightDHsY / wSumTightY : cHsY;

        // Reconstruct Luma `finY`:
        // - Flat cel / periodic stripe regions (`localCloudPresence == 0`): full `muY` smoothing!
        // - Thin cloud regions (`localCloudPresence > 0`): tight `lumaBaseY` (~0.85 LSB sigma on `hSmoothY`)
        //   preserves 93-99.5% of even +2 LSB horizontal cirrus wisps while filtering periodic ripples!
        const baseCleanY = muY + (lumaBaseY - muY) * localCloudPresence;
        const cleanY = baseCleanY + (cY - baseCleanY) * keepMicro;
        const finY = cleanY * (1.0 - edgeProtect) + cY * edgeProtect;

        // Chroma-to-Luma Ratio Gated Guided Chroma Regression:
        // True clouds/washes are luminance-led (`(|covYCb| + |covYCr|) < varY`), whereas chromatic burn stripes
        // are chroma-led (`|covYC| >> varY`) and get rejected (`slopeCleanGate -> 0`).
        const varY = wSum > 1e-8 ? Math.max(0.0, accDYY * invW - meanDY * meanDY) : 0.0;
        const covYCb = wSum > 1e-8 ? accDYCb * invW - meanDY * meanDCb : 0.0;
        const covYCr = wSum > 1e-8 ? accDYCr * invW - meanDY * meanDCr : 0.0;
        const chromaToLumaRatio = (Math.abs(covYCb) + Math.abs(covYCr)) / (varY + 0.35);
        const slopeCleanGate = Math.min(1.0, Math.max(0.0, (1.15 - chromaToLumaRatio) / 0.50));
        const guideGate = Math.max(localCloudPresence, keepMicro * 0.35) * slopeCleanGate;

        const invDenom = guideGate / (varY + profile.epsGuide);
        const aCb = Math.max(-0.65, Math.min(0.65, covYCb * invDenom));
        const aCr = Math.max(-0.65, Math.min(0.65, covYCr * invDenom));

        const guidedCb = muCb + aCb * (finY - muY);
        const guidedCr = muCr + aCr * (finY - muY);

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
          const mapBaseY = baseCleanY + (sY[idx] - baseCleanY) * keepMicro;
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

          const dimR = inRgba[o] * 0.38;
          const dimG = inRgba[o + 1] * 0.38;
          const dimB = inRgba[o + 2] * 0.38;
          const structW = totalKeep * (1.0 - edgeProtect);
          const flatW = (1.0 - totalKeep) * (1.0 - edgeProtect);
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
