/**
 * Universal 3-Way Mathematical Image Decomposition Engine for AI Burn & Bleed Inspection/Cleansing:
 *
 * Decomposes every pixel & dyadic spatial frequency subband `I = u_step + d_detail + n_bleed` using
 * three pure statistical & geometric invariants (zero object/cloud-specific ad-hoc rules):
 *
 *  1. [Bimodal Step / Boundary Color-Line Regime (境界カラーライン射影・主線サブピクセル輝度保持)]
 *     - Continuous soft-partition Otsu 2-class variance ratio `eta = sigma_between^2 / sigma_total^2`.
 *     - Locks edge luminance `Y` strictly to original subpixel anti-aliased `Y0` (eliminating temporal
 *       line-art thickness/position shimmer across 4:2:0 video frames) while projecting boundary chroma
 *       `(Cb, Cr)` onto the 1D 2-tone color segment `[c_low, c_high]` to erase off-line VAE edge halos.
 *
 *  2. [Bleed & Periodic Stripe Erasure Regime (滲み・生成焼け消去)]
 *     - Cross-Guided Edge-Avoiding Dyadic B3-Spline À Trous Wavelet Pyramid (`step = 1, 2, 4, 8, 16, 32`).
 *     - Removes Luminance-Orthogonal Chromatic Subbands (violations of Rank-1 RGB Color-Line co-movement)
 *       and 2-Cycle Axial Periodic Comb Stripes (via Donoho soft-thresholding of recurring vertical bounce).
 *
 *  3. [Genuine Scene Detail Preservation Regime (背景・質感ディテール保持)]
 *     - Automatic per-frame noise floor estimation via Donoho-Johnstone 2D diagonal MAD:
 *       `sigma_n = 1.4826 * median(|HH_1|)`.
 *     - Multiscale BayesShrink MMSE posterior `P(detail | w_j) = max(0, 1 - sigma_{n,j}^2 / Var(w_j))`.
 *       Because `sigma_{n,j}` decays across coarse dyadic scales, subtle low-contrast structures
 *       (+1.5..3 LSB faint clouds, mist, washes, gradients, paper grain, foliage) naturally achieve
 *       high SNR and survive without dedicated object heuristics.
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
 * Resolves Bayesian prior hyperparameters `(noiseScale, noiseDecayExp, edgeSnap, isoDabKeep, minBayesKeep)`
 * for a chosen prior regime and user `cloudSensitivity` (`detailPrior`, default `1.0`).
 */
export function resolveBayesianPrior(styleMode = STYLE_MODES.HYBRID, cloudSensitivity = 1.0) {
  const sens = Math.max(0.25, Math.min(2.5, Number(cloudSensitivity) || 1.0));

  if (styleMode === STYLE_MODES.ANIME_CEL) {
    return {
      noiseScale: 18.0,
      noiseDecayExp: 0.15,
      lumaRangeScale: 1.45,
      edgeSnap: 0.65,
      isoDabKeep: 0.0,
      minBayesKeep: 0.0,
    };
  }
  if (styleMode === STYLE_MODES.ILLUSTRATION_WATERCOLOR) {
    return {
      noiseScale: 0.72 / sens,
      noiseDecayExp: 0.72,
      lumaRangeScale: 1.0,
      edgeSnap: 0.35,
      isoDabKeep: 0.0,
      minBayesKeep: 0.22,
    };
  }
  if (styleMode === STYLE_MODES.OIL_IMPASTO) {
    return {
      noiseScale: 0.18 / sens,
      noiseDecayExp: 1.05,
      lumaRangeScale: 1.0,
      edgeSnap: 0.05,
      isoDabKeep: 0.85,
      minBayesKeep: 1.0,
    };
  }
  if (styleMode === STYLE_MODES.PHOTOREAL) {
    return {
      noiseScale: 0.72 / sens,
      noiseDecayExp: 1.05,
      lumaRangeScale: 1.0,
      edgeSnap: 0.22,
      isoDabKeep: 0.14,
      minBayesKeep: 0.26,
    };
  }

  // Default: STYLE_MODES.HYBRID — Universal 3-Way Mathematical Prior
  // Uses 2D Starck-Murtagh B3-spline a trous noise std scaling (~0.80 * step^-1.05)
  return {
    noiseScale: 0.80 / sens,
    noiseDecayExp: 1.05,
    lumaRangeScale: 1.0,
    edgeSnap: 0.48,
    isoDabKeep: 0.0,
    minBayesKeep: 0.0,
  };
}

// Backward-compatible alias for any callers expecting `resolveStyleProfile`
export function resolveStyleProfile(styleMode = STYLE_MODES.HYBRID, _lumaSigma = 5.5, cloudSensitivity = 1.0) {
  return resolveBayesianPrior(styleMode, cloudSensitivity);
}

/**
 * Automatic Donoho-Johnstone Noise Floor Estimator `sigma_n = 1.4826 * median(|HH_1|)`
 * using the 2D diagonal checkerboard operator (which cancels horizontal, vertical, and linear gradients).
 */
export function estimateDonohoNoiseSigma(srcRgba, width, height) {
  const n = width * height;
  if (width < 4 || height < 4) return 0.35;
  const hhSamples = [];
  const step = Math.max(2, Math.floor(Math.sqrt(n) / 150));
  const lumAt = (idx) => {
    const o = idx * 4;
    return 0.299 * srcRgba[o] + 0.587 * srcRgba[o + 1] + 0.114 * srcRgba[o + 2];
  };

  for (let y = 1; y < height - 1; y += step) {
    const r0 = (y - 1) * width;
    const r1 = y * width;
    const r2 = (y + 1) * width;
    for (let x = 1; x < width - 1; x += step) {
      const hh =
        0.25 *
        Math.abs(
          lumAt(r0 + x - 1) -
            2 * lumAt(r0 + x) +
            lumAt(r0 + x + 1) -
            2 * (lumAt(r1 + x - 1) - 2 * lumAt(r1 + x) + lumAt(r1 + x + 1)) +
            (lumAt(r2 + x - 1) - 2 * lumAt(r2 + x) + lumAt(r2 + x + 1))
        );
      if (hh < 5.0) {
        hhSamples.push(hh);
      }
    }
  }
  if (hhSamples.length === 0) return 0.35;
  hhSamples.sort((a, b) => a - b);
  const med = hhSamples[hhSamples.length >> 1];
  return Math.max(0.28, Math.min(0.95, 1.4826 * med));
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

/**
 * Computes per-pixel Multiscale Bayesian Detail Posterior `keepMap[idx] in [0, 1]`
 * across dyadic wavelet scales `j = 0..3` (zero object/cloud-specific rules).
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
  const n = width * height;
  const prior = resolveBayesianPrior(styleMode, cloudSensitivity);
  // Estimate MAD noise floor directly on Y
  const hhSamples = [];
  const sStep = Math.max(2, Math.floor(Math.sqrt(n) / 150));
  for (let y = 1; y < height - 1; y += sStep) {
    const r0 = (y - 1) * width, r1 = y * width, r2 = (y + 1) * width;
    for (let x = 1; x < width - 1; x += sStep) {
      const hh =
        0.25 *
        Math.abs(
          Y[r0 + x - 1] - 2 * Y[r0 + x] + Y[r0 + x + 1] -
          2 * (Y[r1 + x - 1] - 2 * Y[r1 + x] + Y[r1 + x + 1]) +
          (Y[r2 + x - 1] - 2 * Y[r2 + x] + Y[r2 + x + 1])
        );
      if (hh < 5.0) hhSamples.push(hh);
    }
  }
  hhSamples.sort((a, b) => a - b);
  const rawSigma = hhSamples.length > 0 ? Math.max(0.28, Math.min(0.95, 1.4826 * hhSamples[hhSamples.length >> 1])) : 0.35;
  const sigmaN = rawSigma * prior.noiseScale;

  const gY0 = new Float32Array(n);
  const preLim = lumaSigma * 2.2;
  for (let y = 0; y < height; y++) {
    const ym = Math.max(0, y - 1), yp = Math.min(height - 1, y + 1);
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const c0 = Y[idx];
      let gSum = 0.0, gW = 0.0;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = dy < 0 ? ym : dy > 0 ? yp : y;
        const wy = dy === 0 ? 2.0 : 1.0;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = dx < 0 ? Math.max(0, x - 1) : dx > 0 ? Math.min(width - 1, x + 1) : x;
          const v = Y[yy * width + xx];
          if (Math.abs(v - c0) < preLim) {
            const wt = wy * (dx === 0 ? 2.0 : 1.0);
            gSum += v * wt;
            gW += wt;
          }
        }
      }
      gY0[idx] = gW > 0 ? gSum / gW : c0;
    }
  }

  const k1D = [1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16];
  const inv2EY2 = 1.0 / (2.0 * lumaSigma * lumaSigma);
  let curY = new Float32Array(Y);
  let curCb = Cb ? new Float32Array(Cb) : null;
  let curCr = Cr ? new Float32Array(Cr) : null;
  const nextY = new Float32Array(n);
  const nextCb = Cb ? new Float32Array(n) : null;
  const nextCr = Cr ? new Float32Array(n) : null;
  const wY = new Float32Array(n);
  const dePerY = new Float32Array(n);
  const wCb = Cb ? new Float32Array(n) : null;
  const wCr = Cr ? new Float32Array(n) : null;
  const posteriorMap = new Float32Array(n);

  const hRowMean = (arr, rOff, cx) => {
    const xm = Math.max(0, cx - 2), xp = Math.min(width - 1, cx + 2);
    return 0.25 * (arr[rOff + xm] + 2.0 * arr[rOff + cx] + arr[rOff + xp]);
  };

  for (let j = 0; j < 4; j++) {
    const step = 1 << j;
    const scaleNoiseY = sigmaN / Math.pow(step, prior.noiseDecayExp);
    const noiseVarY = (scaleNoiseY * 1.25) ** 2;

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        const refY = gY0[idx];
        let sY = 0, sCb = 0, sCr = 0, wSum = 0;
        for (let ky = -2; ky <= 2; ky++) {
          const ny = Math.max(0, Math.min(height - 1, y + ky * step));
          const wyK = k1D[ky + 2];
          const rBase = ny * width;
          for (let kx = -2; kx <= 2; kx++) {
            const nx = Math.max(0, Math.min(width - 1, x + kx * step));
            const nIdx = rBase + nx;
            const dY = gY0[nIdx] - refY;
            const expo = -(dY * dY) * inv2EY2;
            if (expo > -14.0) {
              const w = wyK * k1D[kx + 2] * Math.exp(expo);
              sY += curY[nIdx] * w;
              if (curCb) { sCb += curCb[nIdx] * w; sCr += curCr[nIdx] * w; }
              wSum += w;
            }
          }
        }
        nextY[idx] = wSum > 1e-8 ? sY / wSum : curY[idx];
        wY[idx] = curY[idx] - nextY[idx];
        if (curCb) {
          nextCb[idx] = wSum > 1e-8 ? sCb / wSum : curCb[idx];
          nextCr[idx] = wSum > 1e-8 ? sCr / wSum : curCr[idx];
          wCb[idx] = curCb[idx] - nextCb[idx];
          wCr[idx] = curCr[idx] - nextCr[idx];
        }
      }
    }

    // Step A: Compute de-periodicized wavelet luma `dePerY` across the entire frame first
    // so zero-crossing pixels never read un-notched neighboring stripe peaks in Step B.
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const idx = row + x;
        const dy0 = wY[idx];
        let periodicCut = 0.0;
        if (j >= 1 && j <= 3) {
          const dyH0 = hRowMean(wY, row, x);
          const spanH = step * 2;
          const xL = Math.max(0, x - spanH), xR = Math.min(width - 1, x + spanH);
          const sameL = xL !== x && Math.abs(gY0[row + xL] - gY0[idx]) < lumaSigma;
          const sameR = xR !== x && Math.abs(gY0[row + xR] - gY0[idx]) < lumaSigma;
          let hDiffY = 0.25;
          if (sameL && sameR) {
            hDiffY = 0.5 * (Math.abs(dyH0 - hRowMean(wY, row, xL)) + Math.abs(dyH0 - hRowMean(wY, row, xR)));
          } else if (sameL) {
            hDiffY = Math.abs(dyH0 - hRowMean(wY, row, xL));
          } else if (sameR) {
            hDiffY = Math.abs(dyH0 - hRowMean(wY, row, xR));
          }
          let maxCyc = 0.0;
          let maxChromaFlip = 0.0;
          let hasLumaFlip = false;
          for (const s1 of [Math.max(2, step), Math.max(2, Math.round(step * 1.45)), step * 2]) {
            const s2 = s1 * 2;
            const yU1 = Math.max(0, y - s1), yU2 = Math.max(0, y - s2);
            const yD1 = Math.min(height - 1, y + s1), yD2 = Math.min(height - 1, y + s2);
            const okU1 = yU1 !== y && Math.abs(gY0[yU1 * width + x] - gY0[idx]) < lumaSigma;
            const okU2 = yU2 !== y && Math.abs(gY0[yU2 * width + x] - gY0[idx]) < lumaSigma;
            const okD1 = yD1 !== y && Math.abs(gY0[yD1 * width + x] - gY0[idx]) < lumaSigma;
            const okD2 = yD2 !== y && Math.abs(gY0[yD2 * width + x] - gY0[idx]) < lumaSigma;
            const wyU1 = okU1 ? hRowMean(wY, yU1 * width, x) : 0.0;
            const wyU2 = okU2 ? hRowMean(wY, yU2 * width, x) : 0.0;
            const wyD1 = okD1 ? hRowMean(wY, yD1 * width, x) : 0.0;
            const wyD2 = okD2 ? hRowMean(wY, yD2 * width, x) : 0.0;
            if (-dyH0 * wyU1 > 0.0 || -dyH0 * wyD1 > 0.0) hasLumaFlip = true;
            const upCyc = -dyH0 * wyU1 > 0 && dyH0 * wyU2 > 0.02 * Math.abs(dyH0) ? Math.min(Math.abs(dyH0), Math.abs(wyU1), Math.abs(wyU2) * 1.1) : 0.0;
            const dnCyc = -dyH0 * wyD1 > 0 && dyH0 * wyD2 > 0.02 * Math.abs(dyH0) ? Math.min(Math.abs(dyH0), Math.abs(wyD1), Math.abs(wyD2) * 1.1) : 0.0;
            const symCyc =
              -dyH0 * wyU1 > 0 && -dyH0 * wyD1 > 0 && Math.min(Math.abs(wyU1), Math.abs(wyD1)) > 0.45 * Math.abs(dyH0)
                ? Math.min(Math.abs(dyH0), Math.min(Math.abs(wyU1), Math.abs(wyD1)) * 1.08)
                : 0.0;
            maxCyc = Math.max(maxCyc, upCyc, dnCyc, symCyc);
            if (wCb && okU1 && okD1) {
              const c0Cr = wCr[idx], u1Cr = wCr[yU1 * width + x], d1Cr = wCr[yD1 * width + x];
              const c0Cb = wCb[idx], u1Cb = wCb[yU1 * width + x], d1Cb = wCb[yD1 * width + x];
              const crFlip = -c0Cr * u1Cr > 0.0 || -c0Cr * d1Cr > 0.0 ? Math.abs(c0Cr) : 0.0;
              const cbFlip = -c0Cb * u1Cb > 0.0 || -c0Cb * d1Cb > 0.0 ? Math.abs(c0Cb) : 0.0;
              maxChromaFlip = Math.max(maxChromaFlip, crFlip, cbFlip);
            }
          }
          const coupledCut =
            hasLumaFlip && maxChromaFlip > 0.35 && hDiffY < 0.18 && Math.abs(dyH0) < 0.50
              ? Math.abs(dyH0) * Math.min(1.0, maxChromaFlip * 0.9)
              : 0.0;
          const rawCut = Math.max(maxCyc, coupledCut);
          if (rawCut > 0.01) {
            const hCoh = rawCut / (rawCut + hDiffY * 3.2 + 0.04);
            periodicCut = rawCut * hCoh * hCoh * 1.10;
          }
        }
        const absDy = Math.abs(dy0);
        dePerY[idx] = absDy > periodicCut ? Math.sign(dy0) * (absDy - periodicCut) : 0.0;
      }
    }

    // Step B: Edge-gated 3x3 covariance & orthogonal chroma-leak-free Bayesian detail posterior
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const idx = row + x;
        const gCenter = gY0[idx];
        const gateLim = lumaSigma * 1.5;
        const cLeft = Math.max(0, x - step * 2), cRight = Math.min(width - 1, x + step * 2);
        const okCL = Math.abs(gY0[row + cLeft] - gCenter) < gateLim;
        const okCR = Math.abs(gY0[row + cRight] - gCenter) < gateLim;
        const rowStripeCb = wCb
          ? okCL && okCR ? 0.5 * (wCb[row + cLeft] + wCb[row + cRight]) : okCL ? wCb[row + cLeft] : okCR ? wCb[row + cRight] : 0.0
          : 0.0;
        const rowStripeCr = wCr
          ? okCL && okCR ? 0.5 * (wCr[row + cLeft] + wCr[row + cRight]) : okCL ? wCr[row + cLeft] : okCR ? wCr[row + cRight] : 0.0
          : 0.0;

        let sigVarY = 0.0, covYCb = 0.0, covYCr = 0.0, varCb = 0.0, varCr = 0.0, oppChromaVar = 0.0, nValid = 0.0;
        for (const oy of [-step, 0, step]) {
          const yy = Math.max(0, Math.min(height - 1, y + oy)) * width;
          for (const ox of [-step, 0, step]) {
            const nIdx = yy + Math.max(0, Math.min(width - 1, x + ox));
            if (nIdx !== idx && Math.abs(gY0[nIdx] - gCenter) >= gateLim) continue;
            nValid += 1.0;
            const netVy = dePerY[nIdx];
            sigVarY += netVy * netVy;
            if (wCb) {
              const vcb = wCb[nIdx] - rowStripeCb, vcr = wCr[nIdx] - rowStripeCr;
              covYCb += netVy * vcb;
              covYCr += netVy * vcr;
              varCb += vcb * vcb;
              varCr += vcr * vcr;
              const vr = netVy + 1.402 * vcr, vg = netVy - 0.344136 * vcb - 0.714136 * vcr;
              if (vr * vg < 0.0) oppChromaVar += -vr * vg;
            }
          }
        }
        const invN = 1.0 / Math.max(1.0, nValid);
        sigVarY *= invN;
        covYCb *= invN;
        covYCr *= invN;
        varCb *= invN;
        varCr *= invN;
        oppChromaVar *= invN;

        const leakTaper = Math.max(0.0, Math.min(1.0, (2.6 - sigVarY) / 1.4));
        const is2DLeak = oppChromaVar > sigVarY * 1.4
          ? Math.max(0.0, Math.min(1.0, (oppChromaVar / (sigVarY + 0.04) - 1.4) / 2.0)) * leakTaper
          : 0.0;
        const bCb = Math.max(-0.8, Math.min(0.8, covYCb / (varCb + 0.08)));
        const bCr = Math.max(-0.8, Math.min(0.8, covYCr / (varCr + 0.08)));
        const explainedY = Math.max(0.0, bCb * covYCb + bCr * covYCr);
        const orthVarY = Math.max(0.0, sigVarY - is2DLeak * explainedY);
        const minPhysVar = Math.max(noiseVarY, 0.06);

        const bayesP = orthVarY > minPhysVar ? (orthVarY - minPhysVar) / orthVarY : 0.0;
        const sigStrength = Math.min(1.0, Math.max(0.0, (Math.sqrt(orthVarY) - Math.max(scaleNoiseY * 1.35, 0.24)) / 0.45));
        const pDetail = bayesP * sigStrength;
        if (pDetail > posteriorMap[idx]) posteriorMap[idx] = pDetail;
      }
    }
    curY.set(nextY);
    if (curCb) { curCb.set(nextCb); curCr.set(nextCr); }
  }
  return posteriorMap;
}

const K_B3 = [1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16];

/**
 * Full CPU implementation of the Universal 3-Way Mathematical Decomposition Engine
 * (Cross-Guided Dyadic À Trous Wavelet + BayesShrink + Color-Line Projection + Otsu Bimodal Edge Snap).
 * Matches the WebGPU streaming multi-pass compute pipeline closely.
 */
export function runBilateralCpu(srcRgba, width, height, options = {}) {
  const {
    radius = 32,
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

  const prior = resolveBayesianPrior(styleMode, cloudSensitivity);
  const totalPasses = Math.max(1, Math.min(3, Math.round(passes)));
  const pixelCount = width * height;
  const J = radius <= 16 ? 4 : radius <= 24 ? 5 : 6;
  const effectiveLumaSigma = lumaSigma * (prior.lumaRangeScale || 1.0);
  const inv2EY2 = 1.0 / (2.0 * effectiveLumaSigma * effectiveLumaSigma);
  const inv2EC2 = 1.0 / (2.0 * chromaSigma * chromaSigma);

  const runSinglePass = (inRgba, applyDither, buildMaps) => {
    const rawSigmaN = estimateDonohoNoiseSigma(inRgba, width, height);
    const sigmaN = rawSigmaN * prior.noiseScale;

    const Y0 = new Float32Array(pixelCount);
    const Cb0 = new Float32Array(pixelCount);
    const Cr0 = new Float32Array(pixelCount);

    for (let i = 0; i < pixelCount; i++) {
      const o = i * 4;
      const r = inRgba[o];
      const g = inRgba[o + 1];
      const b = inRgba[o + 2];
      Y0[i] = 0.299 * r + 0.587 * g + 0.114 * b;
      Cb0[i] = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0;
      Cr0[i] = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0;
    }

    const gY0 = new Float32Array(pixelCount);
    let sCb0 = null;
    let sCr0 = null;
    if (buildMaps) {
      sCb0 = new Float32Array(pixelCount);
      sCr0 = new Float32Array(pixelCount);
    }

    const preLim = lumaSigma * 2.2;
    for (let y = 0; y < height; y++) {
      const ym = Math.max(0, y - 1);
      const yp = Math.min(height - 1, y + 1);
      for (let x = 0; x < width; x++) {
        const xm = Math.max(0, x - 1);
        const xp = Math.min(width - 1, x + 1);
        const i11 = y * width + x;
        const c0 = Y0[i11];
        let gSum = 0.0;
        let gW = 0.0;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = dy < 0 ? ym : dy > 0 ? yp : y;
          const wy = dy === 0 ? 2.0 : 1.0;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = dx < 0 ? xm : dx > 0 ? xp : x;
            const v = Y0[yy * width + xx];
            if (Math.abs(v - c0) < preLim) {
              const wt = wy * (dx === 0 ? 2.0 : 1.0);
              gSum += v * wt;
              gW += wt;
            }
          }
        }
        gY0[i11] = gW > 0.0 ? gSum / gW : c0;
        if (buildMaps) {
          const i00 = ym * width + xm, i01 = ym * width + x, i02 = ym * width + xp;
          const i10 = y * width + xm,                       i12 = y * width + xp;
          const i20 = yp * width + xm, i21 = yp * width + x, i22 = yp * width + xp;
          sCb0[i11] = (Cb0[i00] + 2*Cb0[i01] + Cb0[i02] + 2*Cb0[i10] + 4*Cb0[i11] + 2*Cb0[i12] + Cb0[i20] + 2*Cb0[i21] + Cb0[i22]) * 0.0625;
          sCr0[i11] = (Cr0[i00] + 2*Cr0[i01] + Cr0[i02] + 2*Cr0[i10] + 4*Cr0[i11] + 2*Cr0[i12] + Cr0[i20] + 2*Cr0[i21] + Cr0[i22]) * 0.0625;
        }
      }
    }

    const curY = new Float32Array(Y0);
    const curCb = new Float32Array(Cb0);
    const curCr = new Float32Array(Cr0);
    const nextY = new Float32Array(pixelCount);
    const nextCb = new Float32Array(pixelCount);
    const nextCr = new Float32Array(pixelCount);
    const wY = new Float32Array(pixelCount);
    const dePerY = new Float32Array(pixelCount);
    const wCb = new Float32Array(pixelCount);
    const wCr = new Float32Array(pixelCount);

    const accDetailY = new Float32Array(pixelCount);
    const accDetailCb = new Float32Array(pixelCount);
    const accDetailCr = new Float32Array(pixelCount);
    const detailEnergyMap = buildMaps ? new Float32Array(pixelCount) : null;

    const hRowMean = (arr, rOff, cx) => {
      const xm = Math.max(0, cx - 2);
      const xp = Math.min(width - 1, cx + 2);
      return 0.25 * (arr[rOff + xm] + 2.0 * arr[rOff + cx] + arr[rOff + xp]);
    };

    // Streaming J-level Dyadic À Trous Wavelet Decomposition & Shrinkage
    for (let j = 0; j < J; j++) {
      const step = 1 << j;
      const scaleNoiseY = sigmaN / Math.pow(step, prior.noiseDecayExp);
      const noiseVarY = (scaleNoiseY * 1.25) ** 2;

      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const idx = y * width + x;
          const refY = gY0[idx];
          const refCb = curCb[idx];
          const refCr = curCr[idx];
          let sY = 0.0, sCb = 0.0, sCr = 0.0, wSum = 0.0;

          for (let ky = -2; ky <= 2; ky++) {
            const ny = Math.max(0, Math.min(height - 1, y + ky * step));
            const wyK = K_B3[ky + 2];
            const rBase = ny * width;

            for (let kx = -2; kx <= 2; kx++) {
              const nx = Math.max(0, Math.min(width - 1, x + kx * step));

              const nIdx = rBase + nx;
              const dY = gY0[nIdx] - refY;
              const dCb = curCb[nIdx] - refCb;
              const dCr = curCr[nIdx] - refCr;
              const expo = -(dY * dY) * inv2EY2 - (dCb * dCb + dCr * dCr) * inv2EC2;
              if (expo > -14.0) {
                const w = wyK * K_B3[kx + 2] * Math.exp(expo);
                sY += curY[nIdx] * w;
                sCb += curCb[nIdx] * w;
                sCr += curCr[nIdx] * w;
                wSum += w;
              }
            }
          }

          const nyVal = wSum > 1e-8 ? sY / wSum : curY[idx];
          const ncbVal = wSum > 1e-8 ? sCb / wSum : curCb[idx];
          const ncrVal = wSum > 1e-8 ? sCr / wSum : curCr[idx];
          nextY[idx] = nyVal;
          nextCb[idx] = ncbVal;
          nextCr[idx] = ncrVal;
          wY[idx] = curY[idx] - nyVal;
          wCb[idx] = curCb[idx] - ncbVal;
          wCr[idx] = curCr[idx] - ncrVal;
        }
      }

      // Stage 2b-1: Precompute de-periodicized wavelet luma `dePerY` across all pixels
      // so zero-crossing rows never read un-notched neighboring stripe peaks in Stage 2b-2.
      for (let y = 0; y < height; y++) {
        const row = y * width;
        for (let x = 0; x < width; x++) {
          const idx = row + x;
          const dy0 = wY[idx];
          let periodicCut = 0.0;

          if (j >= 1 && j <= 3) {
            const dyH0 = hRowMean(wY, row, x);
            const spanH = step * 2;
            const xL = Math.max(0, x - spanH);
            const xR = Math.min(width - 1, x + spanH);
            const sameL = xL !== x && Math.abs(gY0[row + xL] - gY0[idx]) < lumaSigma;
            const sameR = xR !== x && Math.abs(gY0[row + xR] - gY0[idx]) < lumaSigma;
            let hDiffY = 0.25;
            if (sameL && sameR) {
              hDiffY = 0.5 * (Math.abs(dyH0 - hRowMean(wY, row, xL)) + Math.abs(dyH0 - hRowMean(wY, row, xR)));
            } else if (sameL) {
              hDiffY = Math.abs(dyH0 - hRowMean(wY, row, xL));
            } else if (sameR) {
              hDiffY = Math.abs(dyH0 - hRowMean(wY, row, xR));
            }

            let maxCyc = 0.0;
            let maxChromaFlip = 0.0;
            let hasLumaFlip = false;
            const s1A = Math.max(2, step);
            const s1B = Math.max(2, Math.round(step * 1.45));
            const s1C = step * 2;
            const s1List = [s1A, s1B, s1C];

            for (let sc = 0; sc < 3; sc++) {
              const s1 = s1List[sc];
              const s2 = s1 * 2;
              const yU1 = Math.max(0, y - s1);
              const yU2 = Math.max(0, y - s2);
              const yD1 = Math.min(height - 1, y + s1);
              const yD2 = Math.min(height - 1, y + s2);

              const okU1 = yU1 !== y && Math.abs(gY0[yU1 * width + x] - gY0[idx]) < lumaSigma;
              const okU2 = yU2 !== y && Math.abs(gY0[yU2 * width + x] - gY0[idx]) < lumaSigma;
              const okD1 = yD1 !== y && Math.abs(gY0[yD1 * width + x] - gY0[idx]) < lumaSigma;
              const okD2 = yD2 !== y && Math.abs(gY0[yD2 * width + x] - gY0[idx]) < lumaSigma;

              const wyU1 = okU1 ? hRowMean(wY, yU1 * width, x) : 0.0;
              const wyU2 = okU2 ? hRowMean(wY, yU2 * width, x) : 0.0;
              const wyD1 = okD1 ? hRowMean(wY, yD1 * width, x) : 0.0;
              const wyD2 = okD2 ? hRowMean(wY, yD2 * width, x) : 0.0;

              if (-dyH0 * wyU1 > 0.0 || -dyH0 * wyD1 > 0.0) {
                hasLumaFlip = true;
              }

              const upCyc =
                -dyH0 * wyU1 > 0.0 && dyH0 * wyU2 > 0.02 * Math.abs(dyH0)
                  ? Math.min(Math.abs(dyH0), Math.abs(wyU1), Math.abs(wyU2) * 1.1)
                  : 0.0;
              const dnCyc =
                -dyH0 * wyD1 > 0.0 && dyH0 * wyD2 > 0.02 * Math.abs(dyH0)
                  ? Math.min(Math.abs(dyH0), Math.abs(wyD1), Math.abs(wyD2) * 1.1)
                  : 0.0;
              const symCyc =
                -dyH0 * wyU1 > 0.0 &&
                -dyH0 * wyD1 > 0.0 &&
                Math.min(Math.abs(wyU1), Math.abs(wyD1)) > 0.45 * Math.abs(dyH0)
                  ? Math.min(Math.abs(dyH0), Math.min(Math.abs(wyU1), Math.abs(wyD1)) * 1.08)
                  : 0.0;
              const cyc = Math.max(upCyc, dnCyc, symCyc);
              if (cyc > maxCyc) maxCyc = cyc;

              if (okU1 && okD1) {
                const c0Cr = wCr[idx], u1Cr = wCr[yU1 * width + x], d1Cr = wCr[yD1 * width + x];
                const c0Cb = wCb[idx], u1Cb = wCb[yU1 * width + x], d1Cb = wCb[yD1 * width + x];
                const crFlip = -c0Cr * u1Cr > 0.0 || -c0Cr * d1Cr > 0.0 ? Math.abs(c0Cr) : 0.0;
                const cbFlip = -c0Cb * u1Cb > 0.0 || -c0Cb * d1Cb > 0.0 ? Math.abs(c0Cb) : 0.0;
                maxChromaFlip = Math.max(maxChromaFlip, crFlip, cbFlip);
              }
            }

            const coupledSubLsbCut =
              hasLumaFlip && maxChromaFlip > 0.35 && hDiffY < 0.18 && Math.abs(dyH0) < 0.50
                ? Math.abs(dyH0) * Math.min(1.0, maxChromaFlip * 0.9)
                : 0.0;
            const rawCut = Math.max(maxCyc, coupledSubLsbCut);
            if (rawCut > 0.01) {
              const hCoherence = rawCut / (rawCut + hDiffY * 3.2 + 0.04);
              periodicCut = rawCut * hCoherence * hCoherence * 1.10;
            }
          }

          const absDy = Math.abs(dy0);
          dePerY[idx] = absDy > periodicCut ? Math.sign(dy0) * (absDy - periodicCut) : 0.0;
        }
      }

      // Stage 2b-2: Edge-gated 3x3 covariance, Gram-Schmidt chroma-leak subtraction, BayesShrink & Color-Line projection
      for (let y = 0; y < height; y++) {
        const row = y * width;
        for (let x = 0; x < width; x++) {
          const idx = row + x;
          const dePeriodicDy = dePerY[idx];

          const gCenter = gY0[idx];
          const gateLim = lumaSigma * 1.5;
          const cLeft = Math.max(0, x - step * 2);
          const cRight = Math.min(width - 1, x + step * 2);
          const okCL = Math.abs(gY0[row + cLeft] - gCenter) < gateLim;
          const okCR = Math.abs(gY0[row + cRight] - gCenter) < gateLim;
          const rowStripeCb = okCL && okCR ? 0.5 * (wCb[row + cLeft] + wCb[row + cRight]) : okCL ? wCb[row + cLeft] : okCR ? wCb[row + cRight] : 0.0;
          const rowStripeCr = okCL && okCR ? 0.5 * (wCr[row + cLeft] + wCr[row + cRight]) : okCL ? wCr[row + cLeft] : okCR ? wCr[row + cRight] : 0.0;

          let sigVarY = 0.0;
          let covYCb = 0.0;
          let covYCr = 0.0;
          let varCb = 0.0;
          let varCr = 0.0;
          let oppChromaVar = 0.0;
          let nValid = 0.0;

          for (let oy = -step; oy <= step; oy += step) {
            const yy = Math.max(0, Math.min(height - 1, y + oy)) * width;
            for (let ox = -step; ox <= step; ox += step) {
              const nIdx = yy + Math.max(0, Math.min(width - 1, x + ox));
              if (nIdx !== idx && Math.abs(gY0[nIdx] - gCenter) >= gateLim) continue;
              nValid += 1.0;
              const netVy = dePerY[nIdx];
              const vcb = wCb[nIdx] - rowStripeCb;
              const vcr = wCr[nIdx] - rowStripeCr;
              sigVarY += netVy * netVy;
              covYCb += netVy * vcb;
              covYCr += netVy * vcr;
              varCb += vcb * vcb;
              varCr += vcr * vcr;
              const vr = netVy + 1.402 * vcr;
              const vg = netVy - 0.344136 * vcb - 0.714136 * vcr;
              if (vr * vg < 0.0) oppChromaVar += -vr * vg;
            }
          }
          const invN = 1.0 / Math.max(1.0, nValid);
          sigVarY *= invN;
          covYCb *= invN;
          covYCr *= invN;
          varCb *= invN;
          varCr *= invN;
          oppChromaVar *= invN;

          const leakTaper = Math.max(0.0, Math.min(1.0, (2.6 - sigVarY) / 1.4));
          const is2DChromaLeak =
            oppChromaVar > sigVarY * 1.6
              ? Math.max(0.0, Math.min(1.0, (oppChromaVar / (sigVarY + 0.04) - 1.6) / 2.2)) * leakTaper
              : 0.0;

          // Gram-Schmidt orthogonal subtraction of anti-phase chroma bleed leakage from luminance Y:
          // preserves uncorrelated luminance structures (e.g. thin clouds sitting under 2D color bleed)
          // while zeroing out fake luma ripples induced by R/G opponent-chroma blotches.
          const leakBCb = Math.max(-0.8, Math.min(0.8, covYCb / (varCb + 0.08)));
          const leakBCr = Math.max(-0.8, Math.min(0.8, covYCr / (varCr + 0.08)));
          const explainedLeakVarY = Math.max(0.0, leakBCb * covYCb + leakBCr * covYCr);
          const orthSigVarY = Math.max(0.0, sigVarY - is2DChromaLeak * explainedLeakVarY);
          const cVcb0 = wCb[idx] - rowStripeCb;
          const cVcr0 = wCr[idx] - rowStripeCr;
          const orthDePeriodicDy =
            dePeriodicDy - is2DChromaLeak * (leakBCb * cVcb0 + leakBCr * cVcr0);

          const effNoiseVarY = noiseVarY * (1.0 + is2DChromaLeak * 4.0);
          const bayesKeepY = orthSigVarY > effNoiseVarY ? (orthSigVarY - effNoiseVarY) / orthSigVarY : 0.0;
          const keepW_Y = Math.max(prior.minBayesKeep, bayesKeepY);

          const keptDY = orthDePeriodicDy * keepW_Y;
          accDetailY[idx] += keptDY;
          if (detailEnergyMap) {
            detailEnergyMap[idx] += Math.abs(keptDY);
          }

          const chromaRatio = (Math.abs(covYCb) + Math.abs(covYCr)) / (sigVarY + 0.25);
          const rank1Gate =
            oppChromaVar > sigVarY * 1.2 || sigVarY < 0.28
              ? 0.0
              : Math.min(1.0, Math.max(0.0, (1.10 - chromaRatio) / 0.45));
          const aCb = Math.max(-0.65, Math.min(0.65, (covYCb / (sigVarY + 0.50)) * rank1Gate));
          const aCr = Math.max(-0.65, Math.min(0.65, (covYCr / (sigVarY + 0.50)) * rank1Gate));

          let keptDCb = aCb * keptDY;
          let keptDCr = aCr * keptDY;

          if (prior.isoDabKeep > 0.01) {
            const hChromaVar =
              (wCb[row + cRight] - wCb[row + cLeft]) ** 2 + (wCr[row + cRight] - wCr[row + cLeft]) ** 2;
            const yUp = Math.max(0, y - step * 2) * width + x;
            const yDn = Math.min(height - 1, y + step * 2) * width + x;
            const vChromaVar = (wCb[yDn] - wCb[yUp]) ** 2 + (wCr[yDn] - wCr[yUp]) ** 2;
            const iso2D = hChromaVar / (hChromaVar + vChromaVar + 0.25);
            const dabW = prior.isoDabKeep * Math.min(1.0, iso2D * 1.8);
            keptDCb = keptDCb * (1.0 - dabW) + (wCb[idx] - rowStripeCb) * dabW;
            keptDCr = keptDCr * (1.0 - dabW) + (wCr[idx] - rowStripeCr) * dabW;
          }

          accDetailCb[idx] += keptDCb;
          accDetailCr[idx] += keptDCr;
        }
      }

      curY.set(nextY);
      curCb.set(nextCb);
      curCr.set(nextCr);
    }

    const reconY = new Float32Array(pixelCount);
    const reconCb = new Float32Array(pixelCount);
    const reconCr = new Float32Array(pixelCount);
    for (let i = 0; i < pixelCount; i++) {
      reconY[i] = curY[i] + accDetailY[i];
      reconCb[i] = curCb[i] + accDetailCb[i];
      reconCr[i] = curCr[i] + accDetailCr[i];
    }

    const cleaned = new Uint8ClampedArray(pixelCount * 4);
    const naturalBoost = buildMaps ? new Uint8ClampedArray(pixelCount * 4) : null;
    const isolatedMap = buildMaps ? new Uint8ClampedArray(pixelCount * 4) : null;
    const regimeMap = buildMaps ? new Uint8ClampedArray(pixelCount * 4) : null;

    let stepCount = 0;
    let bleedCleanCount = 0;
    let detailKeepCount = 0;

    // Final Pass: Otsu Bimodal 2-Tone Step Color-Line Projection, Output & 3-Class Diagnostic Map
    for (let y = 0; y < height; y++) {
      const ym1 = Math.max(0, y - 1);
      const yp1 = Math.min(height - 1, y + 1);
      const ym2 = Math.max(0, y - 2);
      const yp2 = Math.min(height - 1, y + 2);

      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        let fY = reconY[idx];
        let fCb = reconCb[idx];
        let fCr = reconCr[idx];

        const xm1 = Math.max(0, x - 1);
        const xp1 = Math.min(width - 1, x + 1);
        let min3 = 255.0;
        let max3 = 0.0;
        for (let yy = ym1; yy <= yp1; yy++) {
          const rO = yy * width;
          for (let xx = xm1; xx <= xp1; xx++) {
            const v = Y0[rO + xx];
            if (v < min3) min3 = v;
            if (v > max3) max3 = v;
          }
        }
        const localRange = max3 - min3;
        const rangeGate = Math.min(1.0, Math.max(0.0, (localRange - 10.0) / 8.0));
        const chromaProjStrength = Math.min(0.92, Math.max(0.0, prior.edgeSnap * 1.85));
        let bimodalWeight = 0.0;
        let mLoY = 0.0, mLoCb = 128.0, mLoCr = 128.0;
        let mHiY = 255.0, mHiCb = 128.0, mHiCr = 128.0;
        let diffHiLo = 0.0;

        if (rangeGate > 0.001 && chromaProjStrength > 0.01) {
          const xm2 = Math.max(0, x - 2);
          const xp2 = Math.min(width - 1, x + 2);
          const midThr = 0.5 * (min3 + max3);
          const invSpan = 1.0 / Math.max(4.0, 0.36 * localRange);
          let nLo = 0.0, yLo = 0.0, cbLo = 0.0, crLo = 0.0;
          let nHi = 0.0, yHi = 0.0, cbHi = 0.0, crHi = 0.0;
          let ySum = 0.0, ySum2 = 0.0, cnt = 0.0;

          for (let yy = ym2; yy <= yp2; yy++) {
            const rO = yy * width;
            for (let xx = xm2; xx <= xp2; xx++) {
              const p = rO + xx;
              const py = reconY[p];
              const pcb = reconCb[p];
              const pcr = reconCr[p];
              ySum += py;
              ySum2 += py * py;
              cnt += 1.0;

              const wHi = Math.min(1.0, Math.max(0.0, 0.5 + (py - midThr) * invSpan));
              const wLo = 1.0 - wHi;
              nLo += wLo;
              yLo += py * wLo;
              cbLo += pcb * wLo;
              crLo += pcr * wLo;
              nHi += wHi;
              yHi += py * wHi;
              cbHi += pcb * wHi;
              crHi += pcr * wHi;
            }
          }

          const countGate = Math.min(1.0, Math.max(0.0, (Math.min(nLo, nHi) - 1.5) / 2.5));
          if (countGate > 0.001) {
            mLoY = yLo / Math.max(1e-4, nLo);
            mLoCb = cbLo / Math.max(1e-4, nLo);
            mLoCr = crLo / Math.max(1e-4, nLo);
            mHiY = yHi / Math.max(1e-4, nHi);
            mHiCb = cbHi / Math.max(1e-4, nHi);
            mHiCr = crHi / Math.max(1e-4, nHi);
            diffHiLo = mHiY - mLoY;

            const meanY = ySum / cnt;
            const totVar = Math.max(1e-4, ySum2 / cnt - meanY * meanY);
            const betweenVar = (nLo / cnt) * (nHi / cnt) * diffHiLo * diffHiLo;
            const otsuEta = betweenVar / totVar;

            const otsuGate = Math.min(1.0, Math.max(0.0, (otsuEta - 0.55) / 0.22));
            const sepGate = Math.min(1.0, Math.max(0.0, (diffHiLo - 10.0) / 6.0));
            bimodalWeight = rangeGate * countGate * otsuGate * sepGate;
          }
        }

        // Lock subpixel anti-aliased luminance strictly to original Y0 on edges to eliminate temporal video shimmer
        const edgeFlag = Math.max(bimodalWeight, Math.min(1.0, Math.max(0.0, (localRange - 14.0) / 12.0)));
        const edgeLumaLock = Math.max(bimodalWeight, Math.min(1.0, Math.max(0.0, (localRange - 9.0) / 11.0)));
        fY = fY + (Y0[idx] - fY) * edgeLumaLock;

        // Project ONLY chroma (Cb, Cr) continuously onto the 2-tone Color Line [mLo, mHi]
        if (bimodalWeight > 0.001 && diffHiLo > 1e-3) {
          const t = Math.min(1.0, Math.max(0.0, (fY - mLoY) / diffHiLo));
          const cleanLineCb = mLoCb + t * (mHiCb - mLoCb);
          const cleanLineCr = mLoCr + t * (mHiCr - mLoCr);
          const projW = bimodalWeight * chromaProjStrength;
          fCb = fCb + (cleanLineCb - fCb) * projW;
          fCr = fCr + (cleanLineCr - fCr) * projW;
        }

        let cleanR = fY + 1.402 * (fCr - 128.0);
        let cleanG = fY - 0.344136 * (fCb - 128.0) - 0.714136 * (fCr - 128.0);
        let cleanB = fY + 1.772 * (fCb - 128.0);

        const ditherScale = 1.0 - edgeLumaLock;
        if (applyDither && ditherScale > 0.01) {
          const d = (hash01(x, y, 0) - hash01(x, y, 1)) * 0.45 * ditherScale;
          cleanR += d;
          cleanG += d;
          cleanB += d;
        }

        const o = idx * 4;
        const alpha = inRgba[o + 3];
        cleaned[o] = Math.round(cleanR);
        cleaned[o + 1] = Math.round(cleanG);
        cleaned[o + 2] = Math.round(cleanB);
        cleaned[o + 3] = alpha;

        if (buildMaps) {
          // Exact removed artifact residual (`smoothedOrig - cleanedModel`) for inspection views ② & ③!
          const ym = Math.max(0, y - 1), yp = Math.min(height - 1, y + 1);
          const xm = Math.max(0, x - 1), xp = Math.min(width - 1, x + 1);
          const sY0 =
            (Y0[ym * width + xm] + 2 * Y0[ym * width + x] + Y0[ym * width + xp] +
              2 * Y0[y * width + xm] + 4 * Y0[idx] + 2 * Y0[y * width + xp] +
              Y0[yp * width + xm] + 2 * Y0[yp * width + x] + Y0[yp * width + xp]) * 0.0625;
          const resY = sY0 - fY;
          const resCb = sCb0[idx] - fCb;
          const resCr = sCr0[idx] - fCr;

          const bstY = fY + resY * lumaBoost;
          const bstCb = fCb + resCb * chromaBoost;
          const bstCr = fCr + resCr * chromaBoost;
          naturalBoost[o] = bstY + 1.402 * (bstCr - 128.0);
          naturalBoost[o + 1] = bstY - 0.344136 * (bstCb - 128.0) - 0.714136 * (bstCr - 128.0);
          naturalBoost[o + 2] = bstY + 1.772 * (bstCb - 128.0);
          naturalBoost[o + 3] = alpha;

          const ctxY = 128.0 + (Y0[idx] - 128.0) * 0.18 + resY * (lumaBoost * 1.15);
          const mapCb = 128.0 + resCb * (chromaBoost * 1.15);
          const mapCr = 128.0 + resCr * (chromaBoost * 1.15);
          isolatedMap[o] = ctxY + 1.402 * (mapCr - 128.0);
          isolatedMap[o + 1] = ctxY - 0.344136 * (mapCb - 128.0) - 0.714136 * (mapCr - 128.0);
          isolatedMap[o + 2] = ctxY + 1.772 * (mapCb - 128.0);
          isolatedMap[o + 3] = alpha;

          // ⑥ 3-Class Mathematical Decomposition Diagnostic Map:
          //  - Class ① (White-Magenta #f5d0fe): Bimodal Step / Binarized Boundary (Otsu Color-Line Projected)
          //  - Class ② (Coral-Red #ff4d6d over Deep Cyan #1ea8d8): Erased Bleed & Periodic Stripes / Flat Rank-0
          //  - Class ③ (Emerald Green #10d988): Preserved Scene Detail (Clouds, Grain, Foliage, Gradients)
          const erasedMag = Math.hypot(resCb, resCr) * 1.35 + Math.abs(resY) * 0.9;
          const detailMag = detailEnergyMap[idx];
          const wStep = edgeFlag;
          const wDetail = (1.0 - wStep) * Math.min(1.0, Math.max(0.0, (detailMag - 0.45) / 2.2));
          const wBleed = (1.0 - wStep) * Math.min(1.0, erasedMag / 2.2);
          const wFlat = Math.max(0.0, 1.0 - wStep - Math.max(wDetail, wBleed * 0.65));

          if (wStep >= 0.45) stepCount++;
          else if (wDetail >= 0.35) detailKeepCount++;
          else bleedCleanCount++;

          const dimR = inRgba[o] * 0.30;
          const dimG = inRgba[o + 1] * 0.30;
          const dimB = inRgba[o + 2] * 0.30;

          regimeMap[o] = Math.min(
            255,
            Math.round(dimR + 245 * wStep * 0.78 + 255 * wBleed * 0.68 + 18 * wDetail * 0.55 + 25 * wFlat * 0.35)
          );
          regimeMap[o + 1] = Math.min(
            255,
            Math.round(dimG + 205 * wStep * 0.72 + 58 * wBleed * 0.30 + 225 * wDetail * 0.72 + 165 * wFlat * 0.55)
          );
          regimeMap[o + 2] = Math.min(
            255,
            Math.round(dimB + 255 * wStep * 0.82 + 95 * wBleed * 0.35 + 135 * wDetail * 0.55 + 225 * wFlat * 0.68)
          );
          regimeMap[o + 3] = alpha;
        }
      }
    }

    const tot = Math.max(1, pixelCount);
    const stepPct = Number(((stepCount / tot) * 100).toFixed(1));
    const cleanPct = Number(((bleedCleanCount / tot) * 100).toFixed(1));
    const detailPct = Number(Math.max(0, 100 - stepPct - cleanPct).toFixed(1));

    return {
      cleaned,
      naturalBoost,
      isolatedMap,
      regimeMap,
      celAreaPct: cleanPct,
      regimeStats: {
        stepPct,
        cleanPct,
        detailPct,
        sigmaN: Number(rawSigmaN.toFixed(2)),
      },
    };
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
    regimeStats: first.regimeStats,
    detailRetentionPct,
    beforeMetrics,
    afterMetrics,
  };
}
