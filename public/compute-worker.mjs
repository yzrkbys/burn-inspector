import {
  runBilateralCpu,
  flattenConnectedBackground,
  computeBurnMetrics,
  computeDetailRetention,
  estimateDonohoNoiseSigma,
  resolveBayesianPrior,
  STYLE_MODES,
} from './compute-core.mjs';

const WORKGROUP_SIZE = 64;
const DEFAULT_MAX_BINDING_BYTES = 128 * 1024 * 1024;
const MAX_WAVELET_LEVELS = 6;
const GLOBAL_PARAMS_BYTE_SIZE = 48; // 12 * 4 bytes (16-byte aligned)
const LEVEL_PARAMS_BYTE_SIZE = 64; // 16 * 4 bytes (16-byte aligned)

let gpu = undefined; // undefined until first run, null when fallen back to CPU
let queue = Promise.resolve();

self.addEventListener('message', ({ data }) => {
  const { jobId, rgbaBuffer, width, height, options } = data;
  queue = queue
    .then(() => processJob(jobId, new Uint8ClampedArray(rgbaBuffer), width, height, options))
    .catch((err) => {
      self.postMessage({ jobId, error: err?.message || String(err) });
    });
});

async function createGpuDevice({ largeBuffers = false, neededBytes = 0 } = {}) {
  if (!('gpu' in navigator)) return null;
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return null;

    const requiredLimits = {};
    if (largeBuffers) {
      requiredLimits.maxBufferSize = Math.min(neededBytes, adapter.limits.maxBufferSize);
      requiredLimits.maxStorageBufferBindingSize = Math.min(
        neededBytes,
        adapter.limits.maxStorageBufferBindingSize
      );
    }
    const device = await adapter.requestDevice({
      requiredFeatures: [],
      requiredLimits,
    });
    return device;
  } catch {
    return null;
  }
}

// Stage 1: Unpack RGBA, compute YCbCr + edge-stopped 3x3 guide luma gY0, initialize curBuf & accDetailBuf
const PREP_GUIDE_SHADER_CODE = /* wgsl */ `
struct GlobalParams {
  width: u32,
  height: u32,
  count: u32,
  dither: u32,
  buildMaps: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
  edgeSnap: f32,
  lumaBoost: f32,
  chromaBoost: f32,
  preLim: f32,
};

@group(0) @binding(0) var<uniform> params: GlobalParams;
@group(0) @binding(1) var<storage, read> srcPacked: array<u32>;
@group(0) @binding(2) var<storage, read_write> guideOut: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> curOut: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> accDetailOut: array<vec4f>;

fn unpackRgb(p: u32) -> vec3f {
  return vec3f(
    f32(p & 0xffu),
    f32((p >> 8u) & 0xffu),
    f32((p >> 16u) & 0xffu)
  );
}

fn rgbToYCbCr(rgb: vec3f) -> vec3f {
  let y  =  0.299 * rgb.x + 0.587 * rgb.y + 0.114 * rgb.z;
  let cb = -0.168736 * rgb.x - 0.331264 * rgb.y + 0.5 * rgb.z + 128.0;
  let cr =  0.5 * rgb.x - 0.418688 * rgb.y - 0.081312 * rgb.z + 128.0;
  return vec3f(y, cb, cr);
}

fn lumaFromPacked(p: u32) -> f32 {
  let r = f32(p & 0xffu);
  let g = f32((p >> 8u) & 0xffu);
  let b = f32((p >> 16u) & 0xffu);
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn prepGuideMain(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let idx = id.x + id.y * groups.x * ${WORKGROUP_SIZE}u;
  if (idx >= params.count) { return; }

  let w = i32(params.width);
  let h = i32(params.height);
  let x = i32(idx % params.width);
  let y = i32(idx / params.width);

  let ycc = rgbToYCbCr(unpackRgb(srcPacked[idx]));
  let c0 = ycc.x;

  var gSum = 0.0;
  var gW = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    let yy = u32(clamp(y + dy, 0, h - 1));
    let wy = select(1.0, 2.0, dy == 0);
    for (var dx = -1; dx <= 1; dx++) {
      let xx = u32(clamp(x + dx, 0, w - 1));
      let v = lumaFromPacked(srcPacked[yy * params.width + xx]);
      if (abs(v - c0) < params.preLim) {
        let wt = wy * select(1.0, 2.0, dx == 0);
        gSum += v * wt;
        gW += wt;
      }
    }
  }
  let gY0 = select(c0, gSum / max(gW, 1e-6), gW > 0.0);

  guideOut[idx] = vec4f(ycc.x, ycc.y, ycc.z, gY0);
  curOut[idx] = vec4f(ycc.x, ycc.y, ycc.z, 0.0);
  accDetailOut[idx] = vec4f(0.0);
}
`;

// Stage 2a: Cross-Guided Edge-Avoiding Dyadic B3-Spline A Trous Wavelet Step
const ATROUS_STEP_SHADER_CODE = /* wgsl */ `
struct LevelParams {
  width: u32,
  height: u32,
  count: u32,
  levelIdx: u32,
  step: i32,
  s1A: i32,
  s1B: i32,
  s1C: i32,
  lumaSigma: f32,
  inv2EY2: f32,
  inv2EC2: f32,
  scaleNoiseY: f32,
  noiseVarY: f32,
  isoDabKeep: f32,
  minBayesKeep: f32,
  pad0: f32,
};

@group(0) @binding(0) var<uniform> params: LevelParams;
@group(0) @binding(1) var<storage, read> guideBuf: array<vec4f>;
@group(0) @binding(2) var<storage, read> curIn: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> nextOut: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> waveOut: array<vec4f>;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn atrousStepMain(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let idx = id.x + id.y * groups.x * ${WORKGROUP_SIZE}u;
  if (idx >= params.count) { return; }

  let w = i32(params.width);
  let h = i32(params.height);
  let x = i32(idx % params.width);
  let y = i32(idx / params.width);

  let refY = guideBuf[idx].w;
  let curCenter = curIn[idx].xyz;
  let k1D = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);

  var acc = vec3f(0.0);
  var wSum = 0.0;

  for (var ky = -2; ky <= 2; ky++) {
    let ny = u32(clamp(y + ky * params.step, 0, h - 1));
    let wyK = k1D[ky + 2];
    let rBase = ny * params.width;
    for (var kx = -2; kx <= 2; kx++) {
      let nx = u32(clamp(x + kx * params.step, 0, w - 1));
      let nIdx = rBase + nx;
      let dY = guideBuf[nIdx].w - refY;
      let nCur = curIn[nIdx].xyz;
      let dCb = nCur.y - curCenter.y;
      let dCr = nCur.z - curCenter.z;
      let expo = -(dY * dY) * params.inv2EY2 - (dCb * dCb + dCr * dCr) * params.inv2EC2;
      if (expo > -14.0) {
        let wt = wyK * k1D[kx + 2] * exp(expo);
        acc += nCur * wt;
        wSum += wt;
      }
    }
  }

  let nextVal = select(curCenter, acc / max(wSum, 1e-8), wSum > 1e-8);
  let diff = curCenter - nextVal;
  nextOut[idx] = vec4f(nextVal, 0.0);
  // Store initial wY in .w as well so levels without periodic comb notch (j=0, j>=4) have dePerY ready
  waveOut[idx] = vec4f(diff, diff.x);
}
`;

// Stage 2b-1: Precompute 2-Cycle Axial Periodic Comb Soft-Thresholding into waveIo.w across all pixels
const NOTCH_PERIODIC_SHADER_CODE = /* wgsl */ `
struct LevelParams {
  width: u32,
  height: u32,
  count: u32,
  levelIdx: u32,
  step: i32,
  s1A: i32,
  s1B: i32,
  s1C: i32,
  lumaSigma: f32,
  inv2EY2: f32,
  inv2EC2: f32,
  scaleNoiseY: f32,
  noiseVarY: f32,
  isoDabKeep: f32,
  minBayesKeep: f32,
  pad0: f32,
};

@group(0) @binding(0) var<uniform> params: LevelParams;
@group(0) @binding(1) var<storage, read> guideBuf: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> waveIo: array<vec4f>;

fn hRowMeanY(rOff: u32, cx: i32, w: i32) -> f32 {
  let xm = u32(max(0, cx - 2));
  let xp = u32(min(w - 1, cx + 2));
  let ux = u32(cx);
  return 0.25 * (waveIo[rOff + xm].x + 2.0 * waveIo[rOff + ux].x + waveIo[rOff + xp].x);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn notchPeriodicMain(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let idx = id.x + id.y * groups.x * ${WORKGROUP_SIZE}u;
  if (idx >= params.count) { return; }

  let w = i32(params.width);
  let h = i32(params.height);
  let x = i32(idx % params.width);
  let y = i32(idx / params.width);
  let ux = u32(x);
  let row = u32(y) * params.width;

  let w0 = waveIo[idx].xyz;
  let dy0 = w0.x;
  let g0 = guideBuf[idx].w;

  let dyH0 = hRowMeanY(row, x, w);
  let spanH = params.step * 2;
  let xL = max(0, x - spanH);
  let xR = min(w - 1, x + spanH);
  let sameL = (xL != x) && (abs(guideBuf[row + u32(xL)].w - g0) < params.lumaSigma);
  let sameR = (xR != x) && (abs(guideBuf[row + u32(xR)].w - g0) < params.lumaSigma);

  var hDiffY = 0.25;
  if (sameL && sameR) {
    hDiffY = 0.5 * (abs(dyH0 - hRowMeanY(row, xL, w)) + abs(dyH0 - hRowMeanY(row, xR, w)));
  } else if (sameL) {
    hDiffY = abs(dyH0 - hRowMeanY(row, xL, w));
  } else if (sameR) {
    hDiffY = abs(dyH0 - hRowMeanY(row, xR, w));
  }

  var maxCyc = 0.0;
  var maxChromaFlip = 0.0;
  var hasLumaFlip = false;
  let s1List = array<i32, 3>(params.s1A, params.s1B, params.s1C);

  for (var sc = 0; sc < 3; sc++) {
    let s1 = s1List[sc];
    let s2 = s1 * 2;
    let yU1 = max(0, y - s1);
    let yU2 = max(0, y - s2);
    let yD1 = min(h - 1, y + s1);
    let yD2 = min(h - 1, y + s2);

    let okU1 = (yU1 != y) && (abs(guideBuf[u32(yU1) * params.width + ux].w - g0) < params.lumaSigma);
    let okU2 = (yU2 != y) && (abs(guideBuf[u32(yU2) * params.width + ux].w - g0) < params.lumaSigma);
    let okD1 = (yD1 != y) && (abs(guideBuf[u32(yD1) * params.width + ux].w - g0) < params.lumaSigma);
    let okD2 = (yD2 != y) && (abs(guideBuf[u32(yD2) * params.width + ux].w - g0) < params.lumaSigma);

    let wyU1 = select(0.0, hRowMeanY(u32(yU1) * params.width, x, w), okU1);
    let wyU2 = select(0.0, hRowMeanY(u32(yU2) * params.width, x, w), okU2);
    let wyD1 = select(0.0, hRowMeanY(u32(yD1) * params.width, x, w), okD1);
    let wyD2 = select(0.0, hRowMeanY(u32(yD2) * params.width, x, w), okD2);

    if ((-dyH0 * wyU1 > 0.0) || (-dyH0 * wyD1 > 0.0)) {
      hasLumaFlip = true;
    }

    let absH0 = abs(dyH0);
    let upCond = (-dyH0 * wyU1 > 0.0) && (dyH0 * wyU2 > 0.02 * absH0);
    let dnCond = (-dyH0 * wyD1 > 0.0) && (dyH0 * wyD2 > 0.02 * absH0);
    let symCond = (-dyH0 * wyU1 > 0.0) && (-dyH0 * wyD1 > 0.0) && (min(abs(wyU1), abs(wyD1)) > 0.45 * absH0);

    let upCyc = select(0.0, min(absH0, min(abs(wyU1), abs(wyU2) * 1.1)), upCond);
    let dnCyc = select(0.0, min(absH0, min(abs(wyD1), abs(wyD2) * 1.1)), dnCond);
    let symCyc = select(0.0, min(absH0, min(abs(wyU1), abs(wyD1)) * 1.08), symCond);
    maxCyc = max(maxCyc, max(max(upCyc, dnCyc), symCyc));

    if (okU1 && okD1) {
      let u1W = waveIo[u32(yU1) * params.width + ux];
      let d1W = waveIo[u32(yD1) * params.width + ux];
      let crFlip = select(0.0, abs(w0.z), (-w0.z * u1W.z > 0.0) || (-w0.z * d1W.z > 0.0));
      let cbFlip = select(0.0, abs(w0.y), (-w0.y * u1W.y > 0.0) || (-w0.y * d1W.y > 0.0));
      maxChromaFlip = max(maxChromaFlip, max(crFlip, cbFlip));
    }
  }

  let coupledCond = hasLumaFlip && (maxChromaFlip > 0.35) && (hDiffY < 0.18) && (abs(dyH0) < 0.50);
  let coupledSubLsbCut = select(0.0, abs(dyH0) * min(1.0, maxChromaFlip * 0.9), coupledCond);
  let rawCut = max(maxCyc, coupledSubLsbCut);
  var periodicCut = 0.0;
  if (rawCut > 0.01) {
    let hCoh = rawCut / (rawCut + hDiffY * 3.2 + 0.04);
    periodicCut = rawCut * hCoh * hCoh * 1.10;
  }

  let absDy = abs(dy0);
  let dePerY = select(0.0, sign(dy0) * (absDy - periodicCut), absDy > periodicCut);
  waveIo[idx].w = dePerY;
}
`;

// Stage 2b-2: Edge-Gated 3x3 Covariance, Gram-Schmidt Chroma-Leak Subtraction, BayesShrink & Color-Line Projection
const SHRINK_STEP_SHADER_CODE = /* wgsl */ `
struct LevelParams {
  width: u32,
  height: u32,
  count: u32,
  levelIdx: u32,
  step: i32,
  s1A: i32,
  s1B: i32,
  s1C: i32,
  lumaSigma: f32,
  inv2EY2: f32,
  inv2EC2: f32,
  scaleNoiseY: f32,
  noiseVarY: f32,
  isoDabKeep: f32,
  minBayesKeep: f32,
  pad0: f32,
};

@group(0) @binding(0) var<uniform> params: LevelParams;
@group(0) @binding(1) var<storage, read> guideBuf: array<vec4f>;
@group(0) @binding(2) var<storage, read> waveIn: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> accDetailIo: array<vec4f>;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn shrinkStepMain(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let idx = id.x + id.y * groups.x * ${WORKGROUP_SIZE}u;
  if (idx >= params.count) { return; }

  let w = i32(params.width);
  let h = i32(params.height);
  let x = i32(idx % params.width);
  let y = i32(idx / params.width);
  let ux = u32(x);
  let row = u32(y) * params.width;

  let wCenter = waveIn[idx];
  let dePeriodicDy = wCenter.w;
  let gCenter = guideBuf[idx].w;
  let gateLim = params.lumaSigma * 1.5;

  let cLeft = u32(max(0, x - params.step * 2));
  let cRight = u32(min(w - 1, x + params.step * 2));
  let okCL = abs(guideBuf[row + cLeft].w - gCenter) < gateLim;
  let okCR = abs(guideBuf[row + cRight].w - gCenter) < gateLim;
  let wLeft = waveIn[row + cLeft];
  let wRight = waveIn[row + cRight];

  var rowStripeCb = 0.0;
  var rowStripeCr = 0.0;
  if (okCL && okCR) {
    rowStripeCb = 0.5 * (wLeft.y + wRight.y);
    rowStripeCr = 0.5 * (wLeft.z + wRight.z);
  } else if (okCL) {
    rowStripeCb = wLeft.y;
    rowStripeCr = wLeft.z;
  } else if (okCR) {
    rowStripeCb = wRight.y;
    rowStripeCr = wRight.z;
  }

  var sigVarY = 0.0;
  var covYCb = 0.0;
  var covYCr = 0.0;
  var varCb = 0.0;
  var varCr = 0.0;
  var oppChromaVar = 0.0;
  var nValid = 0.0;

  for (var ky = -1; ky <= 1; ky++) {
    let yy = u32(clamp(y + ky * params.step, 0, h - 1)) * params.width;
    for (var kx = -1; kx <= 1; kx++) {
      let xx = u32(clamp(x + kx * params.step, 0, w - 1));
      let nIdx = yy + xx;
      if ((nIdx == idx) || (abs(guideBuf[nIdx].w - gCenter) < gateLim)) {
        nValid += 1.0;
        let nW = waveIn[nIdx];
        let netVy = nW.w;
        let vcb = nW.y - rowStripeCb;
        let vcr = nW.z - rowStripeCr;
        sigVarY += netVy * netVy;
        covYCb += netVy * vcb;
        covYCr += netVy * vcr;
        varCb += vcb * vcb;
        varCr += vcr * vcr;
        let vr = netVy + 1.402 * vcr;
        let vg = netVy - 0.344136 * vcb - 0.714136 * vcr;
        if (vr * vg < 0.0) {
          oppChromaVar += -vr * vg;
        }
      }
    }
  }
  let invN = 1.0 / max(1.0, nValid);
  sigVarY *= invN;
  covYCb *= invN;
  covYCr *= invN;
  varCb *= invN;
  varCr *= invN;
  oppChromaVar *= invN;

  let leakTaper = clamp((2.6 - sigVarY) / 1.4, 0.0, 1.0);
  let is2DChromaLeak = select(
    0.0,
    clamp((oppChromaVar / (sigVarY + 0.04) - 1.6) / 2.2, 0.0, 1.0) * leakTaper,
    oppChromaVar > sigVarY * 1.6
  );

  let leakBCb = clamp(covYCb / (varCb + 0.08), -0.8, 0.8);
  let leakBCr = clamp(covYCr / (varCr + 0.08), -0.8, 0.8);
  let explainedLeakVarY = max(0.0, leakBCb * covYCb + leakBCr * covYCr);
  let orthSigVarY = max(0.0, sigVarY - is2DChromaLeak * explainedLeakVarY);
  let cVcb0 = wCenter.y - rowStripeCb;
  let cVcr0 = wCenter.z - rowStripeCr;
  let orthDePeriodicDy = dePeriodicDy - is2DChromaLeak * (leakBCb * cVcb0 + leakBCr * cVcr0);

  let effNoiseVarY = params.noiseVarY * (1.0 + is2DChromaLeak * 4.0);
  let bayesKeepY = select(0.0, (orthSigVarY - effNoiseVarY) / orthSigVarY, orthSigVarY > effNoiseVarY);
  let keepW_Y = max(params.minBayesKeep, bayesKeepY);
  let keptDY = orthDePeriodicDy * keepW_Y;

  let chromaRatio = (abs(covYCb) + abs(covYCr)) / (sigVarY + 0.25);
  let rank1Gate = select(
    clamp((1.10 - chromaRatio) / 0.45, 0.0, 1.0),
    0.0,
    (oppChromaVar > sigVarY * 1.2) || (sigVarY < 0.28)
  );
  let aCb = clamp((covYCb / (sigVarY + 0.50)) * rank1Gate, -0.65, 0.65);
  let aCr = clamp((covYCr / (sigVarY + 0.50)) * rank1Gate, -0.65, 0.65);

  var keptDCb = aCb * keptDY;
  var keptDCr = aCr * keptDY;

  if (params.isoDabKeep > 0.01) {
    let dcH_Cb = wRight.y - wLeft.y;
    let dcH_Cr = wRight.z - wLeft.z;
    let hChromaVar = dcH_Cb * dcH_Cb + dcH_Cr * dcH_Cr;
    let yUp = u32(max(0, y - params.step * 2)) * params.width + ux;
    let yDn = u32(min(h - 1, y + params.step * 2)) * params.width + ux;
    let wUp = waveIn[yUp];
    let wDn = waveIn[yDn];
    let dcV_Cb = wDn.y - wUp.y;
    let dcV_Cr = wDn.z - wUp.z;
    let vChromaVar = dcV_Cb * dcV_Cb + dcV_Cr * dcV_Cr;
    let iso2D = hChromaVar / (hChromaVar + vChromaVar + 0.25);
    let dabW = params.isoDabKeep * min(1.0, iso2D * 1.8);
    keptDCb = keptDCb * (1.0 - dabW) + cVcb0 * dabW;
    keptDCr = keptDCr * (1.0 - dabW) + cVcr0 * dabW;
  }

  accDetailIo[idx] = accDetailIo[idx] + vec4f(keptDY, keptDCb, keptDCr, abs(keptDY));
}
`;

// Stage 3: Reconstruct Wavelet Base + Preserved Bayesian Detail Subbands
const COMPOSE_BASE_SHADER_CODE = /* wgsl */ `
struct GlobalParams {
  width: u32,
  height: u32,
  count: u32,
  dither: u32,
  buildMaps: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
  edgeSnap: f32,
  lumaBoost: f32,
  chromaBoost: f32,
  preLim: f32,
};

@group(0) @binding(0) var<uniform> params: GlobalParams;
@group(0) @binding(1) var<storage, read> coarseIn: array<vec4f>;
@group(0) @binding(2) var<storage, read> accDetailIn: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> reconOut: array<vec4f>;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn composeBaseMain(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let idx = id.x + id.y * groups.x * ${WORKGROUP_SIZE}u;
  if (idx >= params.count) { return; }

  let c = coarseIn[idx].xyz;
  let d = accDetailIn[idx];
  reconOut[idx] = vec4f(c + d.xyz, d.w);
}
`;

// Stage 4: Otsu Bimodal 2-Tone Step Color-Line Projection, Residual Amplification & 3-Class Regime Map
const FINAL_BIMODAL_SHADER_CODE = /* wgsl */ `
struct GlobalParams {
  width: u32,
  height: u32,
  count: u32,
  dither: u32,
  buildMaps: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
  edgeSnap: f32,
  lumaBoost: f32,
  chromaBoost: f32,
  preLim: f32,
};

@group(0) @binding(0) var<uniform> params: GlobalParams;
@group(0) @binding(1) var<storage, read> srcPacked: array<u32>;
@group(0) @binding(2) var<storage, read> reconIn: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> cleanPacked: array<u32>;
@group(0) @binding(4) var<storage, read_write> boostPacked: array<u32>;
@group(0) @binding(5) var<storage, read_write> mapPacked: array<u32>;
@group(0) @binding(6) var<storage, read_write> regimePacked: array<u32>;
@group(0) @binding(7) var<storage, read_write> statsOut: array<atomic<u32>>;

fn unpackRgb(p: u32) -> vec3f {
  return vec3f(
    f32(p & 0xffu),
    f32((p >> 8u) & 0xffu),
    f32((p >> 16u) & 0xffu)
  );
}

fn packRgba(rgb: vec3f, a: u32) -> u32 {
  let c = vec3u(clamp(round(rgb), vec3f(0.0), vec3f(255.0)));
  return c.x | (c.y << 8u) | (c.z << 16u) | (a << 24u);
}

fn rgbToYCbCr(rgb: vec3f) -> vec3f {
  let y  =  0.299 * rgb.x + 0.587 * rgb.y + 0.114 * rgb.z;
  let cb = -0.168736 * rgb.x - 0.331264 * rgb.y + 0.5 * rgb.z + 128.0;
  let cr =  0.5 * rgb.x - 0.418688 * rgb.y - 0.081312 * rgb.z + 128.0;
  return vec3f(y, cb, cr);
}

fn yCbCrToRgb(ycc: vec3f) -> vec3f {
  let cb = ycc.y - 128.0;
  let cr = ycc.z - 128.0;
  return vec3f(
    ycc.x + 1.402 * cr,
    ycc.x - 0.344136 * cb - 0.714136 * cr,
    ycc.x + 1.772 * cb
  );
}

fn lumaFromPacked(p: u32) -> f32 {
  let r = f32(p & 0xffu);
  let g = f32((p >> 8u) & 0xffu);
  let b = f32((p >> 16u) & 0xffu);
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

fn hash01(x: u32, y: u32, ch: u32) -> f32 {
  var h = x * 374761393u + y * 668265263u + ch * 1442695041u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  h = h ^ (h >> 16u);
  return f32(h) / 4294967296.0;
}

fn sampleSmooth3x3(cx: i32, cy: i32, w: i32, h: i32) -> vec3f {
  var sum = vec3f(0.0);
  for (var dy = -1; dy <= 1; dy++) {
    let yy = u32(clamp(cy + dy, 0, h - 1));
    let wy = select(1.0, 2.0, dy == 0);
    for (var dx = -1; dx <= 1; dx++) {
      let xx = u32(clamp(cx + dx, 0, w - 1));
      let wx = select(1.0, 2.0, dx == 0);
      sum += rgbToYCbCr(unpackRgb(srcPacked[yy * u32(w) + xx])) * (wx * wy);
    }
  }
  return sum * 0.0625;
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn finalBimodalMain(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let idx = id.x + id.y * groups.x * ${WORKGROUP_SIZE}u;
  if (idx >= params.count) { return; }

  let w = i32(params.width);
  let h = i32(params.height);
  let x = i32(idx % params.width);
  let y = i32(idx / params.width);

  let rawPacked = srcPacked[idx];
  let alpha = (rawPacked >> 24u) & 0xffu;
  let origRgb = unpackRgb(rawPacked);
  let origYcc = rgbToYCbCr(origRgb);

  let rec = reconIn[idx];
  var fY = rec.x;
  var fCb = rec.y;
  var fCr = rec.z;
  let detailMag = rec.w;

  let ym1 = max(0, y - 1);
  let yp1 = min(h - 1, y + 1);
  let xm1 = max(0, x - 1);
  let xp1 = min(w - 1, x + 1);

  var min3 = 255.0;
  var max3 = 0.0;
  for (var yy = ym1; yy <= yp1; yy++) {
    let rO = u32(yy) * params.width;
    for (var xx = xm1; xx <= xp1; xx++) {
      let v = lumaFromPacked(srcPacked[rO + u32(xx)]);
      min3 = min(min3, v);
      max3 = max(max3, v);
    }
  }
  let localRange = max3 - min3;
  let rangeGate = clamp((localRange - 10.0) / 8.0, 0.0, 1.0);
  let chromaProjStrength = clamp(params.edgeSnap * 1.85, 0.0, 0.92);
  var bimodalWeight = 0.0;
  var mLo = vec3f(0.0, 128.0, 128.0);
  var mHi = vec3f(255.0, 128.0, 128.0);
  var diffHiLo = 0.0;

  if (rangeGate > 0.001 && chromaProjStrength > 0.01) {
    let ym2 = max(0, y - 2);
    let yp2 = min(h - 1, y + 2);
    let xm2 = max(0, x - 2);
    let xp2 = min(w - 1, x + 2);
    let midThr = 0.5 * (min3 + max3);
    let invSpan = 1.0 / max(4.0, 0.36 * localRange);

    var nLo = 0.0;
    var nHi = 0.0;
    var loAcc = vec3f(0.0);
    var hiAcc = vec3f(0.0);
    var ySum = 0.0;
    var ySum2 = 0.0;
    var cnt = 0.0;

    for (var yy = ym2; yy <= yp2; yy++) {
      let rO = u32(yy) * params.width;
      for (var xx = xm2; xx <= xp2; xx++) {
        let pVal = reconIn[rO + u32(xx)].xyz;
        let py = pVal.x;
        ySum += py;
        ySum2 += py * py;
        cnt += 1.0;

        let wHi = clamp(0.5 + (py - midThr) * invSpan, 0.0, 1.0);
        let wLo = 1.0 - wHi;
        nLo += wLo;
        loAcc += pVal * wLo;
        nHi += wHi;
        hiAcc += pVal * wHi;
      }
    }

    let countGate = clamp((min(nLo, nHi) - 1.5) / 2.5, 0.0, 1.0);
    if (countGate > 0.001) {
      mLo = loAcc / max(1e-4, nLo);
      mHi = hiAcc / max(1e-4, nHi);
      diffHiLo = mHi.x - mLo.x;

      let meanY = ySum / cnt;
      let totVar = max(1e-4, ySum2 / cnt - meanY * meanY);
      let betweenVar = (nLo / cnt) * (nHi / cnt) * diffHiLo * diffHiLo;
      let otsuEta = betweenVar / totVar;

      let otsuGate = clamp((otsuEta - 0.55) / 0.22, 0.0, 1.0);
      let sepGate = clamp((diffHiLo - 10.0) / 6.0, 0.0, 1.0);
      bimodalWeight = rangeGate * countGate * otsuGate * sepGate;
    }
  }

  let edgeFlag = max(bimodalWeight, clamp((localRange - 14.0) / 12.0, 0.0, 1.0));
  let edgeLumaLock = max(bimodalWeight, clamp((localRange - 9.0) / 11.0, 0.0, 1.0));
  fY = fY + (origYcc.x - fY) * edgeLumaLock;

  if (bimodalWeight > 0.001 && diffHiLo > 1e-3) {
    let t = clamp((fY - mLo.x) / diffHiLo, 0.0, 1.0);
    let cleanLineCb = mLo.y + t * (mHi.y - mLo.y);
    let cleanLineCr = mLo.z + t * (mHi.z - mLo.z);
    let projW = bimodalWeight * chromaProjStrength;
    fCb = fCb + (cleanLineCb - fCb) * projW;
    fCr = fCr + (cleanLineCr - fCr) * projW;
  }

  var cleanRgb = yCbCrToRgb(vec3f(fY, fCb, fCr));

  let ditherScale = 1.0 - edgeLumaLock;
  if (params.dither == 1u && ditherScale > 0.01) {
    let ux = u32(x);
    let uy = u32(y);
    let d = (hash01(ux, uy, 0u) - hash01(ux, uy, 1u)) * 0.45 * ditherScale;
    cleanRgb += vec3f(d);
  }
  cleanPacked[idx] = packRgba(cleanRgb, alpha);

  if (params.buildMaps == 1u) {
    let sYcc = sampleSmooth3x3(x, y, w, h);
    let res = sYcc - vec3f(fY, fCb, fCr);

    let bstYcc = vec3f(
      fY + res.x * params.lumaBoost,
      fCb + res.y * params.chromaBoost,
      fCr + res.z * params.chromaBoost
    );
    boostPacked[idx] = packRgba(yCbCrToRgb(bstYcc), alpha);

    let isoYcc = vec3f(
      128.0 + (origYcc.x - 128.0) * 0.18 + res.x * (params.lumaBoost * 1.15),
      128.0 + res.y * (params.chromaBoost * 1.15),
      128.0 + res.z * (params.chromaBoost * 1.15)
    );
    mapPacked[idx] = packRgba(yCbCrToRgb(isoYcc), alpha);

    let erasedMag = length(vec2f(res.y, res.z)) * 1.35 + abs(res.x) * 0.9;
    let wStep = edgeFlag;
    let wDetail = (1.0 - wStep) * clamp((detailMag - 0.45) / 2.2, 0.0, 1.0);
    let wBleed = (1.0 - wStep) * clamp(erasedMag / 2.2, 0.0, 1.0);
    let wFlat = max(0.0, 1.0 - wStep - max(wDetail, wBleed * 0.65));

    if (wStep >= 0.45) {
      atomicAdd(&statsOut[0], 1u);
    } else if (wDetail >= 0.35) {
      atomicAdd(&statsOut[2], 1u);
    } else {
      atomicAdd(&statsOut[1], 1u);
    }

    let dimRgb = origRgb * 0.30;
    let regRgb = vec3f(
      dimRgb.x + 245.0 * wStep * 0.78 + 255.0 * wBleed * 0.68 + 18.0 * wDetail * 0.55 + 25.0 * wFlat * 0.35,
      dimRgb.y + 205.0 * wStep * 0.72 + 58.0 * wBleed * 0.30 + 225.0 * wDetail * 0.72 + 165.0 * wFlat * 0.55,
      dimRgb.z + 255.0 * wStep * 0.82 + 95.0 * wBleed * 0.35 + 135.0 * wDetail * 0.55 + 225.0 * wFlat * 0.68
    );
    regimePacked[idx] = packRgba(regRgb, alpha);
  }
}
`;

function fillGlobalParamsBuffer(
  buf,
  { width, height, count, dither, buildMaps, edgeSnap, lumaBoost, chromaBoost, preLim }
) {
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  u32[0] = width;
  u32[1] = height;
  u32[2] = count;
  u32[3] = dither ? 1 : 0;
  u32[4] = buildMaps ? 1 : 0;
  u32[5] = 0;
  u32[6] = 0;
  u32[7] = 0;
  f32[8] = edgeSnap;
  f32[9] = lumaBoost;
  f32[10] = chromaBoost;
  f32[11] = preLim;
}

function fillLevelParamsBuffer(
  buf,
  { width, height, count, levelIdx, lumaSigma, chromaSigma, sigmaN, prior }
) {
  const step = 1 << levelIdx;
  const s1A = Math.max(2, step);
  const s1B = Math.max(2, Math.round(step * 1.45));
  const s1C = step * 2;
  const scaleNoiseY = sigmaN / Math.pow(step, prior.noiseDecayExp);
  const noiseVarY = (scaleNoiseY * 1.25) ** 2;
  const effectiveLumaSigma = lumaSigma * (prior.lumaRangeScale || 1.0);

  const u32 = new Uint32Array(buf);
  const i32 = new Int32Array(buf);
  const f32 = new Float32Array(buf);
  u32[0] = width;
  u32[1] = height;
  u32[2] = count;
  u32[3] = levelIdx;
  i32[4] = step;
  i32[5] = s1A;
  i32[6] = s1B;
  i32[7] = s1C;
  f32[8] = lumaSigma;
  f32[9] = 1.0 / (2.0 * effectiveLumaSigma * effectiveLumaSigma);
  f32[10] = 1.0 / (2.0 * chromaSigma * chromaSigma);
  f32[11] = scaleNoiseY;
  f32[12] = noiseVarY;
  f32[13] = prior.isoDabKeep;
  f32[14] = prior.minBayesKeep;
  f32[15] = 0.0;
}

async function setUpGpu(pixelCount) {
  const vecBytes = pixelCount * 16;
  const device = await createGpuDevice({
    largeBuffers: vecBytes > DEFAULT_MAX_BINDING_BYTES,
    neededBytes: vecBytes,
  });
  if (!device) return null;

  let fallbackActive = false;
  const useFallback = () => {
    if (fallbackActive) return null;
    fallbackActive = true;
    try {
      device.destroy();
    } catch {
      // Ignore destroy errors
    }
    if (gpu?.device === device) gpu = null;
    return null;
  };

  device.addEventListener('uncapturederror', () => {
    if (gpu?.device === device) useFallback();
  });
  device.lost.then((info) => {
    if (info.reason !== 'destroyed' && gpu?.device === device) useFallback();
  });

  let prepPipeline;
  let atrousPipeline;
  let notchPipeline;
  let shrinkPipeline;
  let composePipeline;
  let finalPipeline;

  try {
    const prepMod = device.createShaderModule({ code: PREP_GUIDE_SHADER_CODE });
    const atrousMod = device.createShaderModule({ code: ATROUS_STEP_SHADER_CODE });
    const notchMod = device.createShaderModule({ code: NOTCH_PERIODIC_SHADER_CODE });
    const shrinkMod = device.createShaderModule({ code: SHRINK_STEP_SHADER_CODE });
    const composeMod = device.createShaderModule({ code: COMPOSE_BASE_SHADER_CODE });
    const finalMod = device.createShaderModule({ code: FINAL_BIMODAL_SHADER_CODE });

    [prepPipeline, atrousPipeline, notchPipeline, shrinkPipeline, composePipeline, finalPipeline] =
      await Promise.all([
        device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: prepMod, entryPoint: 'prepGuideMain' },
        }),
        device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: atrousMod, entryPoint: 'atrousStepMain' },
        }),
        device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: notchMod, entryPoint: 'notchPeriodicMain' },
        }),
        device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: shrinkMod, entryPoint: 'shrinkStepMain' },
        }),
        device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: composeMod, entryPoint: 'composeBaseMain' },
        }),
        device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: finalMod, entryPoint: 'finalBimodalMain' },
        }),
      ]);
  } catch {
    return useFallback();
  }

  const state = {
    device,
    count: 0,
    buffers: null,
    ownedBuffers: null,
    bindGroups: null,
    useFallback,
    async allocate(newCount) {
      const bSize = newCount * 4;
      const vSize = newCount * 16;
      const maxBytes = Math.min(
        device.limits.maxBufferSize,
        device.limits.maxStorageBufferBindingSize
      );
      if (vSize > maxBytes) return false;

      if (state.ownedBuffers) {
        state.ownedBuffers.forEach((b) => b.destroy());
        state.ownedBuffers = null;
        state.buffers = null;
        state.bindGroups = null;
      }

      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('validation');

      const paramsPass1Buf = device.createBuffer({
        size: GLOBAL_PARAMS_BYTE_SIZE,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      const paramsMidBuf = device.createBuffer({
        size: GLOBAL_PARAMS_BYTE_SIZE,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      const paramsFinalBuf = device.createBuffer({
        size: GLOBAL_PARAMS_BYTE_SIZE,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

      const levelParamsBufs = [];
      for (let j = 0; j < MAX_WAVELET_LEVELS; j++) {
        levelParamsBufs.push(
          device.createBuffer({
            size: LEVEL_PARAMS_BYTE_SIZE,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
          })
        );
      }

      const srcBuf = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const guideBuf = device.createBuffer({
        size: vSize,
        usage: GPUBufferUsage.STORAGE,
      });
      const bufA = device.createBuffer({
        size: vSize,
        usage: GPUBufferUsage.STORAGE,
      });
      const bufB = device.createBuffer({
        size: vSize,
        usage: GPUBufferUsage.STORAGE,
      });
      const waveBuf = device.createBuffer({
        size: vSize,
        usage: GPUBufferUsage.STORAGE,
      });
      const accDetailBuf = device.createBuffer({
        size: vSize,
        usage: GPUBufferUsage.STORAGE,
      });

      const statsBuf = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      const cleanBuf = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const boostBuf = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const mapBuf = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const regimeBuf = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });

      const stageClean = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      const stageBoost = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      const stageMap = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      const stageRegime = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      const stageStats = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });

      const prepBg = device.createBindGroup({
        layout: prepPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramsPass1Buf } },
          { binding: 1, resource: { buffer: srcBuf } },
          { binding: 2, resource: { buffer: guideBuf } },
          { binding: 3, resource: { buffer: bufA } },
          { binding: 4, resource: { buffer: accDetailBuf } },
        ],
      });

      const atrousBgs = [];
      const notchBgs = [];
      const shrinkBgs = [];
      for (let j = 0; j < MAX_WAVELET_LEVELS; j++) {
        const curBuffer = j % 2 === 0 ? bufA : bufB;
        const nextBuffer = j % 2 === 0 ? bufB : bufA;
        atrousBgs.push(
          device.createBindGroup({
            layout: atrousPipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: levelParamsBufs[j] } },
              { binding: 1, resource: { buffer: guideBuf } },
              { binding: 2, resource: { buffer: curBuffer } },
              { binding: 3, resource: { buffer: nextBuffer } },
              { binding: 4, resource: { buffer: waveBuf } },
            ],
          })
        );
        notchBgs.push(
          device.createBindGroup({
            layout: notchPipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: levelParamsBufs[j] } },
              { binding: 1, resource: { buffer: guideBuf } },
              { binding: 2, resource: { buffer: waveBuf } },
            ],
          })
        );
        shrinkBgs.push(
          device.createBindGroup({
            layout: shrinkPipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: levelParamsBufs[j] } },
              { binding: 1, resource: { buffer: guideBuf } },
              { binding: 2, resource: { buffer: waveBuf } },
              { binding: 3, resource: { buffer: accDetailBuf } },
            ],
          })
        );
      }

      const composeEvenBg = device.createBindGroup({
        layout: composePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramsPass1Buf } },
          { binding: 1, resource: { buffer: bufA } },
          { binding: 2, resource: { buffer: accDetailBuf } },
          { binding: 3, resource: { buffer: waveBuf } },
        ],
      });
      const composeOddBg = device.createBindGroup({
        layout: composePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramsPass1Buf } },
          { binding: 1, resource: { buffer: bufB } },
          { binding: 2, resource: { buffer: accDetailBuf } },
          { binding: 3, resource: { buffer: waveBuf } },
        ],
      });

      const makeFinalBg = (pBuf) =>
        device.createBindGroup({
          layout: finalPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: pBuf } },
            { binding: 1, resource: { buffer: srcBuf } },
            { binding: 2, resource: { buffer: waveBuf } },
            { binding: 3, resource: { buffer: cleanBuf } },
            { binding: 4, resource: { buffer: boostBuf } },
            { binding: 5, resource: { buffer: mapBuf } },
            { binding: 6, resource: { buffer: regimeBuf } },
            { binding: 7, resource: { buffer: statsBuf } },
          ],
        });

      const finalPass1Bg = makeFinalBg(paramsPass1Buf);
      const finalMidBg = makeFinalBg(paramsMidBuf);
      const finalLastBg = makeFinalBg(paramsFinalBuf);

      const ownedBuffers = [
        paramsPass1Buf,
        paramsMidBuf,
        paramsFinalBuf,
        ...levelParamsBufs,
        srcBuf,
        guideBuf,
        bufA,
        bufB,
        waveBuf,
        accDetailBuf,
        statsBuf,
        cleanBuf,
        boostBuf,
        mapBuf,
        regimeBuf,
        stageClean,
        stageBoost,
        stageMap,
        stageRegime,
        stageStats,
      ];

      const valErr = await device.popErrorScope();
      const oomErr = await device.popErrorScope();
      if (valErr || oomErr) {
        ownedBuffers.forEach((b) => b.destroy());
        return false;
      }

      state.count = newCount;
      state.ownedBuffers = ownedBuffers;
      state.buffers = {
        paramsPass1Buf,
        paramsMidBuf,
        paramsFinalBuf,
        levelParamsBufs,
        srcBuf,
        statsBuf,
        cleanBuf,
        boostBuf,
        mapBuf,
        regimeBuf,
        stageClean,
        stageBoost,
        stageMap,
        stageRegime,
        stageStats,
      };
      state.bindGroups = {
        prepBg,
        atrousBgs,
        notchBgs,
        shrinkBgs,
        composeEvenBg,
        composeOddBg,
        finalPass1Bg,
        finalMidBg,
        finalLastBg,
      };
      return true;
    },
    workgroupCounts(count) {
      const groups = Math.ceil(count / WORKGROUP_SIZE);
      const groupsX = Math.min(groups, device.limits.maxComputeWorkgroupsPerDimension);
      return [groupsX, Math.ceil(groups / groupsX)];
    },
    async run(srcRgba, width, height, options) {
      const {
        radius = 32,
        lumaSigma = 5.5,
        chromaSigma = 5.5,
        cloudSensitivity = 1.0,
        lumaBoost = 14.0,
        chromaBoost = 24.0,
        dither = true,
        passes = 1,
        cleanOnly = false,
        styleMode = STYLE_MODES.HYBRID,
      } = options;

      const totalPasses = Math.max(1, Math.min(3, Math.round(passes)));
      const count = width * height;
      const bSize = count * 4;
      const J = radius <= 16 ? 4 : radius <= 24 ? 5 : 6;

      const prior = resolveBayesianPrior(styleMode, cloudSensitivity);
      const rawSigmaN = estimateDonohoNoiseSigma(srcRgba, width, height);
      const sigmaN = rawSigmaN * prior.noiseScale;

      const {
        paramsPass1Buf,
        paramsMidBuf,
        paramsFinalBuf,
        levelParamsBufs,
        srcBuf,
        statsBuf,
        cleanBuf,
        boostBuf,
        mapBuf,
        regimeBuf,
        stageClean,
        stageBoost,
        stageMap,
        stageRegime,
        stageStats,
      } = state.buffers;

      const {
        prepBg,
        atrousBgs,
        notchBgs,
        shrinkBgs,
        composeEvenBg,
        composeOddBg,
        finalPass1Bg,
        finalMidBg,
        finalLastBg,
      } = state.bindGroups;

      const baseGlobalArgs = {
        width,
        height,
        count,
        edgeSnap: prior.edgeSnap,
        lumaBoost,
        chromaBoost,
        preLim: lumaSigma * 2.2,
      };

      const gBuf = new ArrayBuffer(GLOBAL_PARAMS_BYTE_SIZE);
      fillGlobalParamsBuffer(gBuf, {
        ...baseGlobalArgs,
        dither: dither && totalPasses === 1,
        buildMaps: !cleanOnly,
      });
      device.queue.writeBuffer(paramsPass1Buf, 0, gBuf);

      if (totalPasses >= 3) {
        fillGlobalParamsBuffer(gBuf, {
          ...baseGlobalArgs,
          dither: false,
          buildMaps: false,
        });
        device.queue.writeBuffer(paramsMidBuf, 0, gBuf);
      }
      if (totalPasses >= 2) {
        fillGlobalParamsBuffer(gBuf, {
          ...baseGlobalArgs,
          dither,
          buildMaps: false,
        });
        device.queue.writeBuffer(paramsFinalBuf, 0, gBuf);
      }

      const lBuf = new ArrayBuffer(LEVEL_PARAMS_BYTE_SIZE);
      for (let j = 0; j < J; j++) {
        fillLevelParamsBuffer(lBuf, {
          width,
          height,
          count,
          levelIdx: j,
          lumaSigma,
          chromaSigma,
          sigmaN,
          prior,
        });
        device.queue.writeBuffer(levelParamsBufs[j], 0, lBuf);
      }

      device.queue.writeBuffer(statsBuf, 0, new Uint32Array([0, 0, 0, 0]));
      device.queue.writeBuffer(
        srcBuf,
        0,
        new Uint32Array(srcRgba.buffer, srcRgba.byteOffset, count)
      );

      const wgCounts = state.workgroupCounts(count);
      const composeBg = J % 2 === 0 ? composeEvenBg : composeOddBg;

      const encodeSingleDecompositionPass = (enc, finalBg) => {
        const pass = enc.beginComputePass();
        pass.setPipeline(prepPipeline);
        pass.setBindGroup(0, prepBg);
        pass.dispatchWorkgroups(...wgCounts);

        for (let j = 0; j < J; j++) {
          pass.setPipeline(atrousPipeline);
          pass.setBindGroup(0, atrousBgs[j]);
          pass.dispatchWorkgroups(...wgCounts);

          if (j >= 1 && j <= 3) {
            pass.setPipeline(notchPipeline);
            pass.setBindGroup(0, notchBgs[j]);
            pass.dispatchWorkgroups(...wgCounts);
          }

          pass.setPipeline(shrinkPipeline);
          pass.setBindGroup(0, shrinkBgs[j]);
          pass.dispatchWorkgroups(...wgCounts);
        }

        pass.setPipeline(composePipeline);
        pass.setBindGroup(0, composeBg);
        pass.dispatchWorkgroups(...wgCounts);

        pass.setPipeline(finalPipeline);
        pass.setBindGroup(0, finalBg);
        pass.dispatchWorkgroups(...wgCounts);
        pass.end();
      };

      device.pushErrorScope('validation');
      const encoder = device.createCommandEncoder();

      encodeSingleDecompositionPass(encoder, finalPass1Bg);

      if (!cleanOnly) {
        encoder.copyBufferToBuffer(boostBuf, 0, stageBoost, 0, bSize);
        encoder.copyBufferToBuffer(mapBuf, 0, stageMap, 0, bSize);
        encoder.copyBufferToBuffer(regimeBuf, 0, stageRegime, 0, bSize);
        encoder.copyBufferToBuffer(statsBuf, 0, stageStats, 0, 16);
      }

      for (let p = 2; p <= totalPasses; p++) {
        encoder.copyBufferToBuffer(cleanBuf, 0, srcBuf, 0, bSize);
        encodeSingleDecompositionPass(encoder, p === totalPasses ? finalLastBg : finalMidBg);
      }

      encoder.copyBufferToBuffer(cleanBuf, 0, stageClean, 0, bSize);
      device.queue.submit([encoder.finish()]);

      const submitErr = await device.popErrorScope();
      if (submitErr) throw new Error('WebGPU validation failed');

      if (cleanOnly) {
        await stageClean.mapAsync(GPUMapMode.READ);
        const cleanedRgba = new Uint8ClampedArray(stageClean.getMappedRange().slice(0));
        stageClean.unmap();
        return { cleanedRgba };
      }

      await Promise.all([
        stageClean.mapAsync(GPUMapMode.READ),
        stageBoost.mapAsync(GPUMapMode.READ),
        stageMap.mapAsync(GPUMapMode.READ),
        stageRegime.mapAsync(GPUMapMode.READ),
        stageStats.mapAsync(GPUMapMode.READ),
      ]);

      const cleanedRgba = new Uint8ClampedArray(stageClean.getMappedRange().slice(0));
      const naturalBoostRgba = new Uint8ClampedArray(stageBoost.getMappedRange().slice(0));
      const isolatedMapRgba = new Uint8ClampedArray(stageMap.getMappedRange().slice(0));
      const regimeMapRgba = new Uint8ClampedArray(stageRegime.getMappedRange().slice(0));
      const statsArr = new Uint32Array(stageStats.getMappedRange().slice(0));

      stageClean.unmap();
      stageBoost.unmap();
      stageMap.unmap();
      stageRegime.unmap();
      stageStats.unmap();

      const tot = Math.max(1, count);
      const stepPct = Number(((statsArr[0] / tot) * 100).toFixed(1));
      const cleanPct = Number(((statsArr[1] / tot) * 100).toFixed(1));
      const detailPct = Number(Math.max(0, 100 - stepPct - cleanPct).toFixed(1));
      const regimeStats = {
        stepPct,
        cleanPct,
        detailPct,
        sigmaN: Number(rawSigmaN.toFixed(2)),
      };

      return {
        cleanedRgba,
        naturalBoostRgba,
        isolatedMapRgba,
        regimeMapRgba,
        celAreaPct: cleanPct,
        regimeStats,
      };
    },
  };

  if (!(await state.allocate(pixelCount))) {
    return useFallback();
  }
  return state;
}

async function processJob(jobId, srcRgba, width, height, options = {}) {
  const t0 = performance.now();
  const pixelCount = width * height;
  const cleanOnly = Boolean(options.cleanOnly);

  if (gpu === undefined) {
    gpu = await setUpGpu(pixelCount);
  } else if (gpu && gpu.count !== pixelCount) {
    const ok = await gpu.allocate(pixelCount);
    if (!ok) {
      gpu.useFallback();
      gpu = null;
    }
  }

  let out = null;
  let backend = 'CPU Worker';

  if (gpu) {
    try {
      const gpuRes = await gpu.run(srcRgba, width, height, options);
      let cleanedRgba = gpuRes.cleanedRgba;
      if (options.flattenBg) {
        cleanedRgba = flattenConnectedBackground(
          cleanedRgba,
          width,
          height,
          options.bgTolerance ?? 16
        );
      }
      if (cleanOnly) {
        out = { cleanedRgba };
      } else {
        out = {
          cleanedRgba,
          naturalBoostRgba: gpuRes.naturalBoostRgba,
          isolatedMapRgba: gpuRes.isolatedMapRgba,
          regimeMapRgba: gpuRes.regimeMapRgba,
          celAreaPct: gpuRes.celAreaPct,
          regimeStats: gpuRes.regimeStats,
          detailRetentionPct: computeDetailRetention(srcRgba, cleanedRgba, width, height),
          beforeMetrics: computeBurnMetrics(srcRgba, width, height),
          afterMetrics: computeBurnMetrics(cleanedRgba, width, height),
        };
      }
      backend = 'WebGPU Compute';
    } catch {
      gpu?.useFallback();
      gpu = null;
    }
  }

  if (!out) {
    out = runBilateralCpu(srcRgba, width, height, options);
    backend = 'CPU Worker';
  }

  const elapsedMs = Math.round(performance.now() - t0);
  if (cleanOnly) {
    self.postMessage(
      {
        jobId,
        backend,
        elapsedMs,
        cleanedBuffer: out.cleanedRgba.buffer,
      },
      [out.cleanedRgba.buffer]
    );
    return;
  }

  self.postMessage(
    {
      jobId,
      backend,
      elapsedMs,
      cleanedBuffer: out.cleanedRgba.buffer,
      naturalBoostBuffer: out.naturalBoostRgba.buffer,
      isolatedMapBuffer: out.isolatedMapRgba.buffer,
      regimeMapBuffer: out.regimeMapRgba.buffer,
      celAreaPct: out.celAreaPct,
      regimeStats: out.regimeStats,
      detailRetentionPct: out.detailRetentionPct,
      beforeMetrics: out.beforeMetrics,
      afterMetrics: out.afterMetrics,
    },
    [
      out.cleanedRgba.buffer,
      out.naturalBoostRgba.buffer,
      out.isolatedMapRgba.buffer,
      out.regimeMapRgba.buffer,
    ]
  );
}
