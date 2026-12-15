import {
  runBilateralCpu,
  flattenConnectedBackground,
  computeBurnMetrics,
  computeDetailRetention,
  resolveStyleProfile,
  STYLE_MODES,
} from './compute-core.mjs';

const WORKGROUP_SIZE = 64;
const DEFAULT_MAX_BINDING_BYTES = 128 * 1024 * 1024;
const PARAMS_BYTE_SIZE = 80; // 20 * 4 bytes (16-byte aligned)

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

const PRE_SMOOTH_SHADER_CODE = /* wgsl */ `
struct Params {
  width: u32,
  height: u32,
  count: u32,
  radius: i32,
  stride: i32,
  dither: u32,
  buildMaps: u32,
  lumaSigma: f32,
  inv2YL2: f32,
  inv2C2: f32,
  inv2S2: f32,
  lumaBoost: f32,
  chromaBoost: f32,
  mesoFloor: f32,
  mesoCeil: f32,
  microFloor: f32,
  microCeil: f32,
  epsGuide: f32,
  dabSelectivity: f32,
  minDetailKeep: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> srcPacked: array<u32>;
@group(0) @binding(2) var<storage, read_write> hSmoothYOut: array<f32>;

fn lumaFromPacked(p: u32) -> f32 {
  let r = f32(p & 0xffu);
  let g = f32((p >> 8u) & 0xffu);
  let b = f32((p >> 16u) & 0xffu);
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn hSmoothMain(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let idx = id.x + id.y * groups.x * ${WORKGROUP_SIZE}u;
  if (idx >= params.count) { return; }

  let w = i32(params.width);
  let x = i32(idx % params.width);
  let y = idx / params.width;
  let rowBase = y * params.width;

  let c0 = lumaFromPacked(srcPacked[idx]);
  let edgeLimit = params.lumaSigma * 1.4;
  var s = c0 * 2.0;
  var wAcc = 2.0;

  for (var dx = -2; dx <= 2; dx++) {
    if (dx != 0) {
      let nx = u32(clamp(x + dx, 0, w - 1));
      let nyVal = lumaFromPacked(srcPacked[rowBase + nx]);
      if (abs(nyVal - c0) < edgeLimit) {
        let kw = select(1.0, 1.5, abs(dx) == 1);
        s += nyVal * kw;
        wAcc += kw;
      }
    }
  }
  hSmoothYOut[idx] = s / wAcc;
}
`;

const MAIN_SHADER_CODE = /* wgsl */ `
struct Params {
  width: u32,
  height: u32,
  count: u32,
  radius: i32,
  stride: i32,
  dither: u32,
  buildMaps: u32,
  lumaSigma: f32,
  inv2YL2: f32,
  inv2C2: f32,
  inv2S2: f32,
  lumaBoost: f32,
  chromaBoost: f32,
  mesoFloor: f32,
  mesoCeil: f32,
  microFloor: f32,
  microCeil: f32,
  epsGuide: f32,
  dabSelectivity: f32,
  minDetailKeep: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> srcPacked: array<u32>;
@group(0) @binding(2) var<storage, read> hSmoothYBuf: array<f32>;
@group(0) @binding(3) var<storage, read_write> cleanPacked: array<u32>;
@group(0) @binding(4) var<storage, read_write> boostPacked: array<u32>;
@group(0) @binding(5) var<storage, read_write> mapPacked: array<u32>;
@group(0) @binding(6) var<storage, read_write> regimePacked: array<u32>;
@group(0) @binding(7) var<storage, read_write> flatCounter: array<atomic<u32>>;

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

fn reflectCoord(c: i32, limit: i32) -> u32 {
  var v = c;
  if (v < 0) { v = -v; }
  else if (v >= limit) { v = 2 * limit - 2 - v; }
  return u32(clamp(v, 0, limit - 1));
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
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let idx = id.x + id.y * groups.x * ${WORKGROUP_SIZE}u;
  if (idx >= params.count) { return; }

  let w = i32(params.width);
  let h = i32(params.height);
  let x = i32(idx % params.width);
  let y = i32(idx / params.width);
  let rowOff = u32(y) * params.width;

  let rawPacked = srcPacked[idx];
  let alpha = (rawPacked >> 24u) & 0xffu;
  let origRgb = unpackRgb(rawPacked);
  let cYcc = rgbToYCbCr(origRgb);
  let cY = cYcc.x;
  let cCb = cYcc.y;
  let cCr = cYcc.z;
  let cHsY = hSmoothYBuf[idx];

  // 1. Sharp Edge / Line-art protection (3x3 local dynamic range)
  var yMin = 255.0;
  var yMax = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    let yy = u32(clamp(y + dy, 0, h - 1));
    for (var dx = -1; dx <= 1; dx++) {
      let xx = u32(clamp(x + dx, 0, w - 1));
      let lum = rgbToYCbCr(unpackRgb(srcPacked[yy * params.width + xx])).x;
      yMin = min(yMin, lum);
      yMax = max(yMax, lum);
    }
  }
  let localRange = yMax - yMin;
  let edgeProtect = clamp((localRange - 8.0) / 10.0, 0.0, 1.0);

  // 2. Multi-scale Horizontal 2D Structure Detection (coprime probes along row y)
  let mesoProbes = array<i32, 8>(-17, -11, -7, -4, 4, 7, 11, 17);
  let inv2MesoAff = 1.0 / (2.0 * (params.lumaSigma * 0.85) * (params.lumaSigma * 0.85));
  var mesoSum = 0.0;
  var mesoW = 0.0;
  for (var k = 0; k < 8; k++) {
    let nx = u32(clamp(x + mesoProbes[k], 0, w - 1));
    let d = abs(hSmoothYBuf[rowOff + nx] - cHsY);
    let wAff = exp(-(d * d) * inv2MesoAff);
    mesoSum += d * wAff;
    mesoW += wAff;
  }
  let mesoMad = select(0.0, mesoSum / max(mesoW, 1e-5), mesoW > 0.25);
  let mesoKeep = clamp((mesoMad - params.mesoFloor) / max(0.1, params.mesoCeil - params.mesoFloor), 0.0, 1.0);

  let microCenters = array<i32, 5>(-5, -2, 0, 2, 5);
  let inv2MicroAff = 1.0 / (2.0 * (params.lumaSigma * 0.85) * (params.lumaSigma * 0.85));
  var microSum = 0.0;
  var microW = 0.0;
  for (var k = 0; k < 5; k++) {
    let cOff = x + microCenters[k];
    let nxL = u32(clamp(cOff - 1, 0, w - 1));
    let nxR = u32(clamp(cOff + 1, 0, w - 1));
    let yL = rgbToYCbCr(unpackRgb(srcPacked[rowOff + nxL])).x;
    let yR = rgbToYCbCr(unpackRgb(srcPacked[rowOff + nxR])).x;
    let rawDiff = max(abs(yL - cY), abs(yR - cY));
    let wAff = exp(-(rawDiff * rawDiff) * inv2MicroAff);
    microSum += abs(yR - yL) * 0.75 * wAff;
    microW += wAff;
  }
  let microMad = select(0.0, microSum / max(microW, 1e-5), microW > 0.25);
  let microKeep = clamp((microMad - params.microFloor) / max(0.1, params.microCeil - params.microFloor), 0.0, 1.0);

  let keepY = max(params.minDetailKeep, max(mesoKeep, microKeep));
  if (params.buildMaps == 1u && keepY < 0.5) {
    atomicAdd(&flatCounter[0], 1u);
  }

  let rad = params.radius;
  let st = max(1, params.stride);

  // 3. 1D Horizontal Row Bilateral Estimator rowY (same row y)
  var rowAccDY = 0.0;
  var rowWSum = 0.0;
  for (var dx = -rad; dx <= rad; dx += st) {
    let nx = reflectCoord(x + dx, w);
    let nYcc = rgbToYCbCr(unpackRgb(srcPacked[rowOff + nx]));
    let dY = nYcc.x - cY;
    let dCb = nYcc.y - cCb;
    let dCr = nYcc.z - cCr;
    let expo = -(dY * dY) * params.inv2YL2 - (dCb * dCb + dCr * dCr) * params.inv2C2;
    if (expo > -14.0) {
      let wy = exp(-f32(dx * dx) * params.inv2S2 + expo);
      rowAccDY += dY * wy;
      rowWSum += wy;
    }
  }
  let rowY = select(cY, cY + rowAccDY / max(rowWSum, 1e-8), rowWSum > 1e-8);

  // 4. Full 2D Bilateral Neighborhood with Centered-Moment (Y, Cb, Cr) Covariance (avoids f32 cancellation!)
  var wSum = 0.0;
  var accDY = 0.0;
  var accDCb = 0.0;
  var accDCr = 0.0;
  var accDYY = 0.0;
  var accDYCb = 0.0;
  var accDYCr = 0.0;

  for (var dy = -rad; dy <= rad; dy += st) {
    let ny = reflectCoord(y + dy, h);
    let rBase = ny * params.width;
    for (var dx = -rad; dx <= rad; dx += st) {
      let nx = reflectCoord(x + dx, w);
      let nYcc = rgbToYCbCr(unpackRgb(srcPacked[rBase + nx]));
      let dY = nYcc.x - cY;
      let dCb = nYcc.y - cCb;
      let dCr = nYcc.z - cCr;
      let expo = -(dY * dY) * params.inv2YL2 - (dCb * dCb + dCr * dCr) * params.inv2C2;
      if (expo > -14.0) {
        let w2d = exp(-f32(dx * dx + dy * dy) * params.inv2S2 + expo);
        wSum += w2d;
        accDY += dY * w2d;
        accDCb += dCb * w2d;
        accDCr += dCr * w2d;
        accDYY += dY * dY * w2d;
        accDYCb += dY * dCb * w2d;
        accDYCr += dY * dCr * w2d;
      }
    }
  }

  let validW = wSum > 1e-8;
  let invW = 1.0 / max(wSum, 1e-8);
  let meanDY = select(0.0, accDY * invW, validW);
  let meanDCb = select(0.0, accDCb * invW, validW);
  let meanDCr = select(0.0, accDCr * invW, validW);
  let muY = cY + meanDY;
  let muCb = cCb + meanDCb;
  let muCr = cCr + meanDCr;

  // Coherence-gated 1D stripe cancellation in Y
  let vDiff = abs(rowY - muY);
  let hDiffPuff = abs(cHsY - rowY);
  let stripeCoherence = vDiff / (vDiff + hDiffPuff * 1.25 + 0.15);
  let stripe1DY = (rowY - muY) * stripeCoherence;

  let destripedY = cY - stripe1DY;
  let clean2DY = muY + (destripedY - muY) * keepY;
  let finY = mix(clean2DY, cY, edgeProtect);

  // Luminance-Guided Local Linear Chroma Regression
  let varY = select(0.0, max(0.0, accDYY * invW - meanDY * meanDY), validW);
  let covYCb = select(0.0, accDYCb * invW - meanDY * meanDCb, validW);
  let covYCr = select(0.0, accDYCr * invW - meanDY * meanDCr, validW);
  let invDenom = keepY / (varY + params.epsGuide);
  let aCb = covYCb * invDenom;
  let aCr = covYCr * invDenom;

  let guidedCb = muCb + aCb * (finY - muY);
  let guidedCr = muCr + aCr * (finY - muY);

  var chromaCleanW = 1.0 - edgeProtect;
  if (params.dabSelectivity > 0.005) {
    var vHoriz = 0.0;
    var wHoriz = 0.0;
    var vVert = 0.0;
    var wVert = 0.0;
    for (var k = -12; k <= 12; k += 4) {
      if (k != 0) {
        let hx = u32(clamp(x + k, 0, w - 1));
        let hYcc = rgbToYCbCr(unpackRgb(srcPacked[rowOff + hx]));
        let hdY = hYcc.x - cY;
        let hw = exp(-(hdY * hdY) * 0.008);
        let hdCb = hYcc.y - cCb;
        let hdCr = hYcc.z - cCr;
        vHoriz += (hdCb * hdCb + hdCr * hdCr) * hw;
        wHoriz += hw;

        let vy = u32(clamp(y + k, 0, h - 1));
        let vYcc = rgbToYCbCr(unpackRgb(srcPacked[vy * params.width + u32(x)]));
        let vdY = vYcc.x - cY;
        let vw = exp(-(vdY * vdY) * 0.008);
        let vdCb = vYcc.y - cCb;
        let vdCr = vYcc.z - cCr;
        vVert += (vdCb * vdCb + vdCr * vdCr) * vw;
        wVert += vw;
      }
    }
    let meanH = select(0.0, vHoriz / max(wHoriz, 1e-5), wHoriz > 0.2);
    let meanV = select(0.0, vVert / max(wVert, 1e-5), wVert > 0.2);
    let anisoRatio = (meanV + 0.15) / (meanH * 1.35 + meanV + 0.25);
    let dirWeight = clamp((anisoRatio - 0.32) / 0.33, 0.0, 1.0);
    chromaCleanW *= 1.0 - params.dabSelectivity * (1.0 - dirWeight);
  }

  let finYcc = vec3f(
    finY,
    cCb + (guidedCb - cCb) * chromaCleanW,
    cCr + (guidedCr - cCr) * chromaCleanW
  );
  var cleanRgb = yCbCrToRgb(finYcc);

  if (params.dither == 1u && edgeProtect < 0.5) {
    let ux = u32(x);
    let uy = u32(y);
    cleanRgb.x += (hash01(ux, uy, 0u) - hash01(ux, uy, 3u)) * 0.45;
    cleanRgb.y += (hash01(ux, uy, 1u) - hash01(ux, uy, 4u)) * 0.45;
    cleanRgb.z += (hash01(ux, uy, 2u) - hash01(ux, uy, 5u)) * 0.45;
  }
  cleanPacked[idx] = packRgba(cleanRgb, alpha);

  if (params.buildMaps == 1u) {
    let sYcc = sampleSmooth3x3(x, y, w, h);
    let mapBaseY = muY + (sYcc.x - stripe1DY - muY) * keepY;
    let mapBaseCb = muCb + aCb * (sYcc.x - muY);
    let mapBaseCr = muCr + aCr * (sYcc.x - muY);
    let mapBase = vec3f(mapBaseY, mapBaseCb, mapBaseCr);
    let res = sYcc - mapBase;

    let bstYcc = vec3f(
      mapBase.x + res.x * params.lumaBoost,
      mapBase.y + res.y * params.chromaBoost,
      mapBase.z + res.z * params.chromaBoost
    );
    boostPacked[idx] = packRgba(yCbCrToRgb(bstYcc), alpha);

    let isoYcc = vec3f(
      128.0 + (cY - 128.0) * 0.18 + res.x * (params.lumaBoost * 1.15),
      128.0 + res.y * (params.chromaBoost * 1.15),
      128.0 + res.z * (params.chromaBoost * 1.15)
    );
    mapPacked[idx] = packRgba(yCbCrToRgb(isoYcc), alpha);

    let dimRgb = origRgb * 0.38;
    let structW = keepY * (1.0 - edgeProtect);
    let flatW = (1.0 - keepY) * (1.0 - edgeProtect);
    let regRgb = vec3f(
      dimRgb.x + 245.0 * structW * 0.55 + 240.0 * edgeProtect * 0.75,
      dimRgb.y + 195.0 * flatW * 0.70 + 165.0 * structW * 0.50 + 240.0 * edgeProtect * 0.75,
      dimRgb.z + 255.0 * flatW * 0.80 + 35.0 * structW * 0.30 + 250.0 * edgeProtect * 0.75
    );
    regimePacked[idx] = packRgba(regRgb, alpha);
  }
}
`;

function fillParamsBuffer(buf, {
  width,
  height,
  count,
  radius,
  stride,
  dither,
  buildMaps,
  lumaSigma,
  chromaSigma,
  spatialSigma,
  lumaBoost,
  chromaBoost,
  profile,
}) {
  const u32 = new Uint32Array(buf);
  const i32 = new Int32Array(buf);
  const f32 = new Float32Array(buf);
  u32[0] = width;
  u32[1] = height;
  u32[2] = count;
  i32[3] = radius;
  i32[4] = stride;
  u32[5] = dither ? 1 : 0;
  u32[6] = buildMaps ? 1 : 0;
  f32[7] = lumaSigma;
  f32[8] = 1.0 / (2.0 * lumaSigma * lumaSigma);
  f32[9] = 1.0 / (2.0 * chromaSigma * chromaSigma);
  f32[10] = 1.0 / (2.0 * spatialSigma * spatialSigma);
  f32[11] = lumaBoost;
  f32[12] = chromaBoost;
  f32[13] = profile.mesoFloor;
  f32[14] = profile.mesoCeil;
  f32[15] = profile.microFloor;
  f32[16] = profile.microCeil;
  f32[17] = profile.epsGuide;
  f32[18] = profile.dabSelectivity;
  f32[19] = profile.minDetailKeep;
}

async function setUpGpu(pixelCount) {
  const bytes = pixelCount * 4;
  const device = await createGpuDevice({
    largeBuffers: bytes > DEFAULT_MAX_BINDING_BYTES,
    neededBytes: bytes,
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

  let preSmoothPipeline;
  let mainPipeline;
  try {
    const preModule = device.createShaderModule({ code: PRE_SMOOTH_SHADER_CODE });
    const mainModule = device.createShaderModule({ code: MAIN_SHADER_CODE });
    [preSmoothPipeline, mainPipeline] = await Promise.all([
      device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: preModule, entryPoint: 'hSmoothMain' },
      }),
      device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: mainModule, entryPoint: 'main' },
      }),
    ]);
  } catch {
    return useFallback();
  }

  const state = {
    device,
    count: 0,
    buffers: null,
    bindGroups: null,
    useFallback,
    async allocate(newCount) {
      const bSize = newCount * 4;
      const maxBytes = Math.min(
        device.limits.maxBufferSize,
        device.limits.maxStorageBufferBindingSize
      );
      if (bSize > maxBytes) return false;

      if (state.buffers) {
        Object.values(state.buffers).forEach((b) => b.destroy());
        state.buffers = null;
      }

      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('validation');

      const paramsPass1Buf = device.createBuffer({
        size: PARAMS_BYTE_SIZE,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      const paramsMidBuf = device.createBuffer({
        size: PARAMS_BYTE_SIZE,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      const paramsFinalBuf = device.createBuffer({
        size: PARAMS_BYTE_SIZE,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

      const srcBuf = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const hSmoothYBuf = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.STORAGE,
      });
      const flatCountBuf = device.createBuffer({
        size: 4,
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
      const stageFlatCount = device.createBuffer({
        size: 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });

      const preSmoothBg = device.createBindGroup({
        layout: preSmoothPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramsPass1Buf } },
          { binding: 1, resource: { buffer: srcBuf } },
          { binding: 2, resource: { buffer: hSmoothYBuf } },
        ],
      });

      const makeMainBg = (pBuf) =>
        device.createBindGroup({
          layout: mainPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: pBuf } },
            { binding: 1, resource: { buffer: srcBuf } },
            { binding: 2, resource: { buffer: hSmoothYBuf } },
            { binding: 3, resource: { buffer: cleanBuf } },
            { binding: 4, resource: { buffer: boostBuf } },
            { binding: 5, resource: { buffer: mapBuf } },
            { binding: 6, resource: { buffer: regimeBuf } },
            { binding: 7, resource: { buffer: flatCountBuf } },
          ],
        });

      const mainPass1Bg = makeMainBg(paramsPass1Buf);
      const mainMidBg = makeMainBg(paramsMidBuf);
      const mainFinalBg = makeMainBg(paramsFinalBuf);

      const allBuffers = [
        paramsPass1Buf,
        paramsMidBuf,
        paramsFinalBuf,
        srcBuf,
        hSmoothYBuf,
        flatCountBuf,
        cleanBuf,
        boostBuf,
        mapBuf,
        regimeBuf,
        stageClean,
        stageBoost,
        stageMap,
        stageRegime,
        stageFlatCount,
      ];

      const valErr = await device.popErrorScope();
      const oomErr = await device.popErrorScope();
      if (valErr || oomErr) {
        allBuffers.forEach((b) => b.destroy());
        return false;
      }

      state.count = newCount;
      state.buffers = {
        paramsPass1Buf,
        paramsMidBuf,
        paramsFinalBuf,
        srcBuf,
        hSmoothYBuf,
        flatCountBuf,
        cleanBuf,
        boostBuf,
        mapBuf,
        regimeBuf,
        stageClean,
        stageBoost,
        stageMap,
        stageRegime,
        stageFlatCount,
      };
      state.bindGroups = { preSmoothBg, mainPass1Bg, mainMidBg, mainFinalBg };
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
        stride = 4,
        lumaSigma = 5.5,
        chromaSigma = 5.5,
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
      const spatialSigma = radius * 0.7;
      const profile = resolveStyleProfile(styleMode);

      const baseParamArgs = {
        width,
        height,
        count,
        radius,
        stride,
        lumaSigma,
        chromaSigma,
        spatialSigma,
        lumaBoost,
        chromaBoost,
        profile,
      };

      const p1Buf = new ArrayBuffer(PARAMS_BYTE_SIZE);
      fillParamsBuffer(p1Buf, {
        ...baseParamArgs,
        dither: dither && totalPasses === 1,
        buildMaps: !cleanOnly,
      });

      const pMidBuf = new ArrayBuffer(PARAMS_BYTE_SIZE);
      fillParamsBuffer(pMidBuf, {
        ...baseParamArgs,
        dither: false,
        buildMaps: false,
      });

      const pFinBuf = new ArrayBuffer(PARAMS_BYTE_SIZE);
      fillParamsBuffer(pFinBuf, {
        ...baseParamArgs,
        dither,
        buildMaps: false,
      });

      const {
        paramsPass1Buf,
        paramsMidBuf,
        paramsFinalBuf,
        srcBuf,
        flatCountBuf,
        cleanBuf,
        boostBuf,
        mapBuf,
        regimeBuf,
        stageClean,
        stageBoost,
        stageMap,
        stageRegime,
        stageFlatCount,
      } = state.buffers;
      const { preSmoothBg, mainPass1Bg, mainMidBg, mainFinalBg } = state.bindGroups;

      device.queue.writeBuffer(paramsPass1Buf, 0, p1Buf);
      if (totalPasses >= 3) device.queue.writeBuffer(paramsMidBuf, 0, pMidBuf);
      if (totalPasses >= 2) device.queue.writeBuffer(paramsFinalBuf, 0, pFinBuf);
      device.queue.writeBuffer(flatCountBuf, 0, new Uint32Array([0]));
      device.queue.writeBuffer(
        srcBuf,
        0,
        new Uint32Array(srcRgba.buffer, srcRgba.byteOffset, count)
      );

      const wgCounts = state.workgroupCounts(count);
      device.pushErrorScope('validation');
      const encoder = device.createCommandEncoder();

      // Pass 1: 1D 5-tap horizontal pre-smooth -> Structure-Guided main filter
      {
        const prePass = encoder.beginComputePass();
        prePass.setPipeline(preSmoothPipeline);
        prePass.setBindGroup(0, preSmoothBg);
        prePass.dispatchWorkgroups(...wgCounts);
        prePass.end();

        const mainPass = encoder.beginComputePass();
        mainPass.setPipeline(mainPipeline);
        mainPass.setBindGroup(0, mainPass1Bg);
        mainPass.dispatchWorkgroups(...wgCounts);
        mainPass.end();
      }

      if (!cleanOnly) {
        encoder.copyBufferToBuffer(boostBuf, 0, stageBoost, 0, bSize);
        encoder.copyBufferToBuffer(mapBuf, 0, stageMap, 0, bSize);
        encoder.copyBufferToBuffer(regimeBuf, 0, stageRegime, 0, bSize);
        encoder.copyBufferToBuffer(flatCountBuf, 0, stageFlatCount, 0, 4);
      }

      // Iterative passes in VRAM (updating hSmoothYBuf on each pass)
      for (let p = 2; p <= totalPasses; p++) {
        encoder.copyBufferToBuffer(cleanBuf, 0, srcBuf, 0, bSize);
        const prePass = encoder.beginComputePass();
        prePass.setPipeline(preSmoothPipeline);
        prePass.setBindGroup(0, preSmoothBg);
        prePass.dispatchWorkgroups(...wgCounts);
        prePass.end();

        const mainPass = encoder.beginComputePass();
        mainPass.setPipeline(mainPipeline);
        mainPass.setBindGroup(0, p === totalPasses ? mainFinalBg : mainMidBg);
        mainPass.dispatchWorkgroups(...wgCounts);
        mainPass.end();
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
        stageFlatCount.mapAsync(GPUMapMode.READ),
      ]);

      const cleanedRgba = new Uint8ClampedArray(stageClean.getMappedRange().slice(0));
      const naturalBoostRgba = new Uint8ClampedArray(stageBoost.getMappedRange().slice(0));
      const isolatedMapRgba = new Uint8ClampedArray(stageMap.getMappedRange().slice(0));
      const regimeMapRgba = new Uint8ClampedArray(stageRegime.getMappedRange().slice(0));
      const flatPx = new Uint32Array(stageFlatCount.getMappedRange())[0];

      stageClean.unmap();
      stageBoost.unmap();
      stageMap.unmap();
      stageRegime.unmap();
      stageFlatCount.unmap();

      const celAreaPct = Number(((flatPx / Math.max(1, count)) * 100).toFixed(1));
      return { cleanedRgba, naturalBoostRgba, isolatedMapRgba, regimeMapRgba, celAreaPct };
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
