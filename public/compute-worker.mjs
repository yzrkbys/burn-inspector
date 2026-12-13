import {
  runBilateralCpu,
  flattenConnectedBackground,
  computeBurnMetrics,
  computeDetailRetention,
  resolveStyleEndpoints,
  STYLE_MODES,
} from './compute-core.mjs';

const WORKGROUP_SIZE = 64;
const DEFAULT_MAX_BINDING_BYTES = 128 * 1024 * 1024;
const PARAMS_BYTE_SIZE = 96; // 24 * 4 bytes (16-byte aligned)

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

const SHADER_CODE = /* wgsl */ `
struct Params {
  width: u32,
  height: u32,
  count: u32,
  radius: i32,
  stride: i32,
  dither: u32,
  useSpatialRayCast: u32,
  rayStep: i32,
  maxRaySteps: i32,
  dilateRadius: i32,
  inv2YL2: f32,
  inv2C2: f32,
  inv2S2: f32,
  lumaBoost: f32,
  chromaBoost: f32,
  fixedCelScore: f32,
  celLumaPreserve: f32,
  bgLumaPreserve: f32,
  celChromaGuideSigma: f32,
  bgChromaGuideSigma: f32,
  celStripeSelectivity: f32,
  bgStripeSelectivity: f32,
  buildMaps: u32,
  pad0: u32,
};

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

fn lumaFromPacked(p: u32) -> f32 {
  let rgb = unpackRgb(p);
  return 0.299 * rgb.x + 0.587 * rgb.y + 0.114 * rgb.z;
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

// ---------- Pre-Pass 1 & 2 Bindings (Spatial Ink & Ray-Cast Regime) ----------
@group(0) @binding(0) var<uniform> rParams: Params;
@group(0) @binding(1) var<storage, read> rSrcPacked: array<u32>;
@group(0) @binding(2) var<storage, read_write> inkMaskBuf: array<u32>;
@group(0) @binding(3) var<storage, read_write> celScoreOut: array<f32>;
@group(0) @binding(4) var<storage, read_write> celCounter: array<atomic<u32>>;

fn isRawInkAt(x: i32, y: i32, w: i32, h: i32) -> bool {
  if (x < 2 || x >= w - 2 || y < 2 || y >= h - 2) { return false; }
  let uw = u32(w);
  let idx = u32(y) * uw + u32(x);
  let c = lumaFromPacked(rSrcPacked[idx]);
  let darkH = (lumaFromPacked(rSrcPacked[idx - 2u]) - c > 18.0) &&
              (lumaFromPacked(rSrcPacked[idx + 2u]) - c > 18.0);
  let darkV = (lumaFromPacked(rSrcPacked[idx - 2u * uw]) - c > 18.0) &&
              (lumaFromPacked(rSrcPacked[idx + 2u * uw]) - c > 18.0);
  let gx = abs(lumaFromPacked(rSrcPacked[idx + 1u]) - lumaFromPacked(rSrcPacked[idx - 1u]));
  let gy = abs(lumaFromPacked(rSrcPacked[idx + uw]) - lumaFromPacked(rSrcPacked[idx - uw]));
  let sharpStep = (c < 75.0) && ((gx + gy) > 38.0);
  return darkH || darkV || sharpStep;
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn inkDetectMain(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let idx = id.x + id.y * groups.x * ${WORKGROUP_SIZE}u;
  if (idx >= rParams.count) { return; }
  if (rParams.useSpatialRayCast == 0u) {
    inkMaskBuf[idx] = 0u;
    return;
  }

  let w = i32(rParams.width);
  let h = i32(rParams.height);
  let x = i32(idx % rParams.width);
  let y = i32(idx / rParams.width);

  let raw = isRawInkAt(x, y, w, h);
  var dil = raw;
  let dr = rParams.dilateRadius;
  if (!dil && dr > 0) {
    for (var dy = -dr; dy <= dr; dy++) {
      for (var dx = -dr; dx <= dr; dx++) {
        if (isRawInkAt(x + dx, y + dy, w, h)) {
          dil = true;
          break;
        }
      }
      if (dil) { break; }
    }
  }
  // bit 0 = rawInk, bit 1 = dilatedInk
  inkMaskBuf[idx] = select(0u, 1u, raw) | select(0u, 2u, dil);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn celRayMain(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let idx = id.x + id.y * groups.x * ${WORKGROUP_SIZE}u;
  if (idx >= rParams.count) { return; }

  if (rParams.useSpatialRayCast == 0u) {
    let fixedVal = rParams.fixedCelScore;
    celScoreOut[idx] = fixedVal;
    if (fixedVal >= 0.5) {
      atomicAdd(&celCounter[0], 1u);
    }
    return;
  }

  let w = i32(rParams.width);
  let h = i32(rParams.height);
  let x = i32(idx % rParams.width);
  let y = i32(idx / rParams.width);

  if (x < 1 || x >= w - 1 || y < 1 || y >= h - 1 || (inkMaskBuf[idx] & 1u) != 0u) {
    celScoreOut[idx] = 0.0;
    return;
  }

  let c0 = lumaFromPacked(rSrcPacked[idx]);
  let hSpan = min(3, min(x, w - 1 - x));
  let hDiff = abs(
    lumaFromPacked(rSrcPacked[u32(y * w + x + hSpan)]) -
    lumaFromPacked(rSrcPacked[u32(y * w + x - hSpan)])
  );
  if (hDiff > 4.5) {
    celScoreOut[idx] = 0.0;
    return;
  }

  let dirs = array<vec2i, 8>(
    vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1),
    vec2i(1, 1), vec2i(-1, 1), vec2i(1, -1), vec2i(-1, -1)
  );
  let stepLen = rParams.rayStep;
  let maxSt = rParams.maxRaySteps;
  var enclosedDirs = 0;

  for (var d = 0; d < 8; d++) {
    let stepVec = dirs[d] * stepLen;
    var rx = x;
    var ry = y;
    var hitInk = false;
    for (var s = 1; s <= maxSt; s++) {
      rx += stepVec.x;
      ry += stepVec.y;
      if (rx < 0 || rx >= w || ry < 0 || ry >= h) { break; }
      let rIdx = u32(ry * w + rx);
      if ((inkMaskBuf[rIdx] & 2u) != 0u) {
        hitInk = true;
        break;
      }
      if (abs(lumaFromPacked(rSrcPacked[rIdx]) - c0) > 11.0) {
        break;
      }
    }
    if (hitInk) {
      enclosedDirs += 1;
    }
  }

  let score = clamp((f32(enclosedDirs) - 3.5) / 2.5, 0.0, 1.0);
  celScoreOut[idx] = score;
  if (score >= 0.5) {
    atomicAdd(&celCounter[0], 1u);
  }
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
  useSpatialRayCast: u32,
  rayStep: i32,
  maxRaySteps: i32,
  dilateRadius: i32,
  inv2YL2: f32,
  inv2C2: f32,
  inv2S2: f32,
  lumaBoost: f32,
  chromaBoost: f32,
  fixedCelScore: f32,
  celLumaPreserve: f32,
  bgLumaPreserve: f32,
  celChromaGuideSigma: f32,
  bgChromaGuideSigma: f32,
  celStripeSelectivity: f32,
  bgStripeSelectivity: f32,
  buildMaps: u32,
  pad0: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> srcPacked: array<u32>;
@group(0) @binding(2) var<storage, read> celScoreBuf: array<f32>;
@group(0) @binding(3) var<storage, read_write> cleanPacked: array<u32>;
@group(0) @binding(4) var<storage, read_write> boostPacked: array<u32>;
@group(0) @binding(5) var<storage, read_write> mapPacked: array<u32>;
@group(0) @binding(6) var<storage, read_write> regimePacked: array<u32>;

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

  let rawPacked = srcPacked[idx];
  let alpha = (rawPacked >> 24u) & 0xffu;
  let origRgb = unpackRgb(rawPacked);
  let cYcc = rgbToYCbCr(origRgb);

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

  let cel = celScoreBuf[idx];
  let reliefBoost = (1.0 - cel) * clamp((localRange - 2.5) / 6.0, 0.0, 1.0);
  let lumaPreserve = min(1.0, mix(params.bgLumaPreserve, params.celLumaPreserve, cel) + reliefBoost * 0.07);
  let chromaGuideSigma = mix(params.bgChromaGuideSigma, params.celChromaGuideSigma, cel);
  let stripeSelectivity = min(0.85, mix(params.bgStripeSelectivity, params.celStripeSelectivity, cel) + reliefBoost * 0.14);
  let inv2CL2 = 1.0 / (2.0 * chromaGuideSigma * chromaGuideSigma);

  var stripeGate = 1.0;
  if (stripeSelectivity > 0.005) {
    var vHoriz = 0.0;
    var wHoriz = 0.0;
    var vVert = 0.0;
    var wVert = 0.0;
    for (var k = -12; k <= 12; k += 4) {
      if (k != 0) {
        let hx = u32(clamp(x + k, 0, w - 1));
        let hYcc = rgbToYCbCr(unpackRgb(srcPacked[u32(y) * params.width + hx]));
        let hdY = hYcc.x - cYcc.x;
        let hw = exp(-(hdY * hdY) * 0.008);
        let hdCb = hYcc.y - cYcc.y;
        let hdCr = hYcc.z - cYcc.z;
        vHoriz += (hdCb * hdCb + hdCr * hdCr) * hw;
        wHoriz += hw;

        let vy = u32(clamp(y + k, 0, h - 1));
        let vYcc = rgbToYCbCr(unpackRgb(srcPacked[vy * params.width + u32(x)]));
        let vdY = vYcc.x - cYcc.x;
        let vw = exp(-(vdY * vdY) * 0.008);
        let vdCb = vYcc.y - cYcc.y;
        let vdCr = vYcc.z - cYcc.z;
        vVert += (vdCb * vdCb + vdCr * vdCr) * vw;
        wVert += vw;
      }
    }
    let meanH = select(0.0, vHoriz / max(wHoriz, 1e-5), wHoriz > 0.2);
    let meanV = select(0.0, vVert / max(wVert, 1e-5), wVert > 0.2);
    let anisoRatio = (meanV + 0.15) / (meanH * 1.35 + meanV + 0.25);
    let dirWeight = clamp((anisoRatio - 0.32) / 0.33, 0.0, 1.0);
    stripeGate = 1.0 - stripeSelectivity * (1.0 - dirWeight);
  }

  var accY = 0.0;
  var wSumY = 0.0;
  var accCb = 0.0;
  var accCr = 0.0;
  var wSumC = 0.0;

  let rad = params.radius;
  let st = max(1, params.stride);

  for (var dy = -rad; dy <= rad; dy += st) {
    let ny = reflectCoord(y + dy, h);
    let rowBase = ny * params.width;
    for (var dx = -rad; dx <= rad; dx += st) {
      let nx = reflectCoord(x + dx, w);
      let nYcc = rgbToYCbCr(unpackRgb(srcPacked[rowBase + nx]));
      let dY = nYcc.x - cYcc.x;
      let dCb = nYcc.y - cYcc.y;
      let dCr = nYcc.z - cYcc.z;
      let dChroma2 = (dCb * dCb + dCr * dCr) * params.inv2C2;
      let sw = exp(-f32(dx * dx + dy * dy) * params.inv2S2);

      let expY = -(dY * dY) * params.inv2YL2 - dChroma2;
      if (expY > -14.0) {
        let wy = sw * exp(expY);
        accY += nYcc.x * wy;
        wSumY += wy;
      }

      let expC = -(dY * dY) * inv2CL2 - dChroma2;
      if (expC > -14.0) {
        let wc = sw * exp(expC);
        accCb += nYcc.y * wc;
        accCr += nYcc.z * wc;
        wSumC += wc;
      }
    }
  }

  let baseY = select(cYcc.x, accY / max(wSumY, 1e-8), wSumY > 1e-8);
  let baseCb = select(cYcc.y, accCb / max(wSumC, 1e-8), wSumC > 1e-8);
  let baseCr = select(cYcc.z, accCr / max(wSumC, 1e-8), wSumC > 1e-8);

  let yKeep = max(edgeProtect, lumaPreserve);
  let cCleanWeight = (1.0 - edgeProtect) * stripeGate;

  let finYcc = vec3f(
    mix(baseY, cYcc.x, yKeep),
    cYcc.y + (baseCb - cYcc.y) * cCleanWeight,
    cYcc.z + (baseCr - cYcc.z) * cCleanWeight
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
    let baseYcc = vec3f(baseY, baseCb, baseCr);
    let res = sYcc - baseYcc;

    let bstYcc = vec3f(
      baseYcc.x + res.x * params.lumaBoost,
      baseYcc.y + res.y * params.chromaBoost,
      baseYcc.z + res.z * params.chromaBoost
    );
    boostPacked[idx] = packRgba(yCbCrToRgb(bstYcc), alpha);

    let mapYcc = vec3f(
      128.0 + (cYcc.x - 128.0) * 0.18 + res.x * (params.lumaBoost * 1.15),
      128.0 + res.y * (params.chromaBoost * 1.15),
      128.0 + res.z * (params.chromaBoost * 1.15)
    );
    mapPacked[idx] = packRgba(yCbCrToRgb(mapYcc), alpha);

    let dimRgb = origRgb * 0.38;
    let bgW = (1.0 - cel) * (1.0 - edgeProtect);
    let celW = cel * (1.0 - edgeProtect);
    let regRgb = vec3f(
      dimRgb.x + 245.0 * bgW * 0.55 + 240.0 * edgeProtect * 0.75,
      dimRgb.y + 195.0 * celW * 0.70 + 165.0 * bgW * 0.50 + 240.0 * edgeProtect * 0.75,
      dimRgb.z + 255.0 * celW * 0.80 + 35.0 * bgW * 0.30 + 250.0 * edgeProtect * 0.75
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
  useSpatialRayCast,
  rayStep,
  maxRaySteps,
  dilateRadius,
  lumaSigma,
  chromaSigma,
  spatialSigma,
  lumaBoost,
  chromaBoost,
  endpoints,
  buildMaps,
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
  u32[6] = useSpatialRayCast ? 1 : 0;
  i32[7] = rayStep;
  i32[8] = maxRaySteps;
  i32[9] = dilateRadius;
  f32[10] = 1.0 / (2.0 * lumaSigma * lumaSigma);
  f32[11] = 1.0 / (2.0 * chromaSigma * chromaSigma);
  f32[12] = 1.0 / (2.0 * spatialSigma * spatialSigma);
  f32[13] = lumaBoost;
  f32[14] = chromaBoost;
  f32[15] = endpoints.fixedCelScore;
  f32[16] = endpoints.celEndpoint.lumaPreserve;
  f32[17] = endpoints.bgEndpoint.lumaPreserve;
  f32[18] = endpoints.celEndpoint.chromaGuideLumaSigma;
  f32[19] = endpoints.bgEndpoint.chromaGuideLumaSigma;
  f32[20] = endpoints.celEndpoint.stripeSelectivity;
  f32[21] = endpoints.bgEndpoint.stripeSelectivity;
  u32[22] = buildMaps ? 1 : 0;
  u32[23] = 0;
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

  let inkPipeline;
  let celRayPipeline;
  let mainPipeline;
  let regimeBgl;
  try {
    const regimeModule = device.createShaderModule({ code: SHADER_CODE });
    const mainModule = device.createShaderModule({ code: MAIN_SHADER_CODE });
    regimeBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const regimeLayout = device.createPipelineLayout({ bindGroupLayouts: [regimeBgl] });
    [inkPipeline, celRayPipeline, mainPipeline] = await Promise.all([
      device.createComputePipelineAsync({
        layout: regimeLayout,
        compute: { module: regimeModule, entryPoint: 'inkDetectMain' },
      }),
      device.createComputePipelineAsync({
        layout: regimeLayout,
        compute: { module: regimeModule, entryPoint: 'celRayMain' },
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
      const inkMaskBuf = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.STORAGE,
      });
      const celScoreBuf = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.STORAGE,
      });
      const celCountBuf = device.createBuffer({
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
      const stageCelCount = device.createBuffer({
        size: 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });

      const regimeBg = device.createBindGroup({
        layout: regimeBgl,
        entries: [
          { binding: 0, resource: { buffer: paramsPass1Buf } },
          { binding: 1, resource: { buffer: srcBuf } },
          { binding: 2, resource: { buffer: inkMaskBuf } },
          { binding: 3, resource: { buffer: celScoreBuf } },
          { binding: 4, resource: { buffer: celCountBuf } },
        ],
      });

      const makeMainBg = (pBuf) =>
        device.createBindGroup({
          layout: mainPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: pBuf } },
            { binding: 1, resource: { buffer: srcBuf } },
            { binding: 2, resource: { buffer: celScoreBuf } },
            { binding: 3, resource: { buffer: cleanBuf } },
            { binding: 4, resource: { buffer: boostBuf } },
            { binding: 5, resource: { buffer: mapBuf } },
            { binding: 6, resource: { buffer: regimeBuf } },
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
        inkMaskBuf,
        celScoreBuf,
        celCountBuf,
        cleanBuf,
        boostBuf,
        mapBuf,
        regimeBuf,
        stageClean,
        stageBoost,
        stageMap,
        stageRegime,
        stageCelCount,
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
        inkMaskBuf,
        celScoreBuf,
        celCountBuf,
        cleanBuf,
        boostBuf,
        mapBuf,
        regimeBuf,
        stageClean,
        stageBoost,
        stageMap,
        stageRegime,
        stageCelCount,
      };
      state.bindGroups = { regimeBg, mainPass1Bg, mainMidBg, mainFinalBg };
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
      const endpoints = resolveStyleEndpoints(styleMode, lumaSigma);

      const rayStep = Math.max(1, Math.min(4, Math.round(Math.min(width, height) / 260)));
      const dilateRadius = rayStep > 1 ? Math.min(2, rayStep - 1) : 0;
      const maxReachPx = Math.round(Math.min(width, height) * 0.45);
      const maxRaySteps = Math.max(16, Math.min(96, Math.ceil(maxReachPx / rayStep)));

      const baseParamArgs = {
        width,
        height,
        count,
        radius,
        stride,
        useSpatialRayCast: endpoints.useSpatialRayCast,
        rayStep,
        maxRaySteps,
        dilateRadius,
        lumaSigma,
        chromaSigma,
        spatialSigma,
        lumaBoost,
        chromaBoost,
        endpoints,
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
        celCountBuf,
        cleanBuf,
        boostBuf,
        mapBuf,
        regimeBuf,
        stageClean,
        stageBoost,
        stageMap,
        stageRegime,
        stageCelCount,
      } = state.buffers;
      const { regimeBg, mainPass1Bg, mainMidBg, mainFinalBg } = state.bindGroups;

      device.queue.writeBuffer(paramsPass1Buf, 0, p1Buf);
      if (totalPasses >= 3) device.queue.writeBuffer(paramsMidBuf, 0, pMidBuf);
      if (totalPasses >= 2) device.queue.writeBuffer(paramsFinalBuf, 0, pFinBuf);
      device.queue.writeBuffer(celCountBuf, 0, new Uint32Array([0]));
      device.queue.writeBuffer(
        srcBuf,
        0,
        new Uint32Array(srcRgba.buffer, srcRgba.byteOffset, count)
      );

      const wgCounts = state.workgroupCounts(count);
      device.pushErrorScope('validation');
      const encoder = device.createCommandEncoder();

      // Pre-passes: 1) Ink wall detection & dilation -> 2) 8-dir ink-enclosure ray-cast
      if (endpoints.useSpatialRayCast) {
        const inkPass = encoder.beginComputePass();
        inkPass.setPipeline(inkPipeline);
        inkPass.setBindGroup(0, regimeBg);
        inkPass.dispatchWorkgroups(...wgCounts);
        inkPass.end();
      }
      {
        const rayPass = encoder.beginComputePass();
        rayPass.setPipeline(celRayPipeline);
        rayPass.setBindGroup(0, regimeBg);
        rayPass.dispatchWorkgroups(...wgCounts);
        rayPass.end();
      }

      // Pass 1 (also builds original-source boost, isolated map, and spatial regime map)
      {
        const pass = encoder.beginComputePass();
        pass.setPipeline(mainPipeline);
        pass.setBindGroup(0, mainPass1Bg);
        pass.dispatchWorkgroups(...wgCounts);
        pass.end();
      }

      if (!cleanOnly) {
        encoder.copyBufferToBuffer(boostBuf, 0, stageBoost, 0, bSize);
        encoder.copyBufferToBuffer(mapBuf, 0, stageMap, 0, bSize);
        encoder.copyBufferToBuffer(regimeBuf, 0, stageRegime, 0, bSize);
        encoder.copyBufferToBuffer(celCountBuf, 0, stageCelCount, 0, 4);
      }

      // Iterative passes in VRAM reusing the original celScoreBuf
      for (let p = 2; p <= totalPasses; p++) {
        encoder.copyBufferToBuffer(cleanBuf, 0, srcBuf, 0, bSize);
        const pass = encoder.beginComputePass();
        pass.setPipeline(mainPipeline);
        pass.setBindGroup(0, p === totalPasses ? mainFinalBg : mainMidBg);
        pass.dispatchWorkgroups(...wgCounts);
        pass.end();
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
        stageCelCount.mapAsync(GPUMapMode.READ),
      ]);

      const cleanedRgba = new Uint8ClampedArray(stageClean.getMappedRange().slice(0));
      const naturalBoostRgba = new Uint8ClampedArray(stageBoost.getMappedRange().slice(0));
      const isolatedMapRgba = new Uint8ClampedArray(stageMap.getMappedRange().slice(0));
      const regimeMapRgba = new Uint8ClampedArray(stageRegime.getMappedRange().slice(0));
      const celPx = new Uint32Array(stageCelCount.getMappedRange())[0];

      stageClean.unmap();
      stageBoost.unmap();
      stageMap.unmap();
      stageRegime.unmap();
      stageCelCount.unmap();

      const celAreaPct = Number(((celPx / Math.max(1, count)) * 100).toFixed(1));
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
