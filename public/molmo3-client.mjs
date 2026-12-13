import { samplePatchMedianRgb } from './compute-core.mjs';

export const DEFAULT_OLLAMA_URL = 'http://127.0.0.1:11434';
export const MIN_MOLMO3_OLLAMA_VERSION = '0.40.20';

export const DEFAULT_SEG_PROMPT = "Segment the character's shirt, skirt, clothing, and skin.";
export const DEFAULT_PROTECT_PROMPT = 'Point to all eyes, mouths, and text labels in this image.';

/**
 * Compares two numeric semver strings (e.g. "0.40.19" vs "0.40.20").
 * Returns -1 if a < b, 0 if equal, 1 if a > b.
 */
export function compareSemver(a, b) {
  const pa = String(a || '0.0.0')
    .replace(/^v/i, '')
    .split('-')[0]
    .split('.')
    .map((n) => Number(n) || 0);
  const pb = String(b || '0.0.0')
    .replace(/^v/i, '')
    .split('-')[0]
    .split('.')
    .map((n) => Number(n) || 0);
  const len = Math.max(pa.length, pb.length, 3);
  for (let i = 0; i < len; i++) {
    const va = pa[i] || 0;
    const vb = pb[i] || 0;
    if (va < vb) return -1;
    if (va > vb) return 1;
  }
  return 0;
}

/**
 * Decodes a COCO compressed column-major RLE mask object `{ size: [h, w], counts: string }`
 * emitted by Ollama v0.40.20+ (`model/molmo3/document.go`) into a row-major `Uint8Array(w * h)`
 * where `255` indicates inside the mask and `0` indicates outside.
 */
export function decodeCocoRleMask(rleObj) {
  if (!rleObj || !Array.isArray(rleObj.size) || typeof rleObj.counts !== 'string') {
    throw new Error('Invalid COCO RLE mask object');
  }
  const [h, w] = rleObj.size;
  if (!(h > 0 && w > 0)) {
    throw new Error(`Invalid RLE dimensions: ${h}x${w}`);
  }

  const s = rleObj.counts;
  const runs = [];
  let p = 0;
  while (p < s.length) {
    let val = 0;
    let k = 0;
    let more = true;
    while (more) {
      if (p >= s.length) throw new Error('Truncated COCO RLE string');
      const c = s.charCodeAt(p) - 48;
      p++;
      val |= (c & 0x1f) << (5 * k);
      more = (c & 0x20) !== 0;
      k++;
      if (!more && (c & 0x10) !== 0) {
        val |= -1 << (5 * k);
      }
    }
    if (runs.length > 2) {
      val += runs[runs.length - 2];
    }
    runs.push(val);
  }

  const total = w * h;
  const colMajor = new Uint8Array(total);
  let pos = 0;
  let active = 0;
  for (let i = 0; i < runs.length; i++) {
    const r = runs[i];
    if (r < 0 || pos + r > total) {
      throw new Error('COCO RLE run exceeds mask bounds');
    }
    if (active) {
      colMajor.fill(255, pos, pos + r);
    }
    pos += r;
    active ^= 1;
  }

  const rowMajor = new Uint8Array(total);
  let srcIdx = 0;
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) {
      if (colMajor[srcIdx]) {
        rowMajor[y * w + x] = 255;
      }
      srcIdx++;
    }
  }
  return rowMajor;
}

/**
 * Encodes a row-major `Uint8Array(w * h)` mask (`>0` = true) into COCO compressed column-major RLE
 * (matching Ollama `documentMaskRLE` for unit testing).
 */
export function encodeCocoRleMask(rowMajor, width, height) {
  const runs = [];
  let prev = false;
  let run = 0;
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) {
      const bit = rowMajor[y * width + x] > 0;
      if (bit !== prev) {
        runs.push(run);
        run = 0;
        prev = bit;
      }
      run++;
    }
  }
  runs.push(run);

  let counts = '';
  for (let i = 0; i < runs.length; i++) {
    let value = runs[i];
    if (i > 2) value -= runs[i - 2];
    for (;;) {
      let c = value & 31;
      value >>= 5;
      let more = value !== 0;
      if ((c & 16) !== 0) {
        more = value !== -1;
      }
      if (more) c |= 32;
      counts += String.fromCharCode(c + 48);
      if (!more) break;
    }
  }
  return { size: [height, width], counts };
}

/**
 * Parses a Molmo 3 grounding JSON string returned by Ollama (`format: "json"`).
 */
export function parseMolmoGroundingJson(contentStr) {
  const doc = typeof contentStr === 'string' ? JSON.parse(contentStr) : contentStr;
  const points = [];
  const masks = [];

  for (const elem of doc?.multi_modal || []) {
    if (elem.type === 'points' && Array.isArray(elem.coordinates)) {
      for (const c of elem.coordinates) {
        if (typeof c.x === 'number' && typeof c.y === 'number') {
          points.push({
            mm_ix: c.mm_ix ?? 0,
            x: c.x,
            y: c.y,
            x_norm: c.x_norm ?? 0,
            y_norm: c.y_norm ?? 0,
            label: elem.label || '',
            confidence: elem.confidence ?? null,
          });
        }
      }
    } else if (elem.type === 'segmentation' && Array.isArray(elem.masks)) {
      for (const rle of elem.masks) {
        masks.push(decodeCocoRleMask(rle));
      }
    }
  }

  return {
    text: doc?.text || '',
    points,
    masks,
  };
}

function normalizeHostUrl(hostUrl) {
  return String(hostUrl || DEFAULT_OLLAMA_URL).trim().replace(/\/+$/, '');
}

/**
 * Checks local Ollama reachability, version (`>= 0.40.20`), and installed `molmo3` models.
 */
export async function checkOllamaMolmoStatus(hostUrl = DEFAULT_OLLAMA_URL, fetchImpl = fetch) {
  const base = normalizeHostUrl(hostUrl);
  try {
    const [verResp, tagsResp] = await Promise.all([
      fetchImpl(`${base}/api/version`),
      fetchImpl(`${base}/api/tags`),
    ]);
    if (!verResp.ok || !tagsResp.ok) {
      return {
        online: false,
        version: null,
        versionSupported: false,
        molmoModels: [],
        recommendedModel: 'molmo3:4b',
        message: `Ollama API 応答エラー (${verResp.status})`,
      };
    }
    const verJson = await verResp.json();
    const tagsJson = await tagsResp.json();
    const version = verJson?.version || '0.0.0';
    const versionSupported = compareSemver(version, MIN_MOLMO3_OLLAMA_VERSION) >= 0;

    const allModels = (tagsJson?.models || []).map((m) => m.name).filter(Boolean);
    const molmoModels = allModels.filter((n) => /^molmo3(\b|:)/i.test(n));
    const recommendedModel = molmoModels[0] || 'molmo3:4b';

    if (!versionSupported) {
      return {
        online: true,
        version,
        versionSupported: false,
        molmoModels,
        recommendedModel,
        message: `Ollama v${version} を検出 — molmo3 には v${MIN_MOLMO3_OLLAMA_VERSION} 以降への更新が必要です`,
      };
    }
    if (molmoModels.length === 0) {
      return {
        online: true,
        version,
        versionSupported: true,
        molmoModels: [],
        recommendedModel: 'molmo3:4b',
        message: `Ollama v${version} 接続OK — ターミナルで ollama pull molmo3:4b を実行してください`,
      };
    }
    return {
      online: true,
      version,
      versionSupported: true,
      molmoModels,
      recommendedModel,
      message: `準備完了: Ollama v${version} (${recommendedModel})`,
    };
  } catch {
    return {
      online: false,
      version: null,
      versionSupported: false,
      molmoModels: [],
      recommendedModel: 'molmo3:4b',
      message: `Ollama 未起動 (${base})`,
    };
  }
}

async function callOllamaMolmoChat({ hostUrl, model, prompt, imagesBase64, signal, fetchImpl = fetch }) {
  const base = normalizeHostUrl(hostUrl);
  const resp = await fetchImpl(`${base}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    signal,
    body: JSON.stringify({
      model,
      stream: false,
      format: 'json',
      messages: [
        {
          role: 'user',
          content: prompt,
          images: imagesBase64,
        },
      ],
      options: {
        temperature: 0.0,
        num_predict: 512,
      },
    }),
  });

  if (!resp.ok) {
    const errText = await resp.text().catch(() => '');
    throw new Error(`Ollama API エラー (${resp.status}): ${errText || resp.statusText}`);
  }
  const json = await resp.json();
  const content = json?.message?.content || '';
  return parseMolmoGroundingJson(content);
}

/**
 * Runs the verified 2-stage Molmo 3 hybrid grounding pipeline:
 *  1) Semantic paint-region RLE segmentation (`<seg>`) on the original image
 *     (plus automatic residual-map hotspot pointing fallback for non-character scenes)
 *  2) Eye / mouth / blush / text coordinate pointing (`<points>`) for detail protection
 */
export async function runMolmo3HybridGrounding({
  hostUrl = DEFAULT_OLLAMA_URL,
  model = 'molmo3:4b',
  origPngBase64,
  residualPngBase64 = null,
  segPrompt = DEFAULT_SEG_PROMPT,
  protectPrompt = DEFAULT_PROTECT_PROMPT,
  onProgress,
  signal,
  fetchImpl = fetch,
}) {
  const t0 = performance.now();

  onProgress?.({ step: 1, totalSteps: 2, label: 'Molmo 3: 衣装・肌などの塗り領域マスクを生成中…' });
  const segRes = await callOllamaMolmoChat({
    hostUrl,
    model,
    prompt: segPrompt,
    imagesBase64: [origPngBase64],
    signal,
    fetchImpl,
  });

  let fallbackBoostPoints = [];
  if (segRes.masks.length === 0 && residualPngBase64) {
    onProgress?.({ step: 1, totalSteps: 2, label: 'Molmo 3: 残存ノイズマップ上の色滲み箇所をポインティング中…' });
    const fbRes = await callOllamaMolmoChat({
      hostUrl,
      model,
      prompt: 'Point to the pink and magenta patches.',
      imagesBase64: [residualPngBase64],
      signal,
      fetchImpl,
    });
    fallbackBoostPoints = fbRes.points;
  }

  onProgress?.({ step: 2, totalSteps: 2, label: 'Molmo 3: 目・口・チーク・文字ラベルの保護座標を検出中…' });
  const protRes = await callOllamaMolmoChat({
    hostUrl,
    model,
    prompt: protectPrompt,
    imagesBase64: [origPngBase64],
    signal,
    fetchImpl,
  });

  return {
    segMasks: segRes.masks,
    fallbackBoostPoints,
    protectPoints: protRes.points,
    elapsedMs: Math.round(performance.now() - t0),
  };
}

/**
 * Synthesizes the spatially modulated deep-cleansing image and diagnostic mask overlay
 * from cached Molmo 3 masks & protection points in <25ms (allowing instant slider tuning).
 */
export function synthesizeMolmoHybridClean({
  origRgba,
  gentleRgba,
  strongRgba,
  width,
  height,
  segMasks = [],
  fallbackBoostPoints = [],
  protectPoints = [],
  includeOuterBg = true,
  protectRadius = 68,
}) {
  const n = width * height;
  const alpha = new Float32Array(n);

  // 1) Precompute gradient / dark line-art barrier
  const luma = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    luma[i] = 0.299 * origRgba[o] + 0.587 * origRgba[o + 1] + 0.114 * origRgba[o + 2];
  }
  const edgeStop = new Uint8Array(n);
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const idx = y * width + x;
      const gx = Math.abs(luma[idx + 1] - luma[idx - 1]);
      const gy = Math.abs(luma[idx + width] - luma[idx - width]);
      if (gx + gy > 20 || luma[idx] < 42) edgeStop[idx] = 1;
    }
  }

  // 2) Apply Molmo 3 RLE semantic part masks
  for (const mask of segMasks) {
    if (mask.length !== n) continue;
    for (let i = 0; i < n; i++) {
      if (mask[i] > 127 && !edgeStop[i]) {
        alpha[i] = 1.0;
      }
    }
  }

  // 3) Include border-connected flat background so mottled background burn is also deep-cleaned
  if (includeOuterBg) {
    const rs = [];
    const gs = [];
    const bs = [];
    const stepX = Math.max(1, Math.floor(width / 64));
    const stepY = Math.max(1, Math.floor(height / 64));
    for (let x = 0; x < width; x += stepX) {
      const t = x * 4;
      const b = ((height - 1) * width + x) * 4;
      rs.push(origRgba[t], origRgba[b]);
      gs.push(origRgba[t + 1], origRgba[b + 1]);
      bs.push(origRgba[t + 2], origRgba[b + 2]);
    }
    for (let y = 0; y < height; y += stepY) {
      const l = y * width * 4;
      const r = (y * width + (width - 1)) * 4;
      rs.push(origRgba[l], origRgba[r]);
      gs.push(origRgba[l + 1], origRgba[r + 1]);
      bs.push(origRgba[l + 2], origRgba[r + 2]);
    }
    rs.sort((a, b) => a - b);
    gs.sort((a, b) => a - b);
    bs.sort((a, b) => a - b);
    const bgR = rs[rs.length >> 1] || 190;
    const bgG = gs[gs.length >> 1] || 190;
    const bgB = bs[bs.length >> 1] || 195;

    const visitedBg = new Uint8Array(n);
    const bgQueue = new Int32Array(n);
    let qHead = 0;
    let qTail = 0;
    const trySeedBg = (idx) => {
      if (visitedBg[idx] || edgeStop[idx]) return;
      const cy = (idx / width) | 0;
      const cx = idx - cy * width;
      // Only treat outer background as flat solid backdrop if locally smooth (protects lineless clouds & foliage!)
      const xL = Math.max(0, cx - 3);
      const xR = Math.min(width - 1, cx + 3);
      const yU = Math.max(0, cy - 3);
      const yD = Math.min(height - 1, cy + 3);
      if (
        Math.abs(luma[cy * width + xR] - luma[cy * width + xL]) > 2.2 ||
        Math.abs(luma[yD * width + cx] - luma[yU * width + cx]) > 3.2
      ) {
        return;
      }
      const o = idx * 4;
      const d =
        Math.abs(origRgba[o] - bgR) +
        Math.abs(origRgba[o + 1] - bgG) +
        Math.abs(origRgba[o + 2] - bgB);
      if (d <= 24) {
        visitedBg[idx] = 1;
        bgQueue[qTail++] = idx;
      }
    };
    for (let x = 0; x < width; x++) {
      trySeedBg(x);
      trySeedBg((height - 1) * width + x);
    }
    for (let y = 1; y < height - 1; y++) {
      trySeedBg(y * width);
      trySeedBg(y * width + (width - 1));
    }
    while (qHead < qTail) {
      const cur = bgQueue[qHead++];
      alpha[cur] = 1.0;
      const cy = (cur / width) | 0;
      const cx = cur - cy * width;
      if (cx > 0) trySeedBg(cur - 1);
      if (cx < width - 1) trySeedBg(cur + 1);
      if (cy > 0) trySeedBg(cur - width);
      if (cy < height - 1) trySeedBg(cur + width);
    }
  }

  // 4) Fallback: edge-stopped BFS region growth from residual-map hotspot points (for non-character scenes)
  if (fallbackBoostPoints.length > 0) {
    const maxRadius = Math.round(Math.min(width, height) * 0.16);
    const sigmaDist2 = 2 * (maxRadius * 0.65) * (maxRadius * 0.65);
    const visitedStamp = new Int32Array(n);
    let stamp = 0;
    const queue = new Int32Array(n);

    for (const pt of fallbackBoostPoints) {
      let sx = Math.max(2, Math.min(width - 3, Math.round(pt.x)));
      let sy = Math.max(2, Math.min(height - 3, Math.round(pt.y)));
      if (edgeStop[sy * width + sx]) continue;

      const seedRgb = samplePatchMedianRgb(origRgba, width, height, sx, sy, 4);
      stamp++;
      let head = 0;
      let tail = 0;
      const sIdx = sy * width + sx;
      visitedStamp[sIdx] = stamp;
      queue[tail++] = sIdx;

      while (head < tail) {
        const cur = queue[head++];
        const cy = (cur / width) | 0;
        const cx = cur - cy * width;
        const dx = cx - sx;
        const dy = cy - sy;
        const d2 = dx * dx + dy * dy;
        if (d2 > maxRadius * maxRadius) continue;

        const o = cur * 4;
        const colorDiff =
          Math.abs(origRgba[o] - seedRgb[0]) +
          Math.abs(origRgba[o + 1] - seedRgb[1]) +
          Math.abs(origRgba[o + 2] - seedRgb[2]);
        if (colorDiff > 36) continue;

        const wVal = Math.exp(-d2 / sigmaDist2) * Math.exp(-(colorDiff * colorDiff) / (2 * 20 * 20));
        if (wVal > alpha[cur]) alpha[cur] = wVal;

        const neighbors = [cur - 1, cur + 1, cur - width, cur + width];
        for (const nb of neighbors) {
          if (nb >= 0 && nb < n && visitedStamp[nb] !== stamp && !edgeStop[nb]) {
            visitedStamp[nb] = stamp;
            queue[tail++] = nb;
          }
        }
      }
    }
  }

  // 5) Carve out smooth protective halos around Molmo 3 eye / mouth / cheek-blush / text points
  const preProtectAlpha = new Float32Array(alpha);
  const protFaceR = Math.max(12, Math.round(protectRadius));
  const protTextR = Math.max(14, Math.round(protFaceR * 0.45));

  for (const pt of protectPoints) {
    const px = Math.round(pt.x);
    const py = Math.round(pt.y);
    if (px < 0 || px >= width || py < 0 || py >= height) continue;

    // Heuristic: points on high-contrast dark glyphs over light background use tighter text radius
    const centerLuma = luma[py * width + px];
    const isLikelyGlyph = centerLuma < 85 && edgeStop[py * width + px] === 1;
    const r = isLikelyGlyph ? protTextR : protFaceR;
    const sig2 = 2 * (r * 0.56) * (r * 0.56);

    const x0 = Math.max(0, px - r);
    const x1 = Math.min(width - 1, px + r);
    const y0 = Math.max(0, py - r);
    const y1 = Math.min(height - 1, py + r);
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const d2 = (x - px) * (x - px) + (y - py) * (y - py);
        if (d2 <= r * r) {
          const atten = Math.max(0, 1 - Math.exp(-d2 / sig2));
          alpha[y * width + x] *= atten;
        }
      }
    }
  }

  // 6) Blend gentle + strong buffers and render diagnostic mask overlay
  const hybridCleanedRgba = new Uint8ClampedArray(n * 4);
  const maskOverlayRgba = new Uint8ClampedArray(n * 4);
  let boostedCount = 0;

  for (let i = 0; i < n; i++) {
    const a = alpha[i];
    const protShield = Math.max(0, preProtectAlpha[i] - a);
    if (a > 0.15) boostedCount++;

    const o = i * 4;
    hybridCleanedRgba[o] = Math.round(gentleRgba[o] * (1 - a) + strongRgba[o] * a);
    hybridCleanedRgba[o + 1] = Math.round(gentleRgba[o + 1] * (1 - a) + strongRgba[o + 1] * a);
    hybridCleanedRgba[o + 2] = Math.round(gentleRgba[o + 2] * (1 - a) + strongRgba[o + 2] * a);
    hybridCleanedRgba[o + 3] = origRgba[o + 3];

    // Overlay: Magenta = Deep-cleaned region, Emerald green = Protected eye/blush/text shield
    const baseR = origRgba[o] * 0.42;
    const baseG = origRgba[o + 1] * 0.42;
    const baseB = origRgba[o + 2] * 0.42;
    maskOverlayRgba[o] = Math.min(255, Math.round(baseR + 245 * a * 0.78));
    maskOverlayRgba[o + 1] = Math.min(255, Math.round(baseG + 235 * protShield * 0.9));
    maskOverlayRgba[o + 2] = Math.min(255, Math.round(baseB + 190 * a * 0.65 + 110 * protShield * 0.5));
    maskOverlayRgba[o + 3] = 255;
  }

  // Draw crisp lime markers at exact Molmo 3 protect points on the diagnostic overlay
  for (const pt of protectPoints) {
    const px = Math.round(pt.x);
    const py = Math.round(pt.y);
    for (let d = -5; d <= 5; d++) {
      for (const [mx, my] of [
        [px + d, py],
        [px, py + d],
      ]) {
        if (mx >= 0 && mx < width && my >= 0 && my < height) {
          const mo = (my * width + mx) * 4;
          maskOverlayRgba[mo] = 60;
          maskOverlayRgba[mo + 1] = 255;
          maskOverlayRgba[mo + 2] = 110;
        }
      }
    }
  }

  return {
    hybridCleanedRgba,
    maskOverlayRgba,
    boostedPct: Number(((boostedCount / Math.max(1, n)) * 100).toFixed(1)),
    segMaskCount: segMasks.length,
    protectPointCount: protectPoints.length,
  };
}
