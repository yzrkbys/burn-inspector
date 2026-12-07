import { Mp4VideoMuxer } from './mp4-muxer.mjs';

const H264_CODEC_CANDIDATES = [
  'avc1.640033', // High L5.1 (up to 4K)
  'avc1.64002a', // High L4.2
  'avc1.640028', // High L4.0
  'avc1.4d002a', // Main L4.2
  'avc1.42001f', // Baseline L3.1
];

/**
 * UI で選択された目標ビットレートから、固定量子化 (quantizer) モード用の QP 値を決定する。
 * ビットレート指定が効かない環境（Windows の Media Foundation 等）でだけ使う予備の方式。
 */
export function resolveQuantizerForBitrate(bitrate) {
  const bps = Number(bitrate) || 35_000_000;
  if (bps >= 45_000_000) return 10; // マスター品質 (50 Mbps 相当)
  if (bps >= 30_000_000) return 13; // スタジオ高品質 (35 Mbps 相当)
  return 16; // 高画質 (20 Mbps 相当)
}

/** 書き出す映像の色情報。BT.709 のリミテッドレンジ（16–235）。転送特性は従来の出力と同じ sRGB のまま。 */
export const EXPORT_COLOR_SPACE = Object.freeze({
  primaries: 'bt709',
  transfer: 'iec61966-2-1',
  matrix: 'bt709',
  fullRange: false,
});

/**
 * RGBA を BT.709 リミテッドレンジの I420（Y 16–235 / CbCr 16–240・色差は 2×2 平均）へ変換する。
 * RGB のままエンコーダへ渡すと、環境によってはフルレンジ（0–255）の YUV がタグなしで書き出され、
 * プレイヤーがリミテッドレンジとして伸ばして表示するため白飛び・黒つぶれする（Windows のブラウザ版）。
 * ここで変換を済ませておけば、エンコーダや ffmpeg の有無によらず同じ値が書き出される。
 * width / height は偶数であること。
 */
export function rgbaToI420Bt709Limited(rgba, width, height) {
  const ySize = width * height;
  const cW = width >> 1;
  const cH = height >> 1;
  const out = new Uint8Array(ySize + 2 * cW * cH);
  const uOff = ySize;
  const vOff = ySize + cW * cH;
  // Y' = 0.2126R + 0.7152G + 0.0722B を 16–235 へ、Cb/Cr を 128±112 へ
  const KY_R = (0.2126 * 219) / 255;
  const KY_G = (0.7152 * 219) / 255;
  const KY_B = (0.0722 * 219) / 255;
  const KU_R = (-0.2126 / 1.8556) * (224 / 255);
  const KU_G = (-0.7152 / 1.8556) * (224 / 255);
  const KU_B = (0.9278 / 1.8556) * (224 / 255);
  const KV_R = (0.7874 / 1.5748) * (224 / 255);
  const KV_G = (-0.7152 / 1.5748) * (224 / 255);
  const KV_B = (-0.0722 / 1.5748) * (224 / 255);

  for (let y = 0; y < height; y++) {
    let i = y * width * 4;
    let o = y * width;
    for (let x = 0; x < width; x++, i += 4, o++) {
      out[o] = 16 + KY_R * rgba[i] + KY_G * rgba[i + 1] + KY_B * rgba[i + 2] + 0.5;
    }
  }
  for (let cy = 0; cy < cH; cy++) {
    const row0 = cy * 2 * width * 4;
    const row1 = row0 + width * 4;
    for (let cx = 0; cx < cW; cx++) {
      const a = row0 + cx * 8;
      const b = row1 + cx * 8;
      const r = (rgba[a] + rgba[a + 4] + rgba[b] + rgba[b + 4]) * 0.25;
      const g = (rgba[a + 1] + rgba[a + 5] + rgba[b + 1] + rgba[b + 5]) * 0.25;
      const bl = (rgba[a + 2] + rgba[a + 6] + rgba[b + 2] + rgba[b + 6]) * 0.25;
      const c = cy * cW + cx;
      out[uOff + c] = 128 + KU_R * r + KU_G * g + KU_B * bl + 0.5;
      out[vOff + c] = 128 + KV_R * r + KV_G * g + KV_B * bl + 0.5;
    }
  }
  return out;
}

/** 書き出し冒頭でビットレート指定が効いているかを測る長さ（秒）。 */
export const BITRATE_PROBE_SECONDS = 2;
/** 実測が目標のこの割合を下回ったら「ビットレート指定が無視されている」とみなす。 */
export const BITRATE_UNDERSHOOT_RATIO = 0.4;

/**
 * 冒頭 `frames` コマを書き出した結果の実測ビットレートが、目標を大きく下回っているかを判定する。
 * Windows の Media Foundation H.264 などは指定を無視して約 5 Mbps に張り付く（50M 指定で目標の 1 割）。
 * macOS の VideoToolbox は指定どおり出る（720p・50M 指定で実測 40.9 Mbps＝目標の 8 割）。
 */
export function shouldFallbackToQuantizer({ encodedBytes, frames, fps, targetBitrate, ratio = BITRATE_UNDERSHOOT_RATIO }) {
  if (!(frames > 0) || !(fps > 0) || !(targetBitrate > 0)) return false;
  const actualBps = (encodedBytes * 8) / (frames / fps);
  return actualBps < targetBitrate * ratio;
}

async function firstSupportedConfig(configs) {
  for (const cfg of configs) {
    try {
      const res = await VideoEncoder.isConfigSupported(cfg);
      if (res.supported) return res.config || cfg;
    } catch {
      // 非対応の設定は飛ばす
    }
  }
  return null;
}

function assertEncodableSize(width, height) {
  if (typeof VideoEncoder === 'undefined') {
    throw new Error('このブラウザ環境は WebCodecs VideoEncoder に対応していません。');
  }
  const encW = width & ~1;
  const encH = height & ~1;
  if (encW < 16 || encH < 16) {
    throw new Error(`動画サイズ (${width}×${height}) が小さすぎます。`);
  }
  return { encW, encH };
}

/** 固定量子化（quantizer）モードの H.264 設定。使えない環境では null。 */
export async function selectQuantizerH264Config(width, height, fps) {
  const { encW, encH } = assertEncodableSize(width, height);
  return firstSupportedConfig(
    H264_CODEC_CANDIDATES.map((codec) => ({
      codec,
      width: encW,
      height: encH,
      framerate: fps,
      avc: { format: 'avc' },
      latencyMode: 'quality',
      bitrateMode: 'quantizer',
    }))
  );
}

/**
 * ビットレート指定の H.264 設定を優先して選ぶ。ビットレート指定の設定がひとつも通らない環境では
 * 固定量子化の設定を返す。実際に指定どおり出ているかは processEntireVideo が冒頭で測って切り替える。
 */
export async function selectSupportedH264Config(width, height, fps, bitrate) {
  const { encW, encH } = assertEncodableSize(width, height);

  // latencyMode: 'realtime' makes Chrome's hardware H.264 encoder (VideoToolbox on macOS) ignore the
  // requested bitrate and settle around 8 Mbps at 720p, which re-introduces macroblocks into the smooth
  // gradients we just cleaned. 'quality' honours the bitrate, so try it first and keep 'realtime' only
  // as a fallback for encoders that reject 'quality'. Frame order is still checked in processEntireVideo.
  const bitrateConfigs = [];
  for (const latencyMode of ['quality', 'realtime']) {
    for (const codec of H264_CODEC_CANDIDATES) {
      bitrateConfigs.push({
        codec,
        width: encW,
        height: encH,
        bitrate,
        framerate: fps,
        avc: { format: 'avc' },
        latencyMode,
      });
    }
  }
  const cfg = (await firstSupportedConfig(bitrateConfigs)) || (await selectQuantizerH264Config(width, height, fps));
  if (cfg) return cfg;
  throw new Error('利用可能な H.264 (avc1) エンコーダ設定が見つかりませんでした。');
}

export function waitForVideoMetadata(videoEl, timeoutMs = 8000) {
  if (videoEl.readyState >= 1 && videoEl.videoWidth > 0) {
    return Promise.resolve();
  }
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      cleanup();
      reject(new Error('動画メタデータの読み込みがタイムアウトしました'));
    }, timeoutMs);

    const onLoaded = () => {
      if (videoEl.videoWidth > 0) {
        cleanup();
        resolve();
      }
    };
    const onError = () => {
      cleanup();
      reject(new Error('この動画形式は標準デコーダで読み込めませんでした'));
    };
    const cleanup = () => {
      clearTimeout(timer);
      videoEl.removeEventListener('loadedmetadata', onLoaded);
      videoEl.removeEventListener('loadeddata', onLoaded);
      videoEl.removeEventListener('canplay', onLoaded);
      videoEl.removeEventListener('error', onError);
    };

    videoEl.addEventListener('loadedmetadata', onLoaded);
    videoEl.addEventListener('loadeddata', onLoaded);
    videoEl.addEventListener('canplay', onLoaded);
    videoEl.addEventListener('error', onError, { once: true });
  });
}

export function seekVideoToTime(videoEl, targetTimeSec, timeoutMs = 5000) {
  return new Promise((resolve, reject) => {
    const dur = Number.isFinite(videoEl.duration) && videoEl.duration > 0 ? videoEl.duration : 3600;
    const clamped = Math.max(0, Math.min(Math.max(0, dur - 0.001), targetTimeSec));
    if (Math.abs(videoEl.currentTime - clamped) < 1e-4 && videoEl.readyState >= 2) {
      resolve();
      return;
    }

    const timer = setTimeout(() => {
      cleanup();
      if (videoEl.readyState >= 2) {
        resolve();
      } else {
        reject(new Error('動画フレームのシークがタイムアウトしました'));
      }
    }, timeoutMs);

    const finishIfReady = () => {
      if (videoEl.readyState >= 2) {
        cleanup();
        resolve();
      } else {
        videoEl.addEventListener(
          'loadeddata',
          () => {
            cleanup();
            resolve();
          },
          { once: true }
        );
      }
    };
    const onError = () => {
      cleanup();
      reject(new Error('動画フレームのシーク中にエラーが発生しました'));
    };
    const cleanup = () => {
      clearTimeout(timer);
      videoEl.removeEventListener('seeked', finishIfReady);
      videoEl.removeEventListener('error', onError);
    };

    videoEl.addEventListener('seeked', finishIfReady, { once: true });
    videoEl.addEventListener('error', onError, { once: true });
    videoEl.currentTime = clamped;
  });
}

/**
 * Deterministically decodes every frame of `videoBlobUrl`, cleanses each frame via `cleanFrameFn`,
 * encodes with WebCodecs H.264, and muxes into an ISO-BMFF MP4 Blob.
 */
export async function processEntireVideo({
  videoUrl,
  fps,
  bitrate = 28_000_000,
  cleanFrameFn,
  onProgress,
  onEncodeMode,
  signal,
}) {
  const batchVideo = document.createElement('video');
  batchVideo.muted = true;
  batchVideo.playsInline = true;
  batchVideo.preload = 'auto';
  batchVideo.hidden = true;
  document.body.appendChild(batchVideo);
  batchVideo.src = videoUrl;
  batchVideo.load();

  try {
    await waitForVideoMetadata(batchVideo);
  } catch (err) {
    batchVideo.remove();
    throw err;
  }

  const srcW = batchVideo.videoWidth;
  const srcH = batchVideo.videoHeight;
  const encW = srcW & ~1;
  const encH = srcH & ~1;
  const duration = batchVideo.duration;
  const totalFrames = Math.max(1, Math.round(duration * fps));

  const firstConfig = await selectSupportedH264Config(encW, encH, fps, bitrate);
  // ビットレート指定で始め、冒頭の実測が目標を大きく下回ったら固定量子化でやり直す。
  const quantizerConfig =
    firstConfig.bitrateMode === 'quantizer' ? firstConfig : await selectQuantizerH264Config(encW, encH, fps);
  const probeFrames = Math.min(totalFrames, Math.max(1, Math.round(fps * BITRATE_PROBE_SECONDS)));

  const startPass = (config) => {
    const mode = config.bitrateMode === 'quantizer' ? 'quantizer' : 'bitrate';
    const pass = {
      mode,
      quantizer: mode === 'quantizer' ? resolveQuantizerForBitrate(bitrate) : null,
      muxer: new Mp4VideoMuxer({ width: encW, height: encH, fps, colorSpace: EXPORT_COLOR_SPACE }),
      encodedBytes: 0,
      error: null,
      encoder: null,
    };
    let lastChunkTimestamp = -Infinity;
    pass.encoder = new VideoEncoder({
      output: (chunk, meta) => {
        // The muxer writes PTS === DTS, so it needs chunks in presentation order (no B-frame reordering).
        if (chunk.timestamp < lastChunkTimestamp) {
          pass.error ??= new Error('エンコーダがフレームを並べ替えて出力しました（Bフレーム）。この環境では MP4 を正しく書き出せません。');
          return;
        }
        lastChunkTimestamp = chunk.timestamp;
        pass.encodedBytes += chunk.byteLength;
        pass.muxer.addEncodedChunk(chunk, meta);
      },
      error: (err) => {
        pass.error = err;
      },
    });
    pass.encoder.configure(config);
    onEncodeMode?.({ mode, quantizer: pass.quantizer });
    return pass;
  };

  let pass = startPass(firstConfig);
  let probed = pass.mode === 'quantizer' || !quantizerConfig;

  const captureCanvas = document.createElement('canvas');
  captureCanvas.width = encW;
  captureCanvas.height = encH;
  const captureCtx = captureCanvas.getContext('2d', { willReadFrequently: true });


  const keyInterval = Math.max(1, Math.round(fps));
  const frameDurationUs = Math.round(1_000_000 / fps);
  const tStart = performance.now();

  try {
    for (let f = 0; f < totalFrames; f++) {
      if (signal?.aborted) {
        throw new DOMException('Aborted', 'AbortError');
      }
      if (pass.error) throw pass.error;

      // Sample safely inside frame f's presentation interval [f/fps, (f+1)/fps)
      const sampleTime = (f + 0.35) / fps;
      await seekVideoToTime(batchVideo, sampleTime);

      captureCtx.drawImage(batchVideo, 0, 0, encW, encH);
      const frameData = captureCtx.getImageData(0, 0, encW, encH);
      const cleanedRgba = await cleanFrameFn(new Uint8ClampedArray(frameData.data), encW, encH);


      // Respect encoder backpressure so large videos never exhaust GPU memory
      while (pass.encoder.encodeQueueSize > 6) {
        await new Promise((r) => setTimeout(r, 8));
      }

      const timestampUs = Math.round((f * 1_000_000) / fps);
      // RGB のキャンバスではなく、こちらで変換済みのリミテッドレンジ I420 を渡す（色の範囲を環境任せにしない）
      const vf = new VideoFrame(rgbaToI420Bt709Limited(cleanedRgba, encW, encH), {
        format: 'I420',
        codedWidth: encW,
        codedHeight: encH,
        timestamp: timestampUs,
        duration: frameDurationUs,
        colorSpace: EXPORT_COLOR_SPACE,
      });
      try {
        const encodeOpts = { keyFrame: f % keyInterval === 0 };
        if (pass.quantizer !== null) {
          encodeOpts.avc = { quantizer: pass.quantizer };
        }
        pass.encoder.encode(vf, encodeOpts);
      } finally {
        vf.close();
      }

      if (!probed && f + 1 === probeFrames) {
        probed = true;
        await pass.encoder.flush();
        if (pass.error) throw pass.error;
        if (
          shouldFallbackToQuantizer({ encodedBytes: pass.encodedBytes, frames: probeFrames, fps, targetBitrate: bitrate })
        ) {
          // ビットレート指定が無視されている（Windows の Media Foundation 等）。固定量子化で頭からやり直す。
          pass.encoder.close();
          pass = startPass(quantizerConfig);
          f = -1;
          continue;
        }
      }

      if (onProgress) {
        const elapsedSec = (performance.now() - tStart) / 1000;
        const done = f + 1;
        const etaSec = done > 1 ? ((totalFrames - done) * elapsedSec) / done : null;
        onProgress({
          frameIndex: f,
          doneFrames: done,
          totalFrames,
          elapsedSec,
          etaSec,
          previewRgba: cleanedRgba,
          origRgba: frameData.data,
          width: encW,
          height: encH,
        });
      }
    }

    await pass.encoder.flush();
    if (pass.error) throw pass.error;
    pass.encoder.close();

    const parts = pass.muxer.finalize();
    return new Blob(parts, { type: 'video/mp4' });
  } catch (err) {
    try {
      if (pass.encoder.state !== 'closed') pass.encoder.close();
    } catch {
      // Ignore close error on abort
    }
    throw err;
  } finally {
    batchVideo.removeAttribute('src');
    batchVideo.load();
    batchVideo.remove();
  }
}
