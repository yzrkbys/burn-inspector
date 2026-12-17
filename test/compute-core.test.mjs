import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import {
  renderZeroFilterLevels,
  samplePatchMedianRgb,
  flattenConnectedBackground,
  computeBurnMetrics,
  computeDetailRetention,
  computeStructureProtectionMap,
  estimateDonohoNoiseSigma,
  runBilateralCpu,
  STYLE_MODES,
} from '../public/compute-core.mjs';
import { Mp4VideoMuxer, concatBytes } from '../public/mp4-muxer.mjs';
import {
  resolveQuantizerForBitrate,
  shouldFallbackToQuantizer,
  rgbaToI420Bt709Limited,
} from '../public/video-processor.mjs';
import { normalizeVideoBufferForBrowser, remuxOriginalAudioBuffers } from '../media-helpers.mjs';
import {
  compareSemver,
  checkOllamaMolmoStatus,
  decodeCocoRleMask,
  encodeCocoRleMask,
  parseMolmoGroundingJson,
  synthesizeMolmoHybridClean,
} from '../public/molmo3-client.mjs';

test('removes horizontal chromatic stripes while strictly preserving sharp black line art', () => {
  const width = 96;
  const height = 96;
  const src = new Uint8ClampedArray(width * height * 4);

  // Fill with skin tone [239, 189, 166] + subtle horizontal R/G anti-phase stripe (±2 levels, period 18px)
  // Plus a sharp 2px black anime line at x = 48..49
  for (let y = 0; y < height; y++) {
    const wave = Math.sin((2 * Math.PI * y) / 18) * 2.0;
    for (let x = 0; x < width; x++) {
      const o = (y * width + x) * 4;
      if (x === 48 || x === 49) {
        src[o] = 20;
        src[o + 1] = 18;
        src[o + 2] = 24;
      } else {
        src[o] = Math.round(239 + wave);
        src[o + 1] = Math.round(189 - wave);
        src[o + 2] = Math.round(166 - wave * 0.5);
      }
      src[o + 3] = 255;
    }
  }

  const res = runBilateralCpu(src, width, height, {
    radius: 28,
    stride: 3,
    lumaSigma: 5.5,
    chromaSigma: 5.5,
    dither: false,
  });

  // 1) Horizontal stripe metric must drop dramatically (>75% reduction)
  assert.ok(res.beforeMetrics.stripeScore > 1.5, `expected high before stripe score, got ${res.beforeMetrics.stripeScore}`);
  assert.ok(
    res.afterMetrics.stripeScore < res.beforeMetrics.stripeScore * 0.25,
    `expected >75% stripe reduction: ${res.beforeMetrics.stripeScore} -> ${res.afterMetrics.stripeScore}`
  );

  // 2) Sharp black line at x=48 must remain untouched
  const lineIdx = (48 * width + 48) * 4;
  assert.equal(res.cleanedRgba[lineIdx], 20);
  assert.equal(res.cleanedRgba[lineIdx + 1], 18);
  assert.equal(res.cleanedRgba[lineIdx + 2], 24);
});

test('flattenConnectedBackground eliminates border-connected background seam without altering interior subject', () => {
  const width = 40;
  const height = 40;
  const src = new Uint8ClampedArray(width * height * 4);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const o = (y * width + x) * 4;
      // Seam band at x = 10..15 shifted by +8 in Blue
      if (x >= 20 && x <= 30 && y >= 10 && y <= 30) {
        // Enclosed character region (dark skirt)
        src[o] = 35;
        src[o + 1] = 36;
        src[o + 2] = 48;
      } else if (x >= 10 && x <= 15) {
        src[o] = 189;
        src[o + 1] = 190;
        src[o + 2] = 199;
      } else {
        src[o] = 191;
        src[o + 1] = 186;
        src[o + 2] = 188;
      }
      src[o + 3] = 255;
    }
  }

  const flat = flattenConnectedBackground(src, width, height, 15);
  const seamIdx = (20 * width + 12) * 4;
  const bgIdx = (20 * width + 4) * 4;
  assert.equal(flat[seamIdx + 2], flat[bgIdx + 2]);

  // Subject pixel untouched
  const subjIdx = (20 * width + 25) * 4;
  assert.equal(flat[subjIdx], 35);
});

test('renderZeroFilterLevels amplifies subtle RGB deviations around reference color', () => {
  const src = new Uint8ClampedArray([240, 188, 166, 255, 238, 190, 166, 255]);
  const med = samplePatchMedianRgb(src, 2, 1, 0, 0, 1);
  assert.equal(med.length, 3);
  const out = renderZeroFilterLevels(src, 2, 1, [239, 189, 166], 15);
  assert.equal(out[0], 128 + 15); // +1 * 15
  assert.equal(out[1], 128 - 15); // -1 * 15
});

test('multi-pass cleanOnly mode cleans stubborn stripes further than a single pass', () => {
  const width = 64;
  const height = 64;
  const src = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    const wave = Math.sin((2 * Math.PI * y) / 16) * 4.5;
    for (let x = 0; x < width; x++) {
      const o = (y * width + x) * 4;
      src[o] = Math.round(220 + wave);
      src[o + 1] = Math.round(215 - wave);
      src[o + 2] = 218;
      src[o + 3] = 255;
    }
  }
  const pass1 = runBilateralCpu(src, width, height, {
    radius: 24,
    stride: 4,
    chromaSigma: 5.5,
    dither: false,
    passes: 1,
    cleanOnly: true,
  });
  const pass2 = runBilateralCpu(src, width, height, {
    radius: 24,
    stride: 4,
    chromaSigma: 5.5,
    dither: false,
    passes: 2,
    cleanOnly: true,
  });
  const m1 = computeBurnMetrics(pass1.cleanedRgba, width, height);
  const m2 = computeBurnMetrics(pass2.cleanedRgba, width, height);
  assert.ok(m2.stripeScore <= m1.stripeScore, `pass2 (${m2.stripeScore}) should improve on pass1 (${m1.stripeScore})`);
});

test('Mp4VideoMuxer produces a spec-compliant H.264 MP4 container readable by ffprobe', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'burn-mp4-test-'));
  const refMp4 = path.join(tmpDir, 'ref.mp4');
  const remuxMp4 = path.join(tmpDir, 'remux.mp4');

  // Create a tiny 12-frame 64x64 baseline H.264 MP4 with no B-frames via ffmpeg, extract its avcC + sample payloads, and re-mux via Mp4VideoMuxer
  execFileSync('ffmpeg', [
    '-y',
    '-f', 'lavfi',
    '-i', 'color=c=0xeeaa99:s=64x64:r=24:d=0.5',
    '-c:v', 'libx264',
    '-bf', '0',
    '-pix_fmt', 'yuv420p',
    refMp4,
  ], { stdio: 'ignore' });

  const refBuf = fs.readFileSync(refMp4);
  // Locate avcC box inside ref.mp4
  const avcCIdx = refBuf.indexOf(Buffer.from('avcC'));
  assert.ok(avcCIdx >= 4, 'avcC box found');
  const avcCLen = refBuf.readUInt32BE(avcCIdx - 4);
  const avcCPayload = refBuf.subarray(avcCIdx + 4, avcCIdx - 4 + avcCLen);

  // Locate mdat payload for single-sample check via ffprobe packet offsets/sizes
  const pktJson = JSON.parse(
    execFileSync('ffprobe', [
      '-v', 'quiet',
      '-select_streams', 'v:0',
      '-show_packets',
      '-print_format', 'json',
      refMp4,
    ], { encoding: 'utf8' })
  );

  const muxer = new Mp4VideoMuxer({ width: 64, height: 64, fps: 24 });
  for (const pkt of pktJson.packets) {
    const pos = Number(pkt.pos);
    const size = Number(pkt.size);
    const isKey = pkt.flags?.includes('K');
    muxer.addRawSample(refBuf.subarray(pos, pos + size), isKey, avcCPayload);
  }

  const outBytes = concatBytes(muxer.finalize());
  fs.writeFileSync(remuxMp4, outBytes);

  // Validate with ffmpeg decode (-v error) and ffprobe metadata check
  execFileSync('ffmpeg', ['-v', 'error', '-i', remuxMp4, '-f', 'null', '-']);
  const probe = JSON.parse(
    execFileSync('ffprobe', [
      '-v', 'quiet',
      '-show_streams',
      '-print_format', 'json',
      remuxMp4,
    ], { encoding: 'utf8' })
  );

  assert.equal(probe.streams[0].codec_name, 'h264');
  assert.equal(probe.streams[0].width, 64);
  assert.equal(probe.streams[0].height, 64);
  assert.equal(Number(probe.streams[0].nb_frames), 12);

  fs.rmSync(tmpDir, { recursive: true, force: true });
});

test('normalizeVideoBufferForBrowser transcodes 10-bit ProRes .mov into browser-compatible yuv420p H.264 MP4', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'burn-prores-test-'));
  const proresMov = path.join(tmpDir, 'sample.mov');
  const normMp4 = path.join(tmpDir, 'norm.mp4');

  execFileSync('ffmpeg', [
    '-y',
    '-f', 'lavfi',
    '-i', 'color=c=0xe6d6cf:s=66x50:r=24:d=0.25',
    '-c:v', 'prores_ks',
    '-profile:v', '2',
    proresMov,
  ], { stdio: 'ignore' });

  const movBytes = fs.readFileSync(proresMov);
  const mp4Bytes = await normalizeVideoBufferForBrowser(movBytes);
  assert.ok(mp4Bytes && mp4Bytes.byteLength > 0, 'normalized MP4 bytes returned');
  fs.writeFileSync(normMp4, mp4Bytes);

  const probe = JSON.parse(
    execFileSync('ffprobe', [
      '-v', 'quiet',
      '-show_streams',
      '-print_format', 'json',
      normMp4,
    ], { encoding: 'utf8' })
  );
  assert.equal(probe.streams[0].codec_name, 'h264');
  assert.equal(probe.streams[0].pix_fmt, 'yuv420p');
  assert.equal(probe.streams[0].width, 66);
  assert.equal(probe.streams[0].height, 50);

  fs.rmSync(tmpDir, { recursive: true, force: true });
});

test('COCO RLE encoder/decoder and Molmo 3 grounding parser preserve exact pixel masks and coordinates', () => {
  const w = 37;
  const h = 23;
  const origMask = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if ((x >= 4 && x <= 15 && y >= 3 && y <= 18) || (x - 28) * (x - 28) + (y - 11) * (y - 11) <= 25) {
        origMask[y * w + x] = 255;
      }
    }
  }
  const rle = encodeCocoRleMask(origMask, w, h);
  const decoded = decodeCocoRleMask(rle);
  assert.deepEqual(decoded, origMask);

  const docJson = JSON.stringify({
    text: '<seg id="1">shirt</seg><points id="2">eyes</points>',
    type: 'text',
    multi_modal: [
      { type: 'segmentation', label: 'shirt', masks: [rle] },
      { type: 'points', label: 'eyes', coordinates: [{ mm_ix: 0, x: 28.5, y: 11.2, x_norm: 0.77, y_norm: 0.48 }] },
    ],
  });
  const parsed = parseMolmoGroundingJson(docJson);
  assert.equal(parsed.masks.length, 1);
  assert.deepEqual(parsed.masks[0], origMask);
  assert.equal(parsed.points.length, 1);
  assert.equal(parsed.points[0].x, 28.5);
});

test('synthesizeMolmoHybridClean applies strong cleanup in segmented regions while shielding protected points', async () => {
  assert.equal(compareSemver('0.40.19', '0.40.20'), -1);
  assert.equal(compareSemver('0.40.20', '0.40.20'), 0);
  assert.equal(compareSemver('0.41.0', '0.40.20'), 1);

  const mockOldStatus = await checkOllamaMolmoStatus('http://127.0.0.1:11434', async (url) => ({
    ok: true,
    json: async () => (url.endsWith('/version') ? { version: '0.40.19' } : { models: [] }),
  }));
  assert.equal(mockOldStatus.online, true);
  assert.equal(mockOldStatus.versionSupported, false);

  const mockReadyStatus = await checkOllamaMolmoStatus('http://127.0.0.1:11434', async (url) => ({
    ok: true,
    json: async () => (url.endsWith('/version') ? { version: '0.40.20' } : { models: [{ name: 'molmo3:4b' }] }),
  }));
  assert.equal(mockReadyStatus.versionSupported, true);
  assert.equal(mockReadyStatus.recommendedModel, 'molmo3:4b');

  const w = 80;
  const h = 80;
  const n = w * h;
  const orig = new Uint8ClampedArray(n * 4);
  const gentle = new Uint8ClampedArray(n * 4);
  const strong = new Uint8ClampedArray(n * 4);
  const segMask = new Uint8Array(n);

  for (let i = 0; i < n; i++) {
    const o = i * 4;
    orig[o] = 220; orig[o + 1] = 210; orig[o + 2] = 205; orig[o + 3] = 255;
    gentle[o] = 220; gentle[o + 1] = 200; gentle[o + 2] = 200; gentle[o + 3] = 255;
    strong[o] = 180; strong[o + 1] = 180; strong[o + 2] = 180; strong[o + 3] = 255;
    segMask[i] = 255;
  }

  const out = synthesizeMolmoHybridClean({
    origRgba: orig,
    gentleRgba: gentle,
    strongRgba: strong,
    width: w,
    height: h,
    segMasks: [segMask],
    protectPoints: [{ x: 20, y: 20 }],
    includeOuterBg: false,
    protectRadius: 16,
  });

  // Protected center (20, 20) keeps gentle pixel value (220), far away segmented pixel (65, 65) gets strong (180)
  const protIdx = (20 * w + 20) * 4;
  const boostIdx = (65 * w + 65) * 4;
  assert.equal(out.hybridCleanedRgba[protIdx], 220);
  assert.equal(out.hybridCleanedRgba[boostIdx], 180);
});

test('Mp4VideoMuxer writes nclx colr box when colorSpace metadata is provided', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'burn-mp4-colr-test-'));
  const refMp4 = path.join(tmpDir, 'ref.mp4');
  const outMp4 = path.join(tmpDir, 'colr.mp4');

  try {
    execFileSync('ffmpeg', [
      '-y',
      '-f', 'lavfi',
      '-i', 'color=c=0xeeaa99:s=64x64:r=24:d=0.25',
      '-c:v', 'libx264',
      '-bf', '0',
      '-pix_fmt', 'yuv420p',
      refMp4,
    ], { stdio: 'ignore' });

    const refBuf = fs.readFileSync(refMp4);
    const avcCIdx = refBuf.indexOf(Buffer.from('avcC'));
    assert.ok(avcCIdx >= 4, 'avcC box found');
    const avcCLen = refBuf.readUInt32BE(avcCIdx - 4);
    const avcCPayload = refBuf.subarray(avcCIdx + 4, avcCIdx - 4 + avcCLen);

    const pktJson = JSON.parse(
      execFileSync('ffprobe', [
        '-v', 'quiet',
        '-select_streams', 'v:0',
        '-show_packets',
        '-print_format', 'json',
        refMp4,
      ], { encoding: 'utf8' })
    );

    const muxer = new Mp4VideoMuxer({
      width: 64,
      height: 64,
      fps: 24,
      colorSpace: {
        primaries: 'bt709',
        transfer: 'iec61966-2-1',
        matrix: 'bt709',
        fullRange: true,
      },
    });
    for (const pkt of pktJson.packets) {
      const pos = Number(pkt.pos);
      const size = Number(pkt.size);
      const isKey = pkt.flags?.includes('K');
      muxer.addRawSample(refBuf.subarray(pos, pos + size), isKey, avcCPayload);
    }

    fs.writeFileSync(outMp4, concatBytes(muxer.finalize()));

    const probe = JSON.parse(
      execFileSync('ffprobe', [
        '-v', 'quiet',
        '-select_streams', 'v:0',
        '-show_entries', 'stream=color_range,color_space,color_transfer,color_primaries',
        '-print_format', 'json',
        outMp4,
      ], { encoding: 'utf8' })
    );
    const s = probe.streams[0];
    assert.equal(s.color_range, 'pc');
    assert.equal(s.color_space, 'bt709');
    assert.equal(s.color_transfer, 'iec61966-2-1');
    assert.equal(s.color_primaries, 'bt709');

    // fullRange が未確定（null）の場合は colr ボックスを出力しない
    const muxerNoRange = new Mp4VideoMuxer({
      width: 64,
      height: 64,
      fps: 24,
      colorSpace: {
        primaries: 'bt709',
        transfer: 'bt709',
        matrix: 'bt709',
        fullRange: null,
      },
    });
    for (const pkt of pktJson.packets) {
      const pos = Number(pkt.pos);
      const size = Number(pkt.size);
      const isKey = pkt.flags?.includes('K');
      muxerNoRange.addRawSample(refBuf.subarray(pos, pos + size), isKey, avcCPayload);
    }
    const noRangeBytes = concatBytes(muxerNoRange.finalize());
    assert.equal(Buffer.from(noRangeBytes).indexOf(Buffer.from('colr')), -1);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('remuxOriginalAudioBuffers normalizes full-range video to standard TV-range bt709', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'burn-tv-norm-test-'));
  const untaggedMp4 = path.join(tmpDir, 'untagged.mp4');
  const origMp4 = path.join(tmpDir, 'orig_tv.mp4');
  const fixedMp4 = path.join(tmpDir, 'fixed.mp4');

  try {
    // 輝度 0 と 255 を含むフルレンジ画素値のままカラータグ未設定（unknown）の H.264 MP4 を生成
    execFileSync('ffmpeg', [
      '-y',
      '-f', 'lavfi',
      '-i', "color=c=black:s=64x64:r=24:d=0.25,geq=lum='if(lt(Y,32),0,255)':cb=128:cr=128",
      '-c:v', 'libx264',
      '-bf', '0',
      '-pix_fmt', 'yuv420p',
      untaggedMp4,
    ], { stdio: 'ignore' });

    // 元動画は音声なし・TVレンジ bt709 として用意
    execFileSync('ffmpeg', [
      '-y',
      '-f', 'lavfi',
      '-i', 'color=c=0x808080:s=64x64:r=24:d=0.25',
      '-c:v', 'libx264',
      '-pix_fmt', 'yuv420p',
      '-color_range', 'tv',
      '-colorspace', 'bt709',
      '-color_trc', 'bt709',
      '-color_primaries', 'bt709',
      origMp4,
    ], { stdio: 'ignore' });

    const fixedBuf = await remuxOriginalAudioBuffers(
      fs.readFileSync(untaggedMp4),
      fs.readFileSync(origMp4)
    );
    assert.ok(fixedBuf && fixedBuf.byteLength > 0, 'TV-normalized MP4 returned');
    fs.writeFileSync(fixedMp4, fixedBuf);

    execFileSync('ffmpeg', ['-v', 'error', '-i', fixedMp4, '-f', 'null', '-']);
    const probe = JSON.parse(
      execFileSync('ffprobe', [
        '-v', 'quiet',
        '-select_streams', 'v:0',
        '-show_entries', 'stream=pix_fmt,color_range,color_space,color_transfer,color_primaries',
        '-print_format', 'json',
        fixedMp4,
      ], { encoding: 'utf8' })
    );
    const s = probe.streams[0];
    assert.equal(s.pix_fmt, 'yuv420p');
    assert.equal(s.color_range, 'tv');
    assert.equal(s.color_space, 'bt709');
    assert.equal(s.color_transfer, 'bt709');
    assert.equal(s.color_primaries, 'bt709');

    // 実輝度が 0–255 から 16–235（TVレンジ）へ正しく変換されていることを確認
    const escapedFixed = fixedMp4.replace(/\\/g, '/').replace(/:/g, '\\:').replace(/'/g, "\\'");
    const stats = JSON.parse(
      execFileSync('ffprobe', [
        '-v', 'quiet',
        '-f', 'lavfi',
        '-i', `movie='${escapedFixed}',signalstats`,
        '-show_entries', 'frame_tags=lavfi.signalstats.YMIN,lavfi.signalstats.YMAX',
        '-read_intervals', '%+#1',
        '-print_format', 'json',
      ], { encoding: 'utf8' })
    );
    const tags = stats.frames[0].tags;
    const ymin = Number(tags['lavfi.signalstats.YMIN']);
    const ymax = Number(tags['lavfi.signalstats.YMAX']);
    assert.ok(ymin >= 14 && ymin <= 18, `expected TV YMIN ~16, got ${ymin}`);
    assert.ok(ymax >= 233 && ymax <= 238, `expected TV YMAX ~235, got ${ymax}`);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('remuxOriginalAudioBuffers leaves already-tagged TV-range audio-less video untouched', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'burn-tv-untouched-test-'));
  const tvMp4 = path.join(tmpDir, 'tv.mp4');

  try {
    execFileSync('ffmpeg', [
      '-y',
      '-f', 'lavfi',
      '-i', 'color=c=0x808080:s=64x64:r=24:d=0.25',
      '-c:v', 'libx264',
      '-pix_fmt', 'yuv420p',
      '-bsf:v', 'h264_metadata=video_full_range_flag=0:colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1',
      '-color_range', 'tv',
      '-colorspace', 'bt709',
      '-color_trc', 'bt709',
      '-color_primaries', 'bt709',
      tvMp4,
    ], { stdio: 'ignore' });

    const buf = fs.readFileSync(tvMp4);
    const res = await remuxOriginalAudioBuffers(buf, buf);
    assert.equal(res, null);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('resolveQuantizerForBitrate maps target bitrates to low-QP quantizer presets', () => {
  assert.equal(resolveQuantizerForBitrate(50_000_000), 10);
  assert.equal(resolveQuantizerForBitrate(35_000_000), 13);
  assert.equal(resolveQuantizerForBitrate(20_000_000), 16);
});

test('shouldFallbackToQuantizer switches only when the encoder ignores the requested bitrate', () => {
  const bytesFor = (mbps, seconds) => (mbps * 1_000_000 * seconds) / 8;
  // Windows Media Foundation: 50M requested, ~5 Mbps measured over the 2 s probe
  assert.equal(shouldFallbackToQuantizer({ encodedBytes: bytesFor(5, 2), frames: 48, fps: 24, targetBitrate: 50_000_000 }), true);
  assert.equal(shouldFallbackToQuantizer({ encodedBytes: bytesFor(5, 2), frames: 48, fps: 24, targetBitrate: 20_000_000 }), true);
  // macOS VideoToolbox: 720p measured 40.9 / 33.7 / 18.7 Mbps for 50 / 35 / 20M
  assert.equal(shouldFallbackToQuantizer({ encodedBytes: bytesFor(40.9, 2), frames: 48, fps: 24, targetBitrate: 50_000_000 }), false);
  assert.equal(shouldFallbackToQuantizer({ encodedBytes: bytesFor(33.7, 2), frames: 48, fps: 24, targetBitrate: 35_000_000 }), false);
  assert.equal(shouldFallbackToQuantizer({ encodedBytes: bytesFor(18.7, 2), frames: 48, fps: 24, targetBitrate: 20_000_000 }), false);
  // degenerate input never triggers a restart
  assert.equal(shouldFallbackToQuantizer({ encodedBytes: 0, frames: 0, fps: 24, targetBitrate: 50_000_000 }), false);
  assert.equal(shouldFallbackToQuantizer({ encodedBytes: 0, frames: 48, fps: 0, targetBitrate: 50_000_000 }), false);
});

test('rgbaToI420Bt709Limited maps RGB to BT.709 limited-range I420', () => {
  const solid = (r, g, b) => {
    const px = new Uint8ClampedArray(4 * 4 * 4);
    for (let i = 0; i < 16; i++) px.set([r, g, b, 255], i * 4);
    const yuv = rgbaToI420Bt709Limited(px, 4, 4);
    assert.equal(yuv.length, 16 + 4 + 4);
    return [yuv[0], yuv[16], yuv[20]];
  };
  assert.deepEqual(solid(255, 255, 255), [235, 128, 128]); // white stays at 235, not 255
  assert.deepEqual(solid(0, 0, 0), [16, 128, 128]); // black stays at 16, not 0
  assert.deepEqual(solid(128, 128, 128), [126, 128, 128]);
  assert.deepEqual(solid(255, 0, 0), [63, 102, 240]);
  assert.deepEqual(solid(0, 0, 255), [32, 240, 118]);

  // chroma is the 2x2 average: left half red, right half blue
  const px = new Uint8ClampedArray(4 * 2 * 4);
  for (let y = 0; y < 2; y++) for (let x = 0; x < 4; x++) px.set(x < 2 ? [255, 0, 0, 255] : [0, 0, 255, 255], (y * 4 + x) * 4);
  const yuv = rgbaToI420Bt709Limited(px, 4, 2);
  assert.deepEqual([...yuv.slice(8)], [102, 240, 240, 118]);
});

test('structure-guided hybrid mode cleans BOTH ink-enclosed and lineless open cel (1D stripes + 2D color bleed) at full cel strength while preserving faint lineless clouds and paper grain', () => {
  const w = 180;
  const h = 140;
  const gt = new Uint8ClampedArray(w * h * 4);
  const burned = new Uint8ClampedArray(w * h * 4);
  // 0 = faint lineless sky clouds, 1 = ink-enclosed cel, 2 = lineless open cel + shadow step, 3 = paper grain/foliage, 9 = ink line
  const zone = new Uint8Array(w * h);
  const Y = new Float32Array(w * h);
  const Cb = new Float32Array(w * h);
  const Cr = new Float32Array(w * h);

  for (let y = 0; y < h; y++) {
    const stripe = Math.sin((2 * Math.PI * y) / 13) * 2.8;
    const lumaBand = Math.sin((2 * Math.PI * y) / 17) * 1.1;
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      const o = idx * 4;
      // 2D isotropic mottled color bleed (`色滲み`)
      const blotch = Math.sin(x * 0.22 + 0.7) * Math.cos(y * 0.24 - 0.3) * 3.2;

      if (x < 60 && y > 70) {
        const shadow = x > 32 ? -22 : 0;
        gt.set([235 + shadow, 228 + shadow, 234 + shadow, 255], o);
        zone[idx] = 2;
      } else if (Math.hypot(x - 130, y - 95) < 26) {
        if (Math.abs(Math.hypot(x - 130, y - 95) - 25) < 1.3) {
          gt.set([25, 22, 28, 255], o);
          zone[idx] = 9;
        } else {
          gt.set([238, 192, 172, 255], o);
          zone[idx] = 1;
        }
      } else if (y < 68) {
        const cloud = Math.pow(Math.max(0, Math.sin(x * 0.095) * Math.cos(y * 0.11)), 1.25);
        const sky = 182 - y * 0.15;
        gt.set([Math.round(sky - 18 + cloud * 22), Math.round(sky - 2 + cloud * 14), Math.round(sky + 22 + cloud * 3), 255], o);
        zone[idx] = 0;
      } else {
        const grain = (Math.sin(x * 1.1 + y * 0.7) + Math.cos(x * 0.6 - y * 1.2)) * 2.1;
        gt.set([Math.round(142 + grain), Math.round(158 + grain * 1.05), Math.round(134 + grain * 0.9), 255], o);
        zone[idx] = 3;
      }

      const isLine = zone[idx] === 9;
      const bS = isLine ? 0 : stripe + blotch;
      const bL = isLine ? 0 : lumaBand;
      burned[o] = Math.round(Math.max(0, Math.min(255, gt[o] + bS + bL)));
      burned[o + 1] = Math.round(Math.max(0, Math.min(255, gt[o + 1] - bS * 0.85 + bL)));
      burned[o + 2] = Math.round(Math.max(0, Math.min(255, gt[o + 2] + bS * 0.35 + bL)));
      burned[o + 3] = 255;
      Y[idx] = 0.299 * burned[o] + 0.587 * burned[o + 1] + 0.114 * burned[o + 2];
      Cb[idx] = -0.168736 * burned[o] - 0.331264 * burned[o + 1] + 0.5 * burned[o + 2] + 128.0;
      Cr[idx] = 0.5 * burned[o] - 0.418688 * burned[o + 1] - 0.081312 * burned[o + 2] + 128.0;
    }
  }

  const keepMap = computeStructureProtectionMap(Y, w, h, 5.5, STYLE_MODES.HYBRID, 1.0, Cb, Cr);
  let enclosedKeep = 0, enclosedN = 0, openCelKeep = 0, openCelN = 0, grainKeep = 0, grainN = 0;
  for (let i = 0; i < w * h; i++) {
    if (zone[i] === 1) { enclosedKeep += keepMap[i]; enclosedN++; }
    else if (zone[i] === 2) { openCelKeep += keepMap[i]; openCelN++; }
    else if (zone[i] === 3) { grainKeep += keepMap[i]; grainN++; }
  }
  assert.ok(enclosedKeep / enclosedN < 0.05, `enclosed cel must receive full cel cleanup, got keep=${enclosedKeep / enclosedN}`);
  assert.ok(openCelKeep / openCelN < 0.05, `lineless open cel must also receive full cel cleanup, got keep=${openCelKeep / openCelN}`);
  assert.ok(grainKeep / grainN > 0.75, `2D paper grain/foliage must receive strong protection, got keep=${grainKeep / grainN}`);

  const celAll = runBilateralCpu(burned, w, h, { radius: 24, stride: 4, dither: false, styleMode: STYLE_MODES.ANIME_CEL });
  const hybrid = runBilateralCpu(burned, w, h, { radius: 24, stride: 4, dither: false, styleMode: STYLE_MODES.HYBRID });

  const rmseZone = (rgba, z) => {
    let err = 0, cnt = 0;
    for (let i = 0; i < w * h; i++) {
      if (zone[i] !== z) continue;
      const o = i * 4;
      for (let c = 0; c < 3; c++) {
        err += (rgba[o + c] - gt[o + c]) ** 2;
        cnt++;
      }
    }
    return Math.sqrt(err / cnt);
  };

  // 1) Both ink-enclosed AND lineless open cel (with 2D color bleed!) must match ANIME_CEL within 0.05 RMSE
  const rmseCelOpen = rmseZone(celAll.cleanedRgba, 2);
  const rmseHybOpen = rmseZone(hybrid.cleanedRgba, 2);
  assert.ok(
    rmseHybOpen <= rmseCelOpen + 0.05,
    `hybrid (${rmseHybOpen}) must match full cel (${rmseCelOpen}) on lineless cel + 2D color bleed`
  );

  // 2) Faint lineless clouds and 2D paper grain must be preserved dramatically better than global ANIME_CEL
  const rmseCelCloud = rmseZone(celAll.cleanedRgba, 0);
  const rmseHybCloud = rmseZone(hybrid.cleanedRgba, 0);
  assert.ok(rmseHybCloud < rmseCelCloud * 0.72, `hybrid (${rmseHybCloud}) should preserve clouds far better than global cel (${rmseCelCloud})`);

  const rmseCelGrain = rmseZone(celAll.cleanedRgba, 3);
  const rmseHybGrain = rmseZone(hybrid.cleanedRgba, 3);
  assert.ok(rmseHybGrain < rmseCelGrain * 0.65, `hybrid (${rmseHybGrain}) should preserve 2D grain far better than global cel (${rmseCelGrain})`);
  assert.ok(hybrid.detailRetentionPct >= 95, `expected >=95% detail retention, got ${hybrid.detailRetentionPct}`);
});

test('watercolor and oil-impasto modes preserve paper grain and impasto relief while removing horizontal stripes', () => {
  const w = 96;
  const h = 96;
  const gt = new Uint8ClampedArray(w * h * 4);
  const burned = new Uint8ClampedArray(w * h * 4);

  for (let y = 0; y < h; y++) {
    const stripe = Math.sin((2 * Math.PI * y) / 14) * 3.0;
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      // Brushstroke luma relief + 2D broken-color paint dab
      const ridge = Math.sin(x * 0.65 - y * 0.45) * 4.0;
      const dab = Math.sin(x * 0.35) * Math.sin(y * 0.32) * 5.5;
      gt[o] = Math.round(155 + ridge + dab);
      gt[o + 1] = Math.round(145 + ridge - dab * 0.4);
      gt[o + 2] = Math.round(132 + ridge - dab);
      gt[o + 3] = 255;

      burned[o] = Math.round(gt[o] + stripe);
      burned[o + 1] = Math.round(gt[o + 1] - stripe * 0.85);
      burned[o + 2] = Math.round(gt[o + 2] + stripe * 0.35);
      burned[o + 3] = 255;
    }
  }

  const celOut = runBilateralCpu(burned, w, h, { radius: 24, stride: 4, dither: false, styleMode: STYLE_MODES.ANIME_CEL });
  const oilOut = runBilateralCpu(burned, w, h, { radius: 24, stride: 4, dither: false, styleMode: STYLE_MODES.OIL_IMPASTO });

  const retCel = computeDetailRetention(gt, celOut.cleanedRgba, w, h);
  const retOil = computeDetailRetention(gt, oilOut.cleanedRgba, w, h);
  assert.ok(retCel < 50, `global cel wipes subtle impasto relief (${retCel}%)`);
  assert.ok(retOil > 96, `oil-impasto mode preserves >96% impasto relief (${retOil}%)`);
});

test('preserves >92% of whisper-thin horizontally elongated video clouds (+2.5 LSB cirrus & gradual veils) while cleaning cel 2D bleed', () => {
  const w = 240;
  const h = 160;
  const gt = new Uint8ClampedArray(w * h * 4);
  const burned = new Uint8ClampedArray(w * h * 4);
  const zone = new Uint8Array(w * h); // 1 = thin horizontal cirrus, 2 = gradual cloud veil, 4 = open cel + 2D bleed

  for (let y = 0; y < h; y++) {
    const stripe = Math.sin((2 * Math.PI * y) / 14) * 2.5;
    const lumaRipple = Math.sin((2 * Math.PI * y) / 14) * 0.65;
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      const o = idx * 4;
      const blotch = Math.sin(x * 0.21 + 0.5) * Math.cos(y * 0.23 - 0.4) * 2.8;

      if (y >= 112) {
        const base = x > 120 ? [239, 191, 169] : [236, 231, 237];
        gt.set([base[0], base[1], base[2], 255], o);
        zone[idx] = 4;
      } else {
        const skyR = 118 + y * 0.12;
        const skyG = 166 + y * 0.1;
        const skyB = 218 - y * 0.04;
        const c1 = Math.exp(-((x - 120) ** 2) / (2 * 70 ** 2)) * Math.exp(-((y - 34) ** 2) / (2 * 6.5 ** 2)) * 3.1;
        const c2 = Math.exp(-((x - 55) ** 2) / (2 * 45 ** 2)) * Math.exp(-((y - 78) ** 2) / (2 * 18 ** 2)) * 4.2;
        const lift = c1 + c2;
        gt.set([Math.round(skyR + lift * 1.18), Math.round(skyG + lift * 1.02), Math.round(skyB + lift * 0.48), 255], o);
        if (c1 > 0.9) zone[idx] = 1;
        else if (c2 > 0.9 && c2 < 3.4) zone[idx] = 2;
      }

      const bC = stripe + (zone[idx] === 4 ? blotch : blotch * 0.5);
      burned[o] = Math.round(Math.max(0, Math.min(255, gt[o] + bC + lumaRipple)));
      burned[o + 1] = Math.round(Math.max(0, Math.min(255, gt[o + 1] - bC * 0.85 + lumaRipple)));
      burned[o + 2] = Math.round(Math.max(0, Math.min(255, gt[o + 2] + bC * 0.35 + lumaRipple)));
      burned[o + 3] = 255;
    }
  }

  const celOut = runBilateralCpu(burned, w, h, { radius: 32, stride: 4, dither: false, styleMode: STYLE_MODES.ANIME_CEL });
  const hybOut = runBilateralCpu(burned, w, h, { radius: 32, stride: 4, dither: false, styleMode: STYLE_MODES.HYBRID, cloudSensitivity: 1.0 });

  const cloudSurvival = (arr, z) => {
    let gtLift = 0, outLift = 0;
    for (let y = 0; y < 112; y++) {
      const skyY = 0.299 * (118 + y * 0.12) + 0.587 * (166 + y * 0.1) + 0.114 * (218 - y * 0.04);
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        if (zone[idx] !== z) continue;
        const o = idx * 4;
        gtLift += Math.max(0, 0.299 * gt[o] + 0.587 * gt[o + 1] + 0.114 * gt[o + 2] - skyY);
        outLift += Math.max(0, 0.299 * arr[o] + 0.587 * arr[o + 1] + 0.114 * arr[o + 2] - skyY);
      }
    }
    return (outLift / gtLift) * 100;
  };

  const celCirrusSurv = cloudSurvival(celOut.cleanedRgba, 1);
  const hybCirrusSurv = cloudSurvival(hybOut.cleanedRgba, 1);
  const hybVeilSurv = cloudSurvival(hybOut.cleanedRgba, 2);

  assert.ok(celCirrusSurv < 68, `expected global cel to shave thin cirrus (<68%), got ${celCirrusSurv.toFixed(1)}%`);
  assert.ok(hybCirrusSurv > 92, `expected hybrid to preserve >92% of thin cirrus, got ${hybCirrusSurv.toFixed(1)}%`);
  assert.ok(hybVeilSurv > 95, `expected hybrid to preserve >95% of gradual cloud veil, got ${hybVeilSurv.toFixed(1)}%`);
});

test('3-way mathematical decomposition projects bimodal line-art chromatic edge halos onto 2-tone color line and reports accurate 3-class regimeStats', () => {
  const w = 128;
  const h = 96;
  const gt = new Uint8ClampedArray(w * h * 4);
  const haloed = new Uint8ClampedArray(w * h * 4);
  const haloMask = new Uint8Array(w * h);

  // Diagonal anti-aliased dark ink line separating cream skin [240, 194, 172] and pale blouse [234, 232, 238],
  // corrupted along the boundary by off-line green/magenta VAE chromatic edge halo (+14 Cr / -12 Cb)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      const o = idx * 4;
      const dist = (x - (44 + y * 0.42)) / 1.15;
      // Smooth anti-aliased ink line centered at dist = 0
      const inkT = Math.min(1.0, Math.max(0.0, Math.abs(dist) / 1.5));
      const bgRgb = dist < 0 ? [240, 194, 172] : [234, 232, 238];
      const inkRgb = [26, 22, 30];
      const r = Math.round(inkRgb[0] + (bgRgb[0] - inkRgb[0]) * inkT);
      const g = Math.round(inkRgb[1] + (bgRgb[1] - inkRgb[1]) * inkT);
      const b = Math.round(inkRgb[2] + (bgRgb[2] - inkRgb[2]) * inkT);
      gt.set([r, g, b, 255], o);

      // Add off-line magenta/green VAE chromatic halo right on the transition skirt (0.35 < |dist| < 2.2)
      const isSkirt = Math.abs(dist) > 0.35 && Math.abs(dist) < 2.2;
      const haloSign = dist < 0 ? 1 : -1;
      const hR = isSkirt ? 11 * haloSign : 0;
      const hG = isSkirt ? -10 * haloSign : 0;
      const hB = isSkirt ? 6 * haloSign : 0;
      if (isSkirt) haloMask[idx] = 1;

      haloed[o] = Math.max(0, Math.min(255, r + hR));
      haloed[o + 1] = Math.max(0, Math.min(255, g + hG));
      haloed[o + 2] = Math.max(0, Math.min(255, b + hB));
      haloed[o + 3] = 255;
    }
  }

  // Donoho 2D diagonal MAD noise estimator ignores smooth ramps/edges and stays near quantization floor
  const sigmaClean = estimateDonohoNoiseSigma(haloed, w, h);
  assert.ok(sigmaClean >= 0.28 && sigmaClean <= 0.45, `expected low MAD noise floor, got ${sigmaClean}`);

  const res = runBilateralCpu(haloed, w, h, {
    radius: 24,
    dither: false,
    styleMode: STYLE_MODES.HYBRID,
  });

  // 1) Chromatic off-line halo RMSE along bimodal boundary skirt must drop by >55%
  const skirtChromaRmse = (arr) => {
    let sum = 0;
    let cnt = 0;
    for (let i = 0; i < w * h; i++) {
      if (!haloMask[i]) continue;
      const o = i * 4;
      const cbA = -0.168736 * arr[o] - 0.331264 * arr[o + 1] + 0.5 * arr[o + 2];
      const crA = 0.5 * arr[o] - 0.418688 * arr[o + 1] - 0.081312 * arr[o + 2];
      const cbG = -0.168736 * gt[o] - 0.331264 * gt[o + 1] + 0.5 * gt[o + 2];
      const crG = 0.5 * gt[o] - 0.418688 * gt[o + 1] - 0.081312 * gt[o + 2];
      sum += (cbA - cbG) ** 2 + (crA - crG) ** 2;
      cnt++;
    }
    return Math.sqrt(sum / Math.max(1, cnt));
  };

  const beforeHalo = skirtChromaRmse(haloed);
  const afterHalo = skirtChromaRmse(res.cleanedRgba);
  assert.ok(
    afterHalo < beforeHalo * 0.45,
    `expected Otsu bimodal color-line projection to cut line-edge chroma halo by >55%: ${beforeHalo.toFixed(2)} -> ${afterHalo.toFixed(2)}`
  );

  // 2) regimeStats & 3-class regimeMapRgba must be populated and sum to ~100%
  assert.ok(res.regimeStats, 'regimeStats returned');
  assert.ok(res.regimeStats.stepPct > 1.5, `expected bimodal line stepPct > 1.5%, got ${res.regimeStats.stepPct}%`);
  assert.ok(res.regimeStats.cleanPct > 70, `expected flat cel cleanPct > 70%, got ${res.regimeStats.cleanPct}%`);
  const pctSum = res.regimeStats.stepPct + res.regimeStats.cleanPct + res.regimeStats.detailPct;
  assert.ok(Math.abs(pctSum - 100) <= 0.2, `expected 3-regime percentages to sum to 100%, got ${pctSum}`);
  assert.equal(res.regimeMapRgba.length, w * h * 4);
});

test('C0-continuous soft-Otsu chroma projection & edge luma lock eliminate temporal line-art wobble across 4:2:0 video frames', () => {
  const w = 64;
  const h = 64;

  const make420VideoFrame = (codecSeed) => {
    const yPlane = new Float32Array(w * h);
    const cbFull = new Float32Array(w * h);
    const crFull = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        const dist = Math.abs(x - (24.2 + y * 0.31));
        const t = Math.min(1.0, dist / 1.45);
        const r = 25 + (238 - 25) * t;
        const g = 22 + (175 - 22) * t;
        const b = 28 + (145 - 28) * t;
        yPlane[idx] = 0.299 * r + 0.587 * g + 0.114 * b + Math.sin(x * 1.3 + y * 0.9 + codecSeed) * 0.8;
        cbFull[idx] = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0;
        crFull[idx] = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0;
      }
    }
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y += 2) {
      for (let x = 0; x < w; x += 2) {
        const cb =
          0.25 * (cbFull[y * w + x] + cbFull[y * w + x + 1] + cbFull[(y + 1) * w + x] + cbFull[(y + 1) * w + x + 1]) +
          Math.cos(x + y + codecSeed) * 1.6;
        const cr =
          0.25 * (crFull[y * w + x] + crFull[y * w + x + 1] + crFull[(y + 1) * w + x] + crFull[(y + 1) * w + x + 1]) +
          Math.sin(x - y + codecSeed) * 1.6;
        for (let dy = 0; dy < 2; dy++) {
          for (let dx = 0; dx < 2; dx++) {
            const idx = (y + dy) * w + (x + dx);
            const o = idx * 4;
            const Y = yPlane[idx];
            rgba[o] = Math.round(Math.max(0, Math.min(255, Y + 1.402 * (cr - 128.0))));
            rgba[o + 1] = Math.round(Math.max(0, Math.min(255, Y - 0.344136 * (cb - 128.0) - 0.714136 * (cr - 128.0))));
            rgba[o + 2] = Math.round(Math.max(0, Math.min(255, Y + 1.772 * (cb - 128.0))));
            rgba[o + 3] = 255;
          }
        }
      }
    }
    return rgba;
  };

  const f0 = make420VideoFrame(0.0);
  const f1 = make420VideoFrame(2.3);
  const out0 = runBilateralCpu(f0, w, h, { dither: true, styleMode: STYLE_MODES.HYBRID }).cleanedRgba;
  const out1 = runBilateralCpu(f1, w, h, { dither: true, styleMode: STYLE_MODES.HYBRID }).cleanedRgba;

  let maxInY = 0;
  let maxOutY = 0;
  let maxInRg = 0;
  let maxOutRg = 0;

  for (let y = 4; y < h - 4; y++) {
    for (let x = 4; x < w - 4; x++) {
      const o = (y * w + x) * 4;
      const lum = (a) => 0.299 * a[o] + 0.587 * a[o + 1] + 0.114 * a[o + 2];
      const rg = (a) => a[o] - a[o + 1];
      maxInY = Math.max(maxInY, Math.abs(lum(f1) - lum(f0)));
      maxOutY = Math.max(maxOutY, Math.abs(lum(out1) - lum(out0)));
      maxInRg = Math.max(maxInRg, Math.abs(rg(f1) - rg(f0)));
      maxOutRg = Math.max(maxOutRg, Math.abs(rg(out1) - rg(out0)));
    }
  }

  // Output temporal luminance fluctuation on line art must not amplify input jitter (previously spiked to 11.4 LSB)
  assert.ok(
    maxOutY <= maxInY + 0.45,
    `expected zero temporal luma amplification along line art: in=${maxInY.toFixed(2)}, out=${maxOutY.toFixed(2)}`
  );
  // Output temporal opponent-chroma fluctuation must be strictly damped compared to raw 4:2:0 input
  assert.ok(
    maxOutRg < maxInRg,
    `expected temporal chroma jitter reduction: in=${maxInRg.toFixed(2)}, out=${maxOutRg.toFixed(2)}`
  );
});
