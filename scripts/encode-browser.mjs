export async function openBrowserEncoder(page, { w, h, fps }) {
  return page.evaluate(async ({ w, h, fps }) => {
    if (!globalThis.VideoEncoder) throw new Error('Chromium WebCodecs is unavailable.');
    const bitrate = Math.min(130_000_000,Math.max(8_000_000,Math.round(w*h*fps*.255)));
    const config = {
      codec: 'avc1.640034', width: w, height: h, framerate: fps, bitrate,
      bitrateMode: 'variable', hardwareAcceleration: 'no-preference',
      latencyMode: 'realtime', avc: { format: 'annexb' }
    };
    if (!(await VideoEncoder.isConfigSupported(config)).supported) {
      throw new Error('Chromium does not support H.264 encoding at the requested dimensions and frame rate.');
    }
    const capture = { encoder: null, chunks: [], frames: 0, error: null, colorSpace: null };
    capture.encoder = new VideoEncoder({
      output(chunk,metadata) {
        const expected = Math.round(capture.frames*1e6/fps);
        if (chunk.timestamp !== expected) {
          capture.error = 'The browser encoder dropped or reordered a frame.';
          return;
        }
        capture.frames++;
        const bytes = new Uint8Array(chunk.byteLength);
        chunk.copyTo(bytes);
        capture.chunks.push(bytes);
        capture.colorSpace ??= metadata.decoderConfig?.colorSpace;
      },
      error(error) { capture.error = String(error); }
    });
    capture.encoder.configure(config);
    window.earthCapture = capture;
    return { bitrate, codec: config.codec };
  },{ w,h,fps });
}

export async function sendBrowserFrames(page, { first, last, start, fps, w, h }) {
  return page.evaluate(async ({ first, last, start, fps, w, h }) => {
    const capture = window.earthCapture;
    const canvas = document.querySelector('#picture');
    const shot = window.earthShot;
    for (let index=first;index<last;index++) {
      if (capture.error) throw new Error(capture.error);
      shot.draw(index/fps,w,h,fps);
      if (shot.gl.isContextLost()) throw new Error('WebGL context was lost during rendering.');
      const frameNumber = index-start;
      const timestamp = Math.round(frameNumber*1e6/fps);
      const duration = Math.round((frameNumber+1)*1e6/fps)-timestamp;
      const frame = new VideoFrame(canvas,{ timestamp,duration });
      try {
        capture.encoder.encode(frame,{ keyFrame: frameNumber % (fps*2) === 0 });
      } finally {
        frame.close();
      }
      if ((index-first+1)%8 === 0) await capture.encoder.flush();
    }
    await capture.encoder.flush();
    if (capture.error || capture.frames !== last-start || capture.chunks.length !== last-first) {
      throw new Error(capture.error ?? 'The browser encoder emitted an incomplete frame batch.');
    }
    const frames = capture.chunks.length;
    const body = new Blob(capture.chunks,{ type: 'application/octet-stream' });
    capture.chunks = [];
    const result = await fetch('/frame',{ method: 'POST',headers: { 'x-frame-count': String(frames) }, body });
    if (!result.ok) throw new Error(await result.text());
    return capture.colorSpace;
  },{ first,last,start,fps,w,h });
}
