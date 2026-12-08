import { gsap } from 'gsap';
import { createFilm, duration, width, height } from './film.js';
import { createStage3Overlay } from './stage3-overlay.js';
import { synthesize } from './score.js';

const canvas = document.querySelector('#picture');
const isRender = new URLSearchParams(location.search).has('render');
document.documentElement.classList.toggle('render',isRender);
const controls = {
  play: document.querySelector('#play'), seek: document.querySelector('#seek'),
  time: document.querySelector('#time'), mute: document.querySelector('#mute'),
  full: document.querySelector('#fullscreen'), status: document.querySelector('#status')
};

try {
  const film = createFilm(canvas);
  const stage3Overlay = createStage3Overlay(film.scenes[0]);
  const previewLimit = /SwiftShader|llvmpipe/i.test(film.gpu) ? 900 : 1440;
  let w = width, h = height;
  let current = 0, playing = false, source = null;
  let audio = null, gain = null, audioBuffer = null, muted = false;
  const animated = { time: 0 };
  const timeline = gsap.timeline({ paused: true });
  timeline.to(animated,{ time: duration, duration, ease: 'none', onUpdate: () => {
    film.draw(animated.time,w,h);
    current = animated.time;
    if (!isRender) display(current);
  } },0);
  window.__timelines = window.__timelines || {};
  window.__timelines['earth-longtake'] = timeline;

  function display(t) {
    const value = Math.floor(t);
    const time = String(Math.floor(value/60)).padStart(2,'0') + ':' + String(value%60).padStart(2,'0');
    controls.time.value = time + ' / 00:54';
    controls.seek.value = t;
  }

  function picture(t,nw = w,nh = h,fps) {
    w = nw; h = nh;
    film.draw(t,w,h,fps);
  }

  function seek(t) {
    current = Math.min(duration,Math.max(0,t));
    if (timeline.time() === current) film.draw(current,w,h);
    else timeline.time(current,false);
    display(current);
  }

  function stopAudio() {
    if (!source) return;
    source.stop();
    source.disconnect();
    source = null;
  }

  function playAudio(at) {
    stopAudio();
    if (!audio || at >= duration) return;
    source = audio.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(gain);
    source.start(0,at);
  }

  async function prepareAudio() {
    if (!window.AudioContext) return;
    if (!audio) {
      audio = new AudioContext();
      gain = audio.createGain();
      gain.gain.value = muted ? 0 : .9;
      gain.connect(audio.destination);
      const score = synthesize();
      audioBuffer = audio.createBuffer(2,score.channels[0].length,score.sampleRate);
      score.channels.forEach((channel,i) => audioBuffer.copyToChannel(channel,i));
    }
    await audio.resume();
  }

  function pause() {
    playing = false;
    timeline.pause();
    stopAudio();
    controls.play.textContent = '播放';
    controls.play.setAttribute('aria-label','播放');
  }

  function fit() {
    const size = Math.min(previewLimit,Math.max(320,Math.round(canvas.clientWidth*devicePixelRatio)));
    picture(current,size,Math.round(size*height/width));
  }
  if (!isRender) {
    controls.play.disabled = controls.seek.disabled = controls.mute.disabled = false;
    timeline.eventCallback('onComplete',pause);
    controls.play.addEventListener('click',async () => {
      if (playing) { pause(); return; }
      controls.play.disabled = true;
      try { await prepareAudio(); }
      catch { stopAudio(); }
      finally { controls.play.disabled = false; }
      if (current >= duration - .01) seek(0);
      playing = true;
      playAudio(current);
      controls.play.textContent = '暂停';
      controls.play.setAttribute('aria-label','暂停');
      timeline.play();
    });

    controls.seek.addEventListener('input',() => {
      seek(Number(controls.seek.value));
      if (playing) playAudio(current);
    });
    controls.mute.addEventListener('click',() => {
      muted = !muted;
      if (gain) gain.gain.value = muted ? 0 : .9;
      controls.mute.textContent = muted ? '已静音' : '声音';
      controls.mute.setAttribute('aria-pressed',String(muted));
    });
    controls.full.addEventListener('click',async () => {
      const player = document.querySelector('#player');
      if (document.fullscreenElement) { await document.exitFullscreen(); return; }
      if (player.classList.contains('screen-fill')) {
        player.classList.remove('screen-fill');
      } else {
        try { await document.querySelector('#film').requestFullscreen(); }
        catch { player.classList.add('screen-fill'); }
      }
      const expanded = !!document.fullscreenElement || player.classList.contains('screen-fill');
      controls.full.setAttribute('aria-pressed',String(expanded));
      controls.full.textContent = expanded ? '退出全屏' : '全屏';
      fit();
    });
    document.addEventListener('fullscreenchange',() => {
      if (!document.fullscreenElement) {
        controls.full.setAttribute('aria-pressed','false');
        controls.full.textContent = '全屏';
      }
      fit();
    });
    window.addEventListener('resize',fit);
    fit();
  } else {
    picture(0);
  }
  window.earthShot = {
    draw: picture,
    drawOverlay: (time, options) => stage3Overlay.draw(time, options),
    overlayStats: stage3Overlay.stats,
    gpu: film.gpu,
    duration,
    gl: film.gl,
  };
} catch (error) {
  controls.status.textContent = '三维预览加载失败。请使用支持 WebGL 2 的浏览器，或打开 MP4 成片。';
  controls.status.hidden = false;
  window.earthShotError = String(error);
  throw error;
}
