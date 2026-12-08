import { duration } from './film.js';
import { clamp, random, smooth, TAU } from './core.js';

const bell = (t, center, width) => Math.exp(-Math.pow((t-center)/width,2));

export function synthesize(sampleRate = 48000) {
  const length = Math.round(duration*sampleRate);
  const left = new Float32Array(length), right = new Float32Array(length);
  const next = random(815902);
  const chordTones = [[36.708,55.000,73.416,110],[36.708,58.270,73.416,116.541],
    [29.135,43.654,58.270,87.307],[32.703,49,65.406,98],
    [36.708,55,73.416,146.832]];
  const startTimes = [0,13.5,24.9,32.0,42.9,60];
  const tickTimes = [7.78,8.53,9.26,11.05,13.33,14.61,15.43,16.1,18.22,19.81,21.26,44.93,46.68,48.23];
  const ticks = new Float64Array(length);
  for (const [i, hit] of tickTimes.entries()) {
    const start = Math.round(hit*sampleRate);
    const root = 44 + (i%4)*8;
    for (let j = 0; j < sampleRate*.5; j++) {
      const t=j/sampleRate;
      ticks[start+j] += (Math.sin(TAU*(root*t+3.4*(1-Math.exp(-t*19))))*.32
        + Math.sin(TAU*197.4*t)*.19 + (next()-.5)*.26) * Math.exp(-t*12.0)*smooth(0,.008,t) * .093;
    }
  }
  let windFast = 0, windSlow = 0, gust = 0, propeller = 0, bassNoise = 0, phase = 0;
  let chord = 0;
  for (let i = 0; i < length; i++) {
    const t = i / sampleRate;
    while (chord < chordTones.length-1 && t > startTimes[chord+1] + 1.7) chord++;
    const air = next()*2-1, secondAir = next()*2-1;
    windFast += (air-windFast)*.165;
    windSlow += (air-windSlow)*.011;
    bassNoise += (air-bassNoise)*.0034;
    gust += (secondAir-gust)*.0067;
    propeller += (secondAir-propeller)*.077;
    const wideWind = .064 + .052 * bell(t,24.75,2.22);
    const windGain = (1-smooth(26.2,32.0,t))*(.72+.24*Math.sin(t*.709)+.085*Math.sin(t*2.3));
    const ground = (windFast*.126+windSlow*.61 + bassNoise*.92) * windGain * wideWind;
    phase += TAU*(43+Math.sin(t*.64)*8+Math.max(0,3.5-t)*4.1)/sampleRate;
    const arrival = bell(t,1.30,2.56) * (1-smooth(4.3,7.4,t));
    const truck = (Math.sin(phase)*.44+Math.sin(phase*2.02+.38)*.24
      + Math.sin(phase*3.02)*.10 + bassNoise*1.84+propeller*.29)*arrival*.22;
    const engines = (bell(t,26.64,1.85)*.65 + bell(t,30.14,1.24)*.70);
    const engineShock = Math.sin(TAU*(30.3*t+2.8*Math.sin(t*.86))) * .08 * engines
      + (windSlow*1.35 + windFast*.24 + bassNoise*1.31)*.48*engines;
    const orbitalWind = (bell(t,31.27,.54)*.46+bell(t,44.7,.95)*.60+bell(t,47.64,.67)*.33);
    const rise = .095*bell(t,29.98,1.77) * Math.sin(TAU*(59*t+Math.max(0,t-26)**2*5.3)+.17*Math.sin(t*16));
    const hum = Math.sin(TAU*27.5*t+.29*Math.sin(t*.7))*.053*(.34+.66*bell(t,41.2,8.1));
    const change = smooth(startTimes[chord+1]-1.25,startTimes[chord+1]+1.7,t);
    const fade = smooth(2.5,7.3,t)*.55 + smooth(17.5,28.2,t)*.30 + smooth(44,52.0,t)*.15;
    let chordL=0, chordR=0;
    for (let n=0;n<4;n++) {
      const f=chordTones[chord][n], q=chordTones[Math.min(chord+1,chordTones.length-1)][n];
      const e=.021*(n%2 ? .72 : 1)*(.86+.14*Math.sin(t*.83+n));
      chordL += (Math.sin(TAU*f*t+.27*Math.sin(t*.63+n))*(1-change)+Math.sin(TAU*q*t)*change) * e;
      chordR += (Math.sin(TAU*f*1.0007*t+n*.37)*(1-change)+Math.sin(TAU*q*1.0007*t+n*.37)*change)*e;
      chordL += Math.sin(TAU*f*2.0*t+.3*Math.sin(t*.46+n))*e*.22*(1-change);
      chordR += Math.sin(TAU*f*2.0014*t+.23*Math.sin(t*.47+n))*e*.22*(1-change);
    }
    const shift = .24 * Math.sin((t-1)*.72)*arrival;
    const end = smooth(0,.20,t)*(1-smooth(53.07,duration,t));
    const mono = hum+ticks[i]+ground+engineShock+rise;
    const width = (gust-propeller*.10) * (windGain*.13+orbitalWind*.31);
    left[i] = Math.tanh((mono + truck*(1-shift) + fade*chordL + width)*1.59)*end;
    right[i] = Math.tanh((mono + truck*(1+shift) + fade*chordR - width)*1.59)*end;
  }
  return { sampleRate, channels: [left, right] };
}

export function wave() {
  const { sampleRate, channels: [left, right] } = synthesize();
  const bytes = new ArrayBuffer(44+left.length*4);
  const view = new DataView(bytes);
  const tag = (at, s) => [...s].forEach((c,i) => view.setUint8(at+i,c.charCodeAt(0)));
  tag(0,'RIFF');
  tag(8,'WAVE');
  tag(12,'fmt ');
  tag(36,'data');
  view.setUint32(4,bytes.byteLength-8,true);
  view.setUint32(16,16,true);
  view.setUint16(20,1,true);
  view.setUint16(22,2,true);
  view.setUint32(24,sampleRate,true);
  view.setUint32(28,sampleRate*4,true);
  view.setUint16(32,4,true);
  view.setUint16(34,16,true);
  view.setUint32(40,left.length*4,true);
  for (let i=0;i<left.length;i++) {
    view.setInt16(44+i*4,Math.round(clamp(left[i],-1,1)*32767),true);
    view.setInt16(46+i*4,Math.round(clamp(right[i],-1,1)*32767),true);
  }
  return bytes;
}
