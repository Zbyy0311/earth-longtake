import * as THREE from 'three';
import { Pieces, TAU, canvasTexture, fbm, lerp, mesh, random, smooth, steel, v } from './core.js';
import { buildStage3Armor } from './stage3-armor.js';

function liftedSteel(hex, metalness, roughness, bounceHex = 0x15202b, bounce = .20) {
  const mat = steel(hex, metalness, roughness);
  mat.emissive = new THREE.Color(bounceHex);
  mat.emissiveIntensity = bounce;
  return mat;
}

// High-contrast domain-warped turbulent billowing storm-cloud texture with STRICT ZERO-ALPHA UV BORDER FEATHERING (ZERO 2D card edges!)
function createStormCloudTexture(seedOffset = 0, darkBias = 0) {
  return canvasTexture(192, 128, (ctx) => {
    const img = ctx.createImageData(192, 128);
    const d = img.data;
    for (let y = 0; y < 128; y++) {
      const ny = (y / 127) * 2 - 1;
      for (let x = 0; x < 192; x++) {
        const nx = (x / 191) * 2 - 1;
        const r = Math.hypot(nx, ny);
        const boxMax = Math.max(Math.abs(nx), Math.abs(ny));
        if (r >= .94 || boxMax >= .94) continue;
        const u = nx * 2.1 + seedOffset, w = ny * 1.9 - seedOffset * .7;
        const wx = fbm(u * 1.3 + 4.2, w * 1.3 - 1.9);
        const wy = fbm(u * 1.3 - 2.7, w * 1.3 + 5.1);
        const billow = fbm(u * 1.7 + wx * 1.35, w * 1.7 + wy * 1.35);
        const fine = fbm(u * 4.2 - wy * .8, w * 4.2 + wx * .8);
        const radialFade = 1 - smooth(.18, .88, r);
        const borderFade = 1 - smooth(.62, .92, boxMax);
        const mask = smooth(.24, .74, billow * .72 + fine * .28) * radialFade * borderFade;
        const lit = THREE.MathUtils.clamp((.58 - ny * .38) * .60 + billow * .55 - darkBias * .24, 0, 1);
        const cr = Math.round(lerp(56, 214, lit));
        const cg = Math.round(lerp(72, 224, lit));
        const cb = Math.round(lerp(92, 236, lit));
        const idx = (y * 192 + x) * 4;
        d[idx] = cr; d[idx + 1] = cg; d[idx + 2] = cb;
        d[idx + 3] = Math.round(Math.min(1, mask * 1.25) * 255);
      }
    }
    ctx.putImageData(img, 0, 0);
  });
}

function buildPhase5BrutalistMonolithsAndClouds(parent) {
  const darkBrutalist = liftedSteel(0x21303f, .24, .86, 0x0e1722, .12);
  const midBrutalist = liftedSteel(0x344a5e, .26, .80, 0x1a2a3a, .18);
  const ribHighlight = liftedSteel(0x4a6278, .32, .74, 0x24384c, .24);
  const ribShadow = liftedSteel(0x131e2a, .20, .90, 0x091018, .08);

  // === 1. ORGANIC RUGGED SNOW-DAPPLED DARK-SLATE LEFT ALPINE CLIFF SHOULDER (23.55s strictly 0..35% x; ZERO stair boxes, ZERO stray 24.55s slab!) ===
  const shoulderGroup = new THREE.Group();
  shoulderGroup.name = 'stage3EngineShoulderLeftA';
  shoulderGroup.frustumCulled = false;
  parent.add(shoulderGroup);

  const shGeo = new THREE.PlaneGeometry(148, 135, 56, 48);
  shGeo.rotateX(-Math.PI / 2);
  shGeo.translate(108, 0, -922);
  const sPos = shGeo.attributes.position;
  const sCols = new Float32Array(sPos.count * 3);
  const cDark = new THREE.Color(0x131f2b), cSlate = new THREE.Color(0x253647), cSnowLedge = new THREE.Color(0xd2e0ec), sTmp = new THREE.Color();
  for (let i = 0; i < sPos.count; i++) {
    const x = sPos.getX(i), z = sPos.getZ(i);
    // Confined strictly to x > 44m (~0-35% x at 23.55s) and smoothly grounding down to y=24m on edges -> ZERO floating bottom at 24.55s!
    const riseX = smooth(44, 152, x);
    const bellZ = smooth(-988, -948, z) * (1 - smooth(-886, -856, z));
    const ridge1 = fbm(x * .055 + 2.7, z * .055 - 1.4);
    const ridge2 = fbm(x * .14 - 4.1, z * .14 + 3.2);
    const ridge3 = fbm(x * .28 + 1.1, z * .28 - 2.6);
    const crag = (ridge1 - .38) * 28.0 + (ridge2 - .48) * 11.0 + (ridge3 - .5) * 4.0;
    const y = 24 + (142 * (riseX ** .88) + crag) * bellZ;
    sPos.setY(i, y);
    // Natural wind-swept snow streaks & rocky ledge dusting (NO sharp CG horizontal tabletops!)
    const snowDapple = smooth(.36, .74, ridge2 * .65 + ridge1 * .35 + riseX * .16) * smooth(.12, .45, riseX) * bellZ;
    sTmp.copy(cDark).lerp(cSlate, smooth(.10, .78, riseX * .7 + ridge1 * .3)).lerp(cSnowLedge, snowDapple * .76);
    sTmp.toArray(sCols, i * 3);
  }
  shGeo.setAttribute('color', new THREE.BufferAttribute(sCols, 3));
  shGeo.computeVertexNormals();
  const shMesh = mesh(shoulderGroup, shGeo, new THREE.MeshStandardMaterial({
    vertexColors: true, roughness: .92, metalness: .08
  }));
  shMesh.frustumCulled = false;

  // === CRISP LOWER-RIGHT CLOUD BREAK: HIGH-CONTRAST DARK-ROCK + SNOW-STREAKED ALPINE MOUNTAINSIDE WITH OPAQUE BALLAST BED & SLEEPERS (23.55s!) ===
  // Dark rocky alpine slope rises solidly up to y=160m (above y=45% on screen right!) so ZERO pale-fog illusion behind/between twin rails!
  const brkA = v(-62, 86, -948);
  const brkB = v(-176, 138, -876);
  const brkXZ = v(brkB.x - brkA.x, 0, brkB.z - brkA.z);
  const brkXZLenSq = brkXZ.lengthSq();
  const brkDir = brkB.clone().sub(brkA).normalize();
  const brkSide = v(-brkDir.z, 0, brkDir.x).normalize();

  const alpineBreakY = (x, z) => {
    const tSeg = THREE.MathUtils.clamp(((x - brkA.x) * brkXZ.x + (z - brkA.z) * brkXZ.z) / brkXZLenSq, 0, 1);
    const cx = lerp(brkA.x, brkB.x, tSeg), cz = lerp(brkA.z, brkB.z, tSeg), cy = lerp(brkA.y, brkB.y, tSeg);
    const dist = Math.hypot(x - cx, z - cz);
    const benchMask = 1 - smooth(4.5, 16.0, dist);
    const innerRoll = smooth(-34, -80, x);
    const zRoll = smooth(-996, -952, z) * (1 - smooth(-820, -790, z));
    // Steep dark rocky mountain wall rising solidly up to y=160m behind & right of the rails (well above y=50% on screen!)
    const riseX = smooth(-48, -215, x) * 86.0;
    const riseZ = smooth(-962, -845, z) * 32.0;
    const crag = (fbm(x * .055 + 2.4, z * .055 - 1.8) - .38) * 14.0 + (fbm(x * .15, z * .15) - .5) * 4.2;
    const rawY = Math.min(162.0, 78.0 + riseX + riseZ + crag);
    const naturalY = lerp(-20.0, rawY, innerRoll * zRoll);
    return lerp(naturalY, cy - .35, benchMask * innerRoll * zRoll);
  };

  const flankGeo = new THREE.PlaneGeometry(260, 220, 74, 62);
  flankGeo.rotateX(-Math.PI / 2);
  flankGeo.translate(-150, 0, -898);
  const fPos = flankGeo.attributes.position;
  const fCols = new Float32Array(fPos.count * 3);
  // Dominant craggy dark-slate alpine rock (65-70%) with crisp smaller snow streaks (30-35%) + dark gravel trackbed so mountain NEVER blends into pale fog!
  const fRock = new THREE.Color(0x131e2a), fMidRock = new THREE.Color(0x26384a), fSnow = new THREE.Color(0xd2e0ec), fBed = new THREE.Color(0x283645), fTmp = new THREE.Color();
  for (let i = 0; i < fPos.count; i++) {
    const x = fPos.getX(i), z = fPos.getZ(i);
    const y = alpineBreakY(x, z);
    fPos.setY(i, y);
    const tSeg = THREE.MathUtils.clamp(((x - brkA.x) * brkXZ.x + (z - brkA.z) * brkXZ.z) / brkXZLenSq, 0, 1);
    const cx = lerp(brkA.x, brkB.x, tSeg), cz = lerp(brkA.z, brkB.z, tSeg);
    const onBench = 1 - smooth(3.8, 9.0, Math.hypot(x - cx, z - cz));
    const snowMask = smooth(.52, .84, fbm(x * .085 + 4, z * .085 - 3));
    const ridgeHighlight = smooth(.40, .82, fbm(x * .048 - 1.2, z * .048 + 2.1));
    fTmp.copy(fRock).lerp(fMidRock, ridgeHighlight * .72).lerp(fSnow, snowMask * .72).lerp(fBed, onBench * .85);
    fTmp.toArray(fCols, i * 3);
  }
  flankGeo.setAttribute('color', new THREE.BufferAttribute(fCols, 3));
  flankGeo.computeVertexNormals();
  const flankMesh = mesh(shoulderGroup, flankGeo, new THREE.MeshStandardMaterial({
    vertexColors: true, roughness: .92, metalness: .06
  }));
  flankMesh.frustumCulled = false;

  // Solid fog-matched opaque gravel ballast bed + 24 cross-tie sleepers + twin steel rails seated DIRECTLY ON alpineBreakY(x, z) (ZERO floating un-fogged wires!)
  const brkRamp = new Pieces('box', steel(0xffffff, .28, .82));
  const brkSegs = 24;
  for (let k = 0; k < brkSegs; k++) {
    const u0 = k / brkSegs, u1 = (k + 1) / brkSegs;
    const p0 = brkA.clone().lerp(brkB, u0);
    const p1 = brkA.clone().lerp(brkB, u1);
    p0.y = alpineBreakY(p0.x, p0.z);
    p1.y = alpineBreakY(p1.x, p1.z);
    // Continuous solid opaque dark ballast bed between & beneath the rails (fog can NEVER show between the rails!)
    brkRamp.span(p0.clone().add(v(0, -.15, 0)), p1.clone().add(v(0, -.15, 0)), 7.8, 1.8, 0x263544);
    // Snow-banked outer edge berms framing the trackbed into the mountainside
    for (const bSide of [-4.6, 4.6]) {
      const ba = p0.clone().addScaledVector(brkSide, bSide);
      const bb = p1.clone().addScaledVector(brkSide, bSide);
      ba.y = alpineBreakY(ba.x, ba.z) + .25;
      bb.y = alpineBreakY(bb.x, bb.z) + .25;
      brkRamp.span(ba, bb, 2.2, 1.0, 0x9ab0c2);
    }
    // Cross-tie sleeper bar across the ballast bed
    const mid = p0.clone().lerp(p1, .5);
    mid.y = alpineBreakY(mid.x, mid.z) + .68;
    brkRamp.span(mid.clone().addScaledVector(brkSide, -3.1), mid.clone().addScaledVector(brkSide, 3.1), .78, .48, 0x1e2b38);
    // Twin rails seated directly on the sleepers
    for (const sOff of [-2.2, 2.2]) {
      const a = p0.clone().addScaledVector(brkSide, sOff);
      const b = p1.clone().addScaledVector(brkSide, sOff);
      a.y = alpineBreakY(a.x, a.z) + .96;
      b.y = alpineBreakY(b.x, b.z) + .96;
      brkRamp.span(a, b, .68, .66, 0x1b2734);
    }
  }
  const brkMesh = brkRamp.mesh(shoulderGroup);
  if (brkMesh) brkMesh.frustumCulled = false;

  // === 2. STRICTLY INWARD-TAPERING BRUTALIST PLANETARY ENGINE MONOLITH (ZERO LEFT OVERHANG, CRISP VERTICAL FLUTING!) ===
  const monolith = new THREE.Group();
  monolith.name = 'stage3EngineMonolith2450';
  monolith.frustumCulled = false;
  // Keep the shaft and its buttresses on the left shoulder of the fly-by.
  monolith.position.set(46, 0, 28);
  parent.add(monolith);

  const lowerBase = new THREE.Mesh(new THREE.CylinderGeometry(32, 56, 140, 4, 1).rotateY(Math.PI / 4), darkBrutalist);
  lowerBase.position.set(16, 138, -1105);
  lowerBase.rotation.z = .04;
  lowerBase.frustumCulled = false;
  monolith.add(lowerBase);

  const upperTower = new THREE.Mesh(new THREE.CylinderGeometry(12, 26, 200, 4, 1).rotateY(Math.PI / 4), darkBrutalist);
  upperTower.position.set(16, 290, -1104);
  upperTower.rotation.z = .04;
  upperTower.frustumCulled = false;
  monolith.add(upperTower);

  // Crisp alternating dark-shadow / light-steel battered vertical brutalist pilasters flush on front (-Z) face!
  for (const dx of [-11, 0, 11]) {
    const ribLow = new THREE.Mesh(new THREE.BoxGeometry(3.8, 136, 5.2), ribHighlight);
    ribLow.position.set(16 + dx * 1.12, 140, -1139);
    ribLow.rotation.set(.12, 0, .04);
    ribLow.frustumCulled = false;
    monolith.add(ribLow);

    const slotLow = new THREE.Mesh(new THREE.BoxGeometry(2.8, 136, 4.6), ribShadow);
    slotLow.position.set(16 + dx * 1.12 + 3.4, 140, -1139.2);
    slotLow.rotation.set(.12, 0, .04);
    slotLow.frustumCulled = false;
    monolith.add(slotLow);

    const ribHigh = new THREE.Mesh(new THREE.BoxGeometry(2.8, 188, 4.4), ribHighlight);
    ribHigh.position.set(16 + dx * .70, 286, -1122);
    ribHigh.rotation.set(.05, 0, .04);
    ribHigh.frustumCulled = false;
    monolith.add(ribHigh);

    const slotHigh = new THREE.Mesh(new THREE.BoxGeometry(2.2, 188, 4.0), ribShadow);
    slotHigh.position.set(16 + dx * .70 + 2.6, 286, -1122.2);
    slotHigh.rotation.set(.05, 0, .04);
    slotHigh.frustumCulled = false;
    monolith.add(slotHigh);
  }

  // Strictly lower-right stepped buttress shoulders (softly tapered outer shoulder, stepping cleanly outward ONLY at bottom!)
  const rightButtressA = new THREE.Mesh(new THREE.CylinderGeometry(10, 24, 98, 4, 1).rotateY(Math.PI / 4), midBrutalist);
  rightButtressA.position.set(-14, 130, -1108);
  rightButtressA.rotation.z = -.06;
  rightButtressA.frustumCulled = false;
  monolith.add(rightButtressA);

  const rightButtressB = new THREE.Mesh(new THREE.CylinderGeometry(9, 18, 62, 4, 1).rotateY(Math.PI / 4), midBrutalist);
  rightButtressB.position.set(-34, 110, -1110);
  rightButtressB.rotation.z = -.07;
  rightButtressB.frustumCulled = false;
  monolith.add(rightButtressB);

  // === 3. BRIGHT SILVERY-GREY TURBULENT VOLUMETRIC BILLOWING STORM CLOUDS (100% FEATHERED — ZERO CARD SEAMS!) ===
  const cloudTexA = createStormCloudTexture(0.0, 0.0);
  const cloudTexB = createStormCloudTexture(3.7, 0.25);
  const cloudTexC = createStormCloudTexture(7.4, 0.50);
  const textures = [cloudTexA, cloudTexB, cloudTexC];
  const rnd = random(882714);
  const clouds = [];

  for (let i = 0; i < 48; i++) {
    const z = -770 - rnd() * 170;
    const u = (z - (-770)) / (-170);
    const camRefY = lerp(116, 152, u);
    const x = 16 + (rnd() - .5) * 290;
    const y = camRefY + (rnd() - .5) * 115;
    // Keep clean cloud-break opening at lower-right (x < -54) AND clear foreground over organic left cliff!
    if (z < -835 && x < -48 && y < 162) continue;
    if (z < -885 && x > 42 && y < 176) continue;
    const sx = 125 + rnd() * 165;
    const sy = 75 + rnd() * 98;
    const mat = new THREE.SpriteMaterial({
      map: textures[i % 3],
      color: i % 3 === 2 ? 0x738ca4 : i % 3 === 1 ? 0xa5bacd : 0xd6e4f0,
      transparent: true,
      opacity: .50 + rnd() * .26,
      depthWrite: false,
      fog: false,
    });
    const sprite = new THREE.Sprite(mat);
    sprite.position.set(x, y, z);
    sprite.scale.set(sx, sy, 1);
    sprite.frustumCulled = false;
    parent.add(sprite);
    clouds.push({
      sprite, baseX: x, baseY: y, baseOpacity: mat.opacity,
      driftX: (rnd() - .5) * 10.5, driftY: (rnd() - .5) * 3.5, seed: rnd() * TAU,
      layer: 'bank',
    });
  }

  // Soft edge-blending wisps hugging the lower-right mountain's inner contour (x=-48..-16) so ZERO hard terrain beak!
  for (let i = 0; i < 6; i++) {
    const z = -958 + i * 9;
    const x = -46 + (i % 3) * 14;
    const y = 96 + (i % 2) * 24;
    const mat = new THREE.SpriteMaterial({
      map: textures[i % 3],
      color: i % 2 ? 0xa9bece : 0x7d96ae,
      transparent: true,
      opacity: .48 + (i % 3) * .08,
      depthWrite: false,
      fog: false,
    });
    const sprite = new THREE.Sprite(mat);
    sprite.position.set(x, y, z);
    sprite.scale.set(86 + i * 8, 56 + i * 5, 1);
    sprite.frustumCulled = false;
    parent.add(sprite);
    clouds.push({
      sprite, baseX: x, baseY: y, baseOpacity: mat.opacity,
      driftX: (rnd() - .5) * 7.0, driftY: (rnd() - .5) * 2.5, seed: rnd() * TAU,
      layer: 'backdrop2355',
    });
  }

  for (let i = 0; i < 28; i++) {
    const isShoulderVeil = i < 5;
    const z = isShoulderVeil ? (-978 - rnd() * 16) : (-892 - rnd() * 44);
    const x = isShoulderVeil ? (52 + rnd() * 68) : (-110 + rnd() * 240);
    const y = isShoulderVeil ? (116 + rnd() * 44) : (164 + (rnd() - .25) * 80);
    if (!isShoulderVeil && x < -48 && y < 162) continue;
    const sx = isShoulderVeil ? (88 + rnd() * 64) : (155 + rnd() * 180);
    const sy = isShoulderVeil ? (48 + rnd() * 38) : (92 + rnd() * 105);
    const mat = new THREE.SpriteMaterial({
      map: textures[(i + 1) % 3],
      color: isShoulderVeil ? 0x9bb2c6 : (i % 2 === 0 ? 0x6c86a0 : 0xc6d7e6),
      transparent: true,
      opacity: isShoulderVeil ? (.14 + rnd() * .08) : (.48 + rnd() * .22),
      depthWrite: false,
      fog: false,
    });
    const sprite = new THREE.Sprite(mat);
    sprite.position.set(x, y, z);
    sprite.scale.set(sx, sy, 1);
    sprite.frustumCulled = false;
    parent.add(sprite);
    clouds.push({
      sprite, baseX: x, baseY: y, baseOpacity: mat.opacity,
      driftX: (rnd() - .5) * 9.0, driftY: (rnd() - .5) * 3.0, seed: rnd() * TAU,
      layer: 'backdrop2355',
    });
  }

  // Strictly z ∈ [-1096, -1064]: 100% BEHIND 23.55s camera (z=-1042) -> ZERO near-lens seam at 23.55s, cleanly veils behind 24.55s monolith (z=-1105)!
  for (let i = 0; i < 34; i++) {
    const z = -1064 - rnd() * 32;
    const x = -140 + rnd() * 330;
    const y = 175 + (rnd() - .42) * 155;
    const sx = 185 + rnd() * 195;
    const sy = 110 + rnd() * 115;
    const mat = new THREE.SpriteMaterial({
      map: textures[i % 3],
      color: i % 3 === 0 ? 0x92a9be : 0xd6e3ee,
      transparent: true,
      opacity: .62 + rnd() * .24,
      depthWrite: false,
      fog: false,
    });
    const sprite = new THREE.Sprite(mat);
    sprite.position.set(x, y, z);
    sprite.scale.set(sx, sy, 1);
    sprite.frustumCulled = false;
    parent.add(sprite);
    clouds.push({
      sprite, baseX: x, baseY: y, baseOpacity: mat.opacity,
      driftX: (rnd() - .5) * 11.0, driftY: (rnd() - .5) * 3.8, seed: rnd() * TAU,
      layer: 'monolithBack',
    });
  }

  for (let i = 0; i < 24; i++) {
    const z = -1140 - rnd() * 76;
    const x = -95 + rnd() * 225;
    const y = 152 + rnd() * 110;
    const sx = 135 + rnd() * 155;
    const sy = 75 + rnd() * 92;
    const mat = new THREE.SpriteMaterial({
      map: textures[(i + 2) % 3],
      color: i % 2 === 0 ? 0xb4c7d8 : 0xdbe6f0,
      transparent: true,
      opacity: .26 + rnd() * .16,
      depthWrite: false,
      fog: false,
    });
    const sprite = new THREE.Sprite(mat);
    sprite.position.set(x, y, z);
    sprite.scale.set(sx, sy, 1);
    sprite.frustumCulled = false;
    parent.add(sprite);
    clouds.push({
      sprite, baseX: x, baseY: y, baseOpacity: mat.opacity,
      driftX: (rnd() - .5) * 12.5, driftY: (rnd() - .5) * 3.5, seed: rnd() * TAU,
      layer: 'monolithFront',
    });
  }

  return clouds;
}

export function buildStage3Collar(parent) {
  buildStage3Armor(parent);
  const clouds = buildPhase5BrutalistMonolithsAndClouds(parent);
  const localToEye = new THREE.Matrix4();
  const cloudCenter = v(0, 0, 0);

  return (t, camera) => {
    const bankSurge = smooth(22.32, 23.02, t) * (1 - .55 * smooth(23.25, 23.85, t));
    const nearFade = smooth(23.58, 23.83, t);
    if (nearFade > 0) localToEye.multiplyMatrices(camera.matrixWorldInverse, parent.matrixWorld);
    for (const cl of clouds) {
      cl.sprite.position.set(
        cl.baseX + Math.sin(cl.seed + t * .44) * cl.driftX,
        cl.baseY + Math.cos(cl.seed + t * .33) * cl.driftY,
        cl.sprite.position.z
      );
      if (cl.layer === 'bank') {
        cl.sprite.material.opacity = cl.baseOpacity * (.32 + .88 * bankSurge);
      } else if (cl.layer === 'backdrop2355') {
        cl.sprite.material.opacity = cl.baseOpacity * (.55 + .45 * smooth(22.9, 23.5, t));
      } else if (cl.layer === 'monolithBack') {
        cl.sprite.material.opacity = cl.baseOpacity * (.50 + .50 * smooth(23.5, 24.3, t));
      } else {
        cl.sprite.material.opacity = cl.baseOpacity * (.32 + .68 * smooth(23.8, 24.45, t));
      }
      if (nearFade > 0) {
        const depth = -cloudCenter.copy(cl.sprite.position).applyMatrix4(localToEye).z;
        cl.sprite.material.opacity *= lerp(1, smooth(15, 150, depth), nearFade);
      }
    }
  };
}
