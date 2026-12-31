import * as THREE from 'three'
import { BALL_COLORS, ballColor } from '../api/types'

const cache = new Map<string, THREE.Texture>()

function canvas(w: number, h: number) {
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  return [c, c.getContext('2d')!] as const
}

function rng(seed: number) {
  let s = seed >>> 0 || 1
  return () => {
    s ^= s << 13
    s ^= s >>> 17
    s ^= s << 5
    return (s >>> 0) / 4294967296
  }
}

/** Equirectangular ball texture: stripe band at the equator, number circles, cue-ball dots. */
export function ballTexture(id: number, colour?: string | null): THREE.Texture {
  const key = `ball-${id}-${colour ?? ''}`
  const hit = cache.get(key)
  if (hit) return hit
  const W = 1024
  const H = 512
  const [c, g] = canvas(W, H)
  const ivory = '#f4f1ea'
  const color = colour ? ballColor(id, colour) : BALL_COLORS[id <= 8 ? id : id - 8]
  g.fillStyle = id > 8 ? ivory : color
  g.fillRect(0, 0, W, H)
  if (id > 8) {
    g.fillStyle = color
    g.fillRect(0, H * 0.3, W, H * 0.4)
  }
  if (id === 0) {
    // a few subtle dots so you can see the cue ball roll and spin
    g.fillStyle = '#c0392b'
    for (const [u, v] of [[0.0, 0.5], [0.25, 0.5], [0.5, 0.5], [0.75, 0.5], [0.125, 0.15], [0.625, 0.85]]) {
      g.beginPath()
      g.ellipse(u * W, v * H, 9, 9, 0, 0, Math.PI * 2)
      g.fill()
    }
  } else {
    for (const u of [0.25, 0.75]) {
      const cx = u * W
      const cy = H / 2
      g.fillStyle = ivory
      g.beginPath()
      g.ellipse(cx, cy, 62, 62, 0, 0, Math.PI * 2)
      g.fill()
      g.fillStyle = '#16161a'
      g.font = `600 ${id >= 10 ? 66 : 76}px Geist, system-ui, sans-serif`
      g.textAlign = 'center'
      g.textBaseline = 'middle'
      g.fillText(String(id), cx, cy + 4)
      if (id === 6 || id === 9) {
        g.fillRect(cx - 18, cy + 40, 36, 5) // underline so 6 and 9 read correctly
      }
    }
  }
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.anisotropy = 8
  cache.set(key, tex)
  return tex
}

/** Fine woven-felt noise, used as bump map and subtle colour variation on the cloth. */
export function feltTexture(): THREE.Texture {
  const hit = cache.get('felt')
  if (hit) return hit
  const S = 512
  const [c, g] = canvas(S, S)
  const img = g.createImageData(S, S)
  const rand = rng(7)
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const weave = ((x + y) % 4 < 2 ? 6 : -6) + ((x - y + 1024) % 6 < 3 ? 4 : -4)
      const v = 128 + weave + (rand() - 0.5) * 70
      const i = (y * S + x) * 4
      img.data[i] = img.data[i + 1] = img.data[i + 2] = v
      img.data[i + 3] = 255
    }
  }
  g.putImageData(img, 0, 0)
  const tex = new THREE.CanvasTexture(c)
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping
  tex.repeat.set(10, 5)
  cache.set('felt', tex)
  return tex
}

/** Procedural walnut grain. */
export function woodTexture(): THREE.Texture {
  const hit = cache.get('wood')
  if (hit) return hit
  const W = 1024
  const H = 256
  const [c, g] = canvas(W, H)
  const rand = rng(11)
  const grad = g.createLinearGradient(0, 0, 0, H)
  grad.addColorStop(0, '#3a2114')
  grad.addColorStop(0.5, '#4a2a18')
  grad.addColorStop(1, '#341d11')
  g.fillStyle = grad
  g.fillRect(0, 0, W, H)
  for (let i = 0; i < 140; i++) {
    const y0 = rand() * H
    const amp = 2 + rand() * 6
    const freq = 0.004 + rand() * 0.01
    const phase = rand() * Math.PI * 2
    g.strokeStyle = `rgba(${rand() < 0.5 ? '20,10,5' : '110,70,40'},${0.08 + rand() * 0.18})`
    g.lineWidth = 0.6 + rand() * 1.8
    g.beginPath()
    for (let x = 0; x <= W; x += 8) {
      const y = y0 + Math.sin(x * freq + phase) * amp + Math.sin(x * freq * 3.1 + phase) * amp * 0.3
      if (x === 0) g.moveTo(x, y)
      else g.lineTo(x, y)
    }
    g.stroke()
  }
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping
  tex.repeat.set(2, 1)
  tex.anisotropy = 8
  cache.set('wood', tex)
  return tex
}

/** Dark oiled hardwood planks for the floor. */
export function floorTexture(): THREE.Texture {
  const hit = cache.get('floor')
  if (hit) return hit
  const S = 1024
  const [c, g] = canvas(S, S)
  const rand = rng(23)
  const planks = 8
  const ph = S / planks
  for (let p = 0; p < planks; p++) {
    let x = -rand() * S
    while (x < S) {
      const len = S * (0.5 + rand() * 0.6)
      const tone = 38 + rand() * 22
      g.fillStyle = `rgb(${tone * 1.15},${tone * 0.82},${tone * 0.55})`
      g.fillRect(x, p * ph, len, ph)
      for (let i = 0; i < 26; i++) {
        const y = p * ph + rand() * ph
        g.strokeStyle = `rgba(${rand() < 0.5 ? '15,8,4' : '120,80,45'},${0.06 + rand() * 0.12})`
        g.lineWidth = 0.5 + rand() * 1.5
        g.beginPath()
        g.moveTo(x, y)
        for (let k = 0; k <= len; k += 32) g.lineTo(x + k, y + Math.sin((x + k) * 0.01 + i) * 2)
        g.stroke()
      }
      g.fillStyle = 'rgba(0,0,0,0.55)'
      g.fillRect(x, p * ph, 2, ph) // butt joint
      x += len
    }
    g.fillStyle = 'rgba(0,0,0,0.6)'
    g.fillRect(0, p * ph, S, 2) // plank seam
  }
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping
  tex.repeat.set(5, 5)
  tex.anisotropy = 8
  cache.set('floor', tex)
  return tex
}

/** Felt normal map derived from the weave height field (gives the cloth real micro-relief). */
export function feltNormal(): THREE.Texture {
  const hit = cache.get('felt-n')
  if (hit) return hit
  const S = 512
  const [c, g] = canvas(S, S)
  const rand = rng(41)
  const h = new Float32Array(S * S)
  for (let y = 0; y < S; y++)
    for (let x = 0; x < S; x++) {
      const weave = Math.sin(x * 1.6) * Math.sin(y * 1.6) * 0.35 + Math.sin((x + y) * 0.8) * 0.15
      h[y * S + x] = weave + (rand() - 0.5) * 0.9
    }
  const img = g.createImageData(S, S)
  for (let y = 0; y < S; y++)
    for (let x = 0; x < S; x++) {
      const dx = h[y * S + ((x + 1) % S)] - h[y * S + ((x - 1 + S) % S)]
      const dy = h[((y + 1) % S) * S + x] - h[((y - 1 + S) % S) * S + x]
      const nx = -dx * 0.5, ny = -dy * 0.5, nz = 1
      const len = Math.hypot(nx, ny, nz)
      const i = (y * S + x) * 4
      img.data[i] = ((nx / len) * 0.5 + 0.5) * 255
      img.data[i + 1] = ((ny / len) * 0.5 + 0.5) * 255
      img.data[i + 2] = ((nz / len) * 0.5 + 0.5) * 255
      img.data[i + 3] = 255
    }
  g.putImageData(img, 0, 0)
  const tex = new THREE.CanvasTexture(c)
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping
  tex.repeat.set(14, 7)
  cache.set('felt-n', tex)
  return tex
}

export type WoodKind = 'walnut' | 'ebony' | 'oak'
const WOOD_TONES: Record<WoodKind, [string, string, string, string, string]> = {
  // gradient top/mid/bottom, dark grain, light grain
  walnut: ['#3a2114', '#4a2a18', '#341d11', '20,10,5', '110,70,40'],
  ebony: ['#141011', '#1b1516', '#0f0b0b', '0,0,0', '70,55,50'],
  oak: ['#7a5430', '#8b6238', '#6a4626', '50,30,15', '170,125,80'],
}

/** Procedural wood grain in a few species (material variants). */
export function woodVariant(kind: WoodKind): THREE.Texture {
  const key = `wood-${kind}`
  const hit = cache.get(key)
  if (hit) return hit
  const [t, m, b, dark, light] = WOOD_TONES[kind]
  const W = 1024
  const H = 256
  const [c, g] = canvas(W, H)
  const rand = rng(11 + kind.length)
  const grad = g.createLinearGradient(0, 0, 0, H)
  grad.addColorStop(0, t)
  grad.addColorStop(0.5, m)
  grad.addColorStop(1, b)
  g.fillStyle = grad
  g.fillRect(0, 0, W, H)
  for (let i = 0; i < 170; i++) {
    const y0 = rand() * H
    const amp = 2 + rand() * 6
    const freq = 0.004 + rand() * 0.01
    const phase = rand() * Math.PI * 2
    g.strokeStyle = `rgba(${rand() < 0.55 ? dark : light},${0.07 + rand() * 0.18})`
    g.lineWidth = 0.6 + rand() * 1.8
    g.beginPath()
    for (let x = 0; x <= W; x += 8) {
      const y = y0 + Math.sin(x * freq + phase) * amp + Math.sin(x * freq * 3.1 + phase) * amp * 0.3
      if (x === 0) g.moveTo(x, y)
      else g.lineTo(x, y)
    }
    g.stroke()
  }
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping
  tex.repeat.set(2, 1)
  tex.anisotropy = 8
  cache.set(key, tex)
  return tex
}

/**
 * Soft shadow of a ball under broad overhead studio light: a dark contact ring where the ball
 * touches the cloth, fading through a penumbra out to ~2 radii. Greyscale, for use as an alphaMap.
 */
export function ballShadowTexture(): THREE.Texture {
  const hit = cache.get('ball-shadow')
  if (hit) return hit
  const S = 128
  const [c, g] = canvas(S, S)
  const img = g.createImageData(S, S)
  const ss = (e0: number, e1: number, v: number) => {
    const t = Math.min(1, Math.max(0, (v - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)
  }
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      // radius in ball radii (the plane spans 2.2 R each way)
      const r = (Math.hypot(x + 0.5 - S / 2, y + 0.5 - S / 2) / (S / 2)) * 2.2
      const contact = 0.78 * (1 - ss(0.45, 1.08, r)) // dark ring hugging the base of the ball
      const umbra = 0.32 * (1 - ss(0.85, 2.15, r)) // soft spread of the overhead light's shadow
      const i = (y * S + x) * 4
      // alphaMap is read from the green channel
      img.data[i] = img.data[i + 1] = img.data[i + 2] = Math.min(255, Math.max(contact, umbra) * 255)
      img.data[i + 3] = 255
    }
  }
  g.putImageData(img, 0, 0)
  const tex = new THREE.CanvasTexture(c)
  cache.set('ball-shadow', tex)
  return tex
}

/** Smooth tileable value noise (dye and brushing variation in the cloth). */
export function mottleTexture(): THREE.Texture {
  const hit = cache.get('mottle')
  if (hit) return hit
  const S = 256
  const [c, g] = canvas(S, S)
  const img = g.createImageData(S, S)
  const rand = rng(23)
  const grid = (n: number) => Array.from({ length: n * n }, () => rand())
  const octaves = [
    { n: 4, a: 0.5 },
    { n: 8, a: 0.3 },
    { n: 16, a: 0.2 },
  ].map((o) => ({ ...o, v: grid(o.n) }))
  const smooth = (t: number) => t * t * (3 - 2 * t)
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      let v = 0
      for (const o of octaves) {
        const fx = (x / S) * o.n
        const fy = (y / S) * o.n
        const x0 = Math.floor(fx) % o.n
        const y0 = Math.floor(fy) % o.n
        const x1 = (x0 + 1) % o.n
        const y1 = (y0 + 1) % o.n
        const sx = smooth(fx - Math.floor(fx))
        const sy = smooth(fy - Math.floor(fy))
        const a = o.v[y0 * o.n + x0] + (o.v[y0 * o.n + x1] - o.v[y0 * o.n + x0]) * sx
        const b = o.v[y1 * o.n + x0] + (o.v[y1 * o.n + x1] - o.v[y1 * o.n + x0]) * sx
        v += (a + (b - a) * sy) * o.a
      }
      const i = (y * S + x) * 4
      img.data[i] = img.data[i + 1] = img.data[i + 2] = v * 255
      img.data[i + 3] = 255
    }
  }
  g.putImageData(img, 0, 0)
  const tex = new THREE.CanvasTexture(c)
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping
  cache.set('mottle', tex)
  return tex
}
