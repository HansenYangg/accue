import { useFrame } from '@react-three/fiber'
import { useMemo, useRef } from 'react'
import * as THREE from 'three'
import { BALL_RADIUS as R, type Ball, type Shot, type TableSize } from '../api/types'
import { toWorld } from './coords'
import { PRE_ROLL, usePlayback } from './playback'
import { woodVariant } from './textures'

const LENGTH = 1.47

// easing
const easeOutCubic = (k: number) => 1 - Math.pow(1 - k, 3)
const easeInOutSine = (k: number) => -(Math.cos(Math.PI * k) - 1) / 2
const easeInQuad = (k: number) => k * k
const clamp01 = (k: number) => Math.min(1, Math.max(0, k))

/** Distance of the tip behind the contact point over the stroke timeline (t < 0 = pre-roll). */
function stroke(t: number, back: number): { gap: number; alpha: number } {
  const t0 = -PRE_ROLL
  if (t < t0 + 0.5) {
    const k = easeOutCubic(clamp01((t - t0) / 0.5))
    return { gap: 0.4 - 0.34 * k, alpha: k }
  }
  if (t < -0.38) {
    const k = easeInOutSine(clamp01((t - (t0 + 0.5)) / (-0.38 - (t0 + 0.5))))
    return { gap: 0.06 + (back - 0.06) * k, alpha: 1 }
  }
  if (t < 0) {
    const k = easeInQuad(clamp01((t + 0.38) / 0.38))
    return { gap: back * (1 - k), alpha: 1 }
  }
  // follow through, then fade away so the replay owns the screen
  const k = clamp01(t / 0.25)
  return { gap: -0.045 * easeOutCubic(k), alpha: 1 - clamp01((t - 0.35) / 0.4) }
}

export function CueStick({ shot, balls, size }: { shot: Shot; balls: Ball[]; size: TableSize }) {
  const group = useRef<THREE.Group>(null)
  const mats = useRef<THREE.Material[]>([])
  const cue = balls.find((b) => b.id === 0)

  const parts = useMemo(() => {
    const lathe = (pts: [number, number][]) => new THREE.LatheGeometry(pts.map(([r, y]) => new THREE.Vector2(r, y)), 28)
    const seg = (r0: number, r1: number, y0: number, y1: number) => lathe([[0, y0], [r0, y0], [r1, y1], [0, y1]])
    const m = (o: THREE.MeshPhysicalMaterialParameters) => {
      const mm = new THREE.MeshPhysicalMaterial({ transparent: true, ...o })
      mats.current.push(mm)
      return mm
    }
    mats.current = []
    return [
      { g: seg(0.0062, 0.0064, 0, 0.011), m: m({ color: '#2a5fa8', roughness: 0.9 }) }, // chalked tip
      { g: seg(0.0064, 0.0065, 0.011, 0.036), m: m({ color: '#f1ece0', roughness: 0.35, clearcoat: 0.6 }) }, // ferrule
      { g: seg(0.0065, 0.0105, 0.036, 0.73), m: m({ color: '#e6cfa3', roughness: 0.4, clearcoat: 0.8, clearcoatRoughness: 0.15 }) }, // maple shaft
      { g: seg(0.0108, 0.0108, 0.73, 0.75), m: m({ color: '#d8d8d8', metalness: 1, roughness: 0.2 }) }, // joint
      { g: seg(0.0108, 0.0122, 0.75, 1.02), m: m({ map: woodVariant('ebony'), roughness: 0.3, clearcoat: 1, clearcoatRoughness: 0.08 }) }, // forearm
      { g: seg(0.0123, 0.0128, 1.02, 1.3), m: m({ color: '#1b1d22', roughness: 0.85 }) }, // linen wrap
      { g: seg(0.0129, 0.0145, 1.3, LENGTH - 0.01), m: m({ map: woodVariant('ebony'), roughness: 0.3, clearcoat: 1 }) }, // butt sleeve
      { g: seg(0.0145, 0.014, LENGTH - 0.01, LENGTH), m: m({ color: '#0a0a0a', roughness: 0.6 }) }, // bumper
    ]
  }, [])

  const frame = useMemo(() => {
    if (!cue) return null
    const C = new THREE.Vector3(...toWorld(cue.x, cue.y, R, size))
    const phi = THREE.MathUtils.degToRad(shot.params.phi_deg)
    // stroke direction: table frame (cos phi, sin phi) -> world (X = dy, Z = dx)
    const d = new THREE.Vector3(Math.sin(phi), 0, Math.cos(phi)).normalize()
    const up = new THREE.Vector3(0, 1, 0)
    const right = new THREE.Vector3().crossVectors(d, up).normalize()
    const a = shot.params.tip_a * R
    const b = shot.params.tip_b * R
    const depth = Math.sqrt(Math.max(0, R * R - a * a - b * b))
    const contact = C.clone().addScaledVector(d, -depth).addScaledVector(right, a).addScaledVector(up, b)
    const th = THREE.MathUtils.degToRad(Math.max(shot.params.elevation_deg, 2.5)) // a real stroke is never perfectly level
    const axis = d.clone().multiplyScalar(-Math.cos(th)).addScaledVector(up, Math.sin(th)).normalize()
    const q = new THREE.Quaternion().setFromUnitVectors(up, axis)
    const back = 0.12 + 0.03 * shot.cues.speed_level
    return { contact, axis, q, back }
  }, [cue, shot, size])

  useFrame(() => {
    const g = group.current
    if (!g || !frame) return
    const t = usePlayback.getState().t
    const { gap, alpha } = stroke(t, frame.back)
    g.visible = alpha > 0.01
    g.position.copy(frame.contact).addScaledVector(frame.axis, gap)
    g.quaternion.copy(frame.q)
    mats.current.forEach((m) => (m.opacity = alpha))
  })

  if (!frame) return null
  return (
    <group ref={group}>
      {parts.map((p, i) => (
        <mesh key={i} geometry={p.g} material={p.m} castShadow />
      ))}
    </group>
  )
}
