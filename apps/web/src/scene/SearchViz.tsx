import { useFrame } from '@react-three/fiber'
import { useEffect, useMemo, useRef } from 'react'
import * as THREE from 'three'
import { LineMaterial } from 'three/addons/lines/LineMaterial.js'
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js'
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js'
import { BALL_RADIUS as R, TABLE_DIMS, type Ball, type TableSize } from '../api/types'
import { toWorld } from './coords'

/**
 * While the engine searches, the table shows what searching *looks* like: stroke after stroke
 * fans out from the cue ball, banks off the cushions and, where it meets a ball, sends a gold
 * trace of where that ball would go. Each trace glows and fades like a long-exposure light trail.
 * (Illustrative geometry computed here, not the server's simulations.)
 */

const MAX_RAYS = 30
const SEGS = 5 // per ray: up to 3 cue-ball legs + 1-2 object-ball legs
const LIFE = 0.95 // seconds a trace stays visible
const SPAWN_EVERY = 0.05
const LIFT = 0.004

const CUE_COL = new THREE.Color(1.0, 1.0, 1.0)
const OBJ_COL = new THREE.Color(1.0, 0.79, 0.3)

type P = [number, number]
interface Trace {
  born: number
  segs: { a: P; b: P; obj: boolean; i0: number; i1: number }[] // i0/i1: brightness at each end
  hit: number // index of the ball it reached, or -1
}

/** First positive t where a ray (o + t d) reaches distance 2R from c, or Infinity. */
function hitBall(o: P, d: P, c: P): number {
  const ox = o[0] - c[0]
  const oy = o[1] - c[1]
  const b = ox * d[0] + oy * d[1]
  const cc = ox * ox + oy * oy - 4 * R * R
  const disc = b * b - cc
  if (disc < 0) return Infinity
  const t = -b - Math.sqrt(disc)
  return t > 1e-4 ? t : Infinity
}

/** t to the cushion line along d, and which axis bounces. */
function hitRail(o: P, d: P, w: number, l: number): { t: number; axis: 0 | 1 } {
  const tx = d[0] > 0 ? (w - R - o[0]) / d[0] : d[0] < 0 ? (R - o[0]) / d[0] : Infinity
  const ty = d[1] > 0 ? (l - R - o[1]) / d[1] : d[1] < 0 ? (R - o[1]) / d[1] : Infinity
  return tx < ty ? { t: Math.max(0, tx), axis: 0 } : { t: Math.max(0, ty), axis: 1 }
}

function trace(cue: P, others: P[], w: number, l: number, angle: number, now: number): Trace {
  const segs: Trace['segs'] = []
  let hit = -1
  let o: P = [cue[0], cue[1]]
  let d: P = [Math.cos(angle), Math.sin(angle)]
  for (let leg = 0; leg < 2; leg++) {
    const rail = hitRail(o, d, w, l)
    let best = rail.t
    let ball = -1
    others.forEach((c, i) => {
      const t = hitBall(o, d, c)
      if (t < best) {
        best = t
        ball = i
      }
    })
    const p: P = [o[0] + d[0] * best, o[1] + d[1] * best]
    segs.push({ a: o, b: p, obj: false, i0: leg === 0 ? 1 : 0.45, i1: leg === 0 ? 0.45 : 0.08 })
    if (ball >= 0) {
      hit = ball
      // the object ball leaves along the line of centres; follow it to a cushion and one bounce
      const c = others[ball]
      let od: P = [c[0] - p[0], c[1] - p[1]]
      const n = Math.hypot(od[0], od[1]) || 1
      od = [od[0] / n, od[1] / n]
      let oo: P = c
      for (let k = 0; k < 2; k++) {
        const r = hitRail(oo, od, w, l)
        const q: P = [oo[0] + od[0] * r.t, oo[1] + od[1] * r.t]
        segs.push({ a: oo, b: q, obj: true, i0: k === 0 ? 1 : 0.5, i1: k === 0 ? 0.5 : 0.05 })
        oo = q
        od = r.axis === 0 ? [-od[0], od[1]] : [od[0], -od[1]]
      }
      break
    }
    o = p
    d = rail.axis === 0 ? [-d[0], d[1]] : [d[0], -d[1]]
  }
  return { born: now, segs, hit }
}

export function SearchViz({ balls, size }: { balls: Ball[]; size: TableSize }) {
  const { w, l } = TABLE_DIMS[size]
  const cue = balls.find((b) => b.id === 0)
  const others = useMemo<P[]>(() => balls.filter((b) => b.id !== 0).map((b) => [b.x, b.y]), [balls])
  const traces = useRef<Trace[]>([])
  const lastSpawn = useRef(0)
  const sweep = useRef(Math.random() * Math.PI * 2)
  const pulse = useRef<THREE.Mesh>(null)
  const flashes = useRef<(THREE.Mesh | null)[]>([])

  const { line, positions, colors } = useMemo(() => {
    const geo = new LineSegmentsGeometry()
    const n = MAX_RAYS * SEGS * 2
    const positions = new Float32Array(n * 3)
    const colors = new Float32Array(n * 3)
    geo.setPositions(positions)
    geo.setColors(colors)
    const mat = new LineMaterial({
      vertexColors: true, worldUnits: true, linewidth: 0.0035, transparent: true,
      blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false,
    })
    const line = new LineSegments2(geo, mat)
    line.frustumCulled = false
    line.renderOrder = 2
    return { line, positions, colors }
  }, [])

  useEffect(() => () => {
    line.geometry.dispose()
    ;(line.material as LineMaterial).dispose()
  }, [line])

  useFrame(({ clock, size: view, gl }) => {
    if (!cue) return
    const dpr = gl.getPixelRatio()
    ;(line.material as LineMaterial).resolution.set(view.width * dpr, view.height * dpr)
    const now = clock.elapsedTime
    // spawn: a sweeping fan plus a little randomness, like a search converging
    while (now - lastSpawn.current > SPAWN_EVERY) {
      lastSpawn.current = lastSpawn.current === 0 ? now : lastSpawn.current + SPAWN_EVERY
      sweep.current += 0.47 + Math.random() * 0.2
      const ang = sweep.current + (Math.random() - 0.5) * 0.6
      traces.current.push(trace([cue.x, cue.y], others, w, l, ang, now))
      if (traces.current.length > MAX_RAYS) traces.current.shift()
    }
    traces.current = traces.current.filter((t) => now - t.born < LIFE)

    let v = 0
    for (const tr of traces.current) {
      const age = (now - tr.born) / LIFE
      const fade = Math.pow(1 - age, 1.6) * Math.min(1, age * 12) // quick ignite, long tail
      for (const s of tr.segs) {
        const A = toWorld(s.a[0], s.a[1], LIFT, size)
        const B = toWorld(s.b[0], s.b[1], LIFT, size)
        const col = s.obj ? OBJ_COL : CUE_COL
        const k = fade * (s.obj ? 0.95 : 0.6)
        positions.set(A, v * 3)
        positions.set(B, v * 3 + 3)
        colors[v * 3] = col.r * k * s.i0
        colors[v * 3 + 1] = col.g * k * s.i0
        colors[v * 3 + 2] = col.b * k * s.i0
        colors[v * 3 + 3] = col.r * k * s.i1
        colors[v * 3 + 4] = col.g * k * s.i1
        colors[v * 3 + 5] = col.b * k * s.i1
        v += 2
      }
    }
    // collapse unused segments
    positions.fill(0, v * 3)
    colors.fill(0, v * 3)
    const geo = line.geometry as LineSegmentsGeometry
    geo.setPositions(positions)
    geo.setColors(colors)

    // a soft glow on each ball a stroke just reached
    const glow = new Array(others.length).fill(0)
    for (const tr of traces.current) {
      if (tr.hit < 0) continue
      const age = (now - tr.born) / LIFE
      glow[tr.hit] = Math.max(glow[tr.hit], Math.pow(1 - age, 2))
    }
    flashes.current.forEach((m, i) => {
      if (!m) return
      const g = glow[i] ?? 0
      m.visible = g > 0.02
      ;(m.material as THREE.MeshBasicMaterial).opacity = 0.5 * g
      m.scale.setScalar(1 + 0.35 * (1 - g))
    })

    if (pulse.current) {
      const k = (now * 0.9) % 1
      pulse.current.scale.setScalar(1 + k * 5)
      ;(pulse.current.material as THREE.MeshBasicMaterial).opacity = 0.55 * (1 - k)
    }
  })

  if (!cue) return null
  return (
    <group>
      <primitive object={line} />
      {others.map((c, i) => (
        <mesh key={i} ref={(m) => { flashes.current[i] = m }} position={toWorld(c[0], c[1], 0.0025, size)} rotation={[-Math.PI / 2, 0, 0]}
          visible={false} renderOrder={2}>
          <ringGeometry args={[R * 1.1, R * 1.75, 40]} />
          <meshBasicMaterial color="#ffd27a" transparent opacity={0} depthWrite={false} toneMapped={false} blending={THREE.AdditiveBlending} />
        </mesh>
      ))}
      {/* a sonar-like pulse from the cue ball */}
      <mesh ref={pulse} position={toWorld(cue.x, cue.y, 0.002, size)} rotation={[-Math.PI / 2, 0, 0]} renderOrder={2}>
        <ringGeometry args={[R * 1.15, R * 1.3, 48]} />
        <meshBasicMaterial color="#ffffff" transparent opacity={0.5} depthWrite={false} toneMapped={false} />
      </mesh>
    </group>
  )
}
