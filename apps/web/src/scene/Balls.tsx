import { useFrame, type ThreeEvent } from '@react-three/fiber'
import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { BALL_RADIUS as R, type Ball, type TableSize, type Trajectory } from '../api/types'
import { fromWorld, tableQuatToWorld, toWorld } from './coords'
import { pocketCenters } from './Table'
import { usePlayback } from './playback'
import { ballShadowTexture, ballTexture } from './textures'

export const sphere = new THREE.SphereGeometry(R, 48, 32)

const shadowPlane = new THREE.PlaneGeometry(R * 4.4, R * 4.4).rotateX(-Math.PI / 2)
// the key light sits up and toward -X/+Z, so shadows fall a touch the other way
const SHADOW_SHIFT = { x: R * 0.22, z: -R * 0.3 }

/**
 * Contact shadow that stays on the cloth under its parent ball (place it inside the ball's group,
 * not the rotating mesh). It fades and spreads as the ball lifts, and vanishes as it drops into a pocket.
 */
export function BallShadow() {
  const ref = useRef<THREE.Mesh>(null)
  const mat = useMemo(
    () => new THREE.MeshBasicMaterial({ color: '#1a1208', alphaMap: ballShadowTexture(), transparent: true, depthWrite: false,
      polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }),
    [],
  )
  const wp = useMemo(() => new THREE.Vector3(), [])
  useFrame(() => {
    const m = ref.current
    const parent = m?.parent
    if (!m || !parent) return
    parent.getWorldPosition(wp)
    const h = wp.y - R // height of the ball above resting on the cloth
    m.position.set(SHADOW_SHIFT.x, -wp.y + 0.0004, SHADOW_SHIFT.z)
    m.visible = h > -R * 0.35
    const lift = Math.max(0, h)
    m.scale.setScalar(1 + lift * 6)
    mat.opacity = 0.95 / (1 + lift * 30)
  })
  return <mesh ref={ref} geometry={shadowPlane} material={mat} renderOrder={1} />
}

/** Resting orientation: number facing up, with a small deterministic tilt per ball. */
export function baseQuat(id: number): THREE.Quaternion {
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(-Math.PI / 2, 0, 0))
  const tilt = new THREE.Quaternion().setFromEuler(
    new THREE.Euler(Math.sin(id * 1.7) * 0.35, Math.cos(id * 2.3) * 1.2, Math.sin(id * 0.9) * 0.3),
  )
  return tilt.multiply(q)
}

/**
 * Specular anti-aliasing (Tokuyoshi & Kaplanyan): where the normal turns quickly across a pixel
 * (small, distant balls), widen the highlight so it can't shimmer between pixels as the camera moves.
 */
function antiAliasSpecular(shader: { fragmentShader: string }) {
  const widen = /* glsl */ `
    vec3 aaDx = dFdx(normal), aaDy = dFdy(normal);
    float aaKernel = min(2.0 * 0.25 * (dot(aaDx, aaDx) + dot(aaDy, aaDy)), 0.22);`
  shader.fragmentShader = shader.fragmentShader
    .replace('#include <lights_physical_fragment>', `#include <lights_physical_fragment>
    {${widen}
      material.roughness = sqrt(clamp(material.roughness * material.roughness + aaKernel, 0.0, 1.0));
      #ifdef USE_CLEARCOAT
        material.clearcoatRoughness = sqrt(clamp(material.clearcoatRoughness * material.clearcoatRoughness + aaKernel, 0.0, 1.0));
      #endif
    }`)
    .replace('#include <opaque_fragment>', `#include <opaque_fragment>
    gl_FragColor.rgb = min(gl_FragColor.rgb, vec3(1.22));`)
}

export function useBallMaterial(id: number, colour?: string | null) {
  return useMemo(() => {
    const m = new THREE.MeshPhysicalMaterial({
      map: ballTexture(id, colour),
      roughness: 0.22,
      clearcoat: 1,
      clearcoatRoughness: 0.1,
      specularIntensity: 0.5,
    })
    m.onBeforeCompile = antiAliasSpecular
    m.customProgramCacheKey = () => 'ball-aa-clamp'
    return m
  }, [id, colour])
}

function Highlight({ kind }: { kind: 'selected' | 'warn' }) {
  const ref = useRef<THREE.Mesh>(null)
  useFrame(({ clock }) => {
    if (ref.current && kind === 'warn') {
      const m = ref.current.material as THREE.MeshBasicMaterial
      m.opacity = 0.45 + 0.35 * Math.sin(clock.elapsedTime * 4)
    }
  })
  return (
    <mesh ref={ref} position={[0, -R + 0.0012, 0]} rotation={[-Math.PI / 2, 0, 0]}>
      <ringGeometry args={[R * 1.15, R * 1.42, 48]} />
      <meshBasicMaterial color={kind === 'selected' ? '#6ee7ff' : '#ff9b8a'} transparent opacity={0.85} depthWrite={false} />
    </mesh>
  )
}

function EditBall({
  ball, size, selected, onPointerDown,
}: {
  ball: Ball
  size: TableSize
  selected: boolean
  onPointerDown: (e: ThreeEvent<PointerEvent>, id: number) => void
}) {
  const mat = useBallMaterial(ball.id, ball.colour)
  const q = useMemo(() => baseQuat(ball.id), [ball.id])
  const pos = toWorld(ball.x, ball.y, R, size)
  const warn = (ball.flags ?? []).includes('low_confidence')
  return (
    <group position={pos}>
      <mesh
        geometry={sphere}
        material={mat}
        quaternion={q}
        onPointerDown={(e) => onPointerDown(e, ball.id)}
        onPointerOver={() => (document.body.style.cursor = 'grab')}
        onPointerOut={() => (document.body.style.cursor = '')}
      />
      <BallShadow />
      {selected ? <Highlight kind="selected" /> : warn ? <Highlight kind="warn" /> : null}
    </group>
  )
}

export function EditableBalls({
  balls, size, selected, onSelect, onMove,
}: {
  balls: Ball[]
  size: TableSize
  selected: number | null
  onSelect: (id: number | null) => void
  onMove: (id: number, x: number, y: number) => void
}) {
  const [dragging, setDragging] = useState<number | null>(null)
  const pending = useRef<{ id: number; x: number; y: number } | null>(null)

  useEffect(() => {
    const up = () => {
      setDragging(null)
      document.body.style.cursor = ''
    }
    window.addEventListener('pointerup', up)
    return () => window.removeEventListener('pointerup', up)
  }, [])

  // apply at most one move per frame
  useFrame(() => {
    if (pending.current) {
      const { id, x, y } = pending.current
      pending.current = null
      onMove(id, x, y)
    }
  })

  return (
    <group>
      {balls.map((b) => (
        <EditBall
          key={b.id}
          ball={b}
          size={size}
          selected={selected === b.id}
          onPointerDown={(e, id) => {
            e.stopPropagation()
            setDragging(id)
            onSelect(id)
            document.body.style.cursor = 'grabbing'
          }}
        />
      ))}
      {/* invisible drag plane at ball-centre height; also deselects on empty click */}
      <mesh
        rotation={[-Math.PI / 2, 0, 0]}
        position={[0, R, 0]}
        onPointerMove={(e) => {
          if (dragging === null) return
          const p = fromWorld(e.point.x, e.point.z, size)
          pending.current = { id: dragging, ...p }
        }}
        onPointerDown={(e) => {
          if (e.object === e.eventObject) onSelect(null)
        }}
      >
        <planeGeometry args={[6, 4]} />
        <meshBasicMaterial visible={false} />
      </mesh>
    </group>
  )
}

/* ---------------------------------------------------------------- replay */

type Key = { t: number; x: number; y: number }
const NO_KEYS: Key[] = []

function ReplayBall({ ball, size, track, fps, keys }: { ball: Ball; size: TableSize; track?: Trajectory['tracks'][number]; fps: number; keys: Key[] }) {
  const ref = useRef<THREE.Group>(null)
  const meshRef = useRef<THREE.Mesh>(null)
  const mat = useBallMaterial(ball.id, ball.colour)
  const base = useMemo(() => baseQuat(ball.id), [ball.id])
  const tmp = useMemo(() => ({ qa: new THREE.Quaternion(), qb: new THREE.Quaternion(), axis: new THREE.Vector3() }), [])
  // how a potted ball enters its pocket: last position and velocity, and the pocket centre
  const drop = useMemo(() => {
    const fr = track?.frames
    if (!track?.pocket || !fr || fr.length < 2) return null
    const pk = pocketCenters(size)[track.pocket]
    if (!pk) return null
    const L1 = fr[fr.length - 1]
    const L0 = fr[fr.length - 2]
    let vx = (L1[0] - L0[0]) * fps
    let vy = (L1[1] - L0[1]) * fps
    const sp = Math.hypot(vx, vy)
    if (sp > 4) {
      vx *= 4 / sp // guard against a sampling jump; real entry speeds are well under this
      vy *= 4 / sp
    }
    // world-space roll axis: table (x, y) maps to world (Z, X)
    return { x0: L1[0], y0: L1[1], vx, vy, cx: pk.c[0], cy: pk.c[1], spin: Math.hypot(vx, vy) / R }
  }, [track, size, fps])

  useFrame(() => {
    const g = ref.current
    const m = meshRef.current
    if (!g || !m) return
    const t = usePlayback.getState().t
    const frames = track?.frames
    if (!frames || frames.length === 0) {
      g.position.set(...toWorld(ball.x, ball.y, R, size))
      m.quaternion.copy(base)
      g.visible = true
      return
    }
    const f = Math.max(0, t * fps)
    const i0 = Math.min(frames.length - 1, Math.floor(f))
    const i1 = Math.min(frames.length - 1, i0 + 1)
    const a = f - i0
    const A = frames[i0]
    const B = frames[i1]
    let x = A[0] + (B[0] - A[0]) * a
    let y = A[1] + (B[1] - A[1]) * a
    // pass exactly through any contact between these two samples, so the ball visibly touches
    // the cushion or ball it bounces off (a straight line between samples cuts the corner)
    const ta = i0 / fps
    const tb = i1 / fps
    for (const k of keys) {
      if (k.t <= ta || k.t >= tb) continue
      if (t <= k.t) {
        const u = (t - ta) / (k.t - ta)
        x = A[0] + (k.x - A[0]) * u
        y = A[1] + (k.y - A[1]) * u
      } else {
        const u = (t - k.t) / (tb - k.t)
        x = k.x + (B[0] - k.x) * u
        y = k.y + (B[1] - k.y) * u
      }
      break
    }
    let z = R
    const scale = 1
    g.visible = true
    if (track?.pocketed_at != null && t > track.pocketed_at && drop) {
      // keep the ball's momentum, curve it toward the pocket centre and let gravity take it
      const s_ = t - track.pocketed_at
      const k = 1 - Math.exp(-s_ / 0.05) // the pocket's back wall stops it: steer into the centre
      const mx = drop.x0 + drop.vx * Math.min(s_, 0.05)
      const my = drop.y0 + drop.vy * Math.min(s_, 0.05)
      x = mx + (drop.cx - mx) * k
      y = my + (drop.cy - my) * k
      z = R - 0.5 * 9.81 * s_ * s_ - 0.25 * s_ // gravity, plus the small dip of rolling off the edge
      g.visible = z > -0.14
    }    g.position.set(...toWorld(x, y, z, size))
    g.scale.setScalar(scale)
    if (track?.pocketed_at != null && t > track.pocketed_at && drop) {
      // keep rolling as it drops
      tmp.qa.setFromAxisAngle(tmp.axis.set(drop.vx, 0, -drop.vy).normalize(), (t - track.pocketed_at) * drop.spin)
      m.quaternion.copy(tmp.qa).multiply(tmp.qb.copy(m.quaternion))
      return
    }
    tableQuatToWorld(A.slice(2), tmp.qa)
    tableQuatToWorld(B.slice(2), tmp.qb)
    tmp.qa.slerp(tmp.qb, a)
    m.quaternion.copy(tmp.qa).multiply(base)
  })

  return (
    <group ref={ref}>
      <mesh ref={meshRef} geometry={sphere} material={mat} />
      <BallShadow />
    </group>
  )
}

export function ReplayBalls({ balls, size, trajectory }: { balls: Ball[]; size: TableSize; trajectory: Trajectory | null }) {
  const tracks = useMemo(() => new Map((trajectory?.tracks ?? []).map((t) => [t.id, t])), [trajectory])
  // exact contact positions per ball, from the simulator's collision events
  const keys = useMemo(() => {
    const m = new Map<number, Key[]>()
    for (const e of trajectory?.events ?? []) {
      if (e.kind === 'cue' || e.kind === 'pocket') continue
      for (const [id, x, y] of (e as { pos?: [number, number, number][] }).pos ?? []) {
        if (!m.has(id)) m.set(id, [])
        m.get(id)!.push({ t: e.t, x, y })
      }
    }
    return m
  }, [trajectory])
  return (
    <group>
      {balls.map((b) => (
        <ReplayBall key={b.id} ball={b} size={size} track={tracks.get(b.id)} fps={trajectory?.fps ?? 60} keys={keys.get(b.id) ?? NO_KEYS} />
      ))}
    </group>
  )
}
