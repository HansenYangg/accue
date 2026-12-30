import { useFrame, type ThreeEvent } from '@react-three/fiber'
import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { BALL_RADIUS as R, type Ball, type TableSize, type Trajectory } from '../api/types'
import { fromWorld, tableQuatToWorld, toWorld } from './coords'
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

function ReplayBall({ ball, size, track, fps }: { ball: Ball; size: TableSize; track?: Trajectory['tracks'][number]; fps: number }) {
  const ref = useRef<THREE.Group>(null)
  const meshRef = useRef<THREE.Mesh>(null)
  const mat = useBallMaterial(ball.id, ball.colour)
  const base = useMemo(() => baseQuat(ball.id), [ball.id])
  const tmp = useMemo(() => ({ qa: new THREE.Quaternion(), qb: new THREE.Quaternion() }), [])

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
    const x = A[0] + (B[0] - A[0]) * a
    const y = A[1] + (B[1] - A[1]) * a
    let z = R
    let scale = 1
    if (track?.pocketed_at != null && t > track.pocketed_at) {
      const k = Math.min(1, (t - track.pocketed_at) / 0.35)
      z = R - k * 0.09
      scale = 1 - k * 0.6
      g.visible = k < 1
    } else {
      g.visible = true
    }
    g.position.set(...toWorld(x, y, z, size))
    g.scale.setScalar(scale)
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
  return (
    <group>
      {balls.map((b) => (
        <ReplayBall key={b.id} ball={b} size={size} track={tracks.get(b.id)} fps={trajectory?.fps ?? 60} />
      ))}
    </group>
  )
}
