import { Line } from '@react-three/drei'
import { useMemo } from 'react'
import * as THREE from 'three'
import { BALL_RADIUS as R, type Ball, type Shot, type TableSize } from '../api/types'
import { toWorld } from './coords'

const LIFT = 0.0025 // draw paths just above the cloth
// crisp, unlit guide colours that read on any cloth
const AIM = new THREE.Color('#ffffff')
const GOLD = new THREE.Color('#ffc94d')
const CUE = new THREE.Color('#f4fbff')
/** Cue-ball path shown past the hit: enough to read where it heads, not every lap of the table. */
const CUE_TAIL = 0.75 // metres

/** Keep the cue path up to the hit (closest approach to the ghost ball) plus a short tail. */
function trimCuePath(pts: [number, number, number][], ghost: [number, number, number]): [number, number, number][] {
  if (pts.length < 2) return pts
  let hit = 0
  let best = Infinity
  pts.forEach((p, i) => {
    const d = (p[0] - ghost[0]) ** 2 + (p[2] - ghost[2]) ** 2
    if (d < best) {
      best = d
      hit = i
    }
  })
  const out = pts.slice(0, hit + 1)
  let run = 0
  for (let i = hit + 1; i < pts.length; i++) {
    const a = pts[i - 1]
    const b = pts[i]
    const seg = Math.hypot(b[0] - a[0], b[2] - a[2])
    if (run + seg > CUE_TAIL) {
      const k = (CUE_TAIL - run) / seg
      out.push([a[0] + (b[0] - a[0]) * k, b[1], a[2] + (b[2] - a[2]) * k])
      break
    }
    run += seg
    out.push(b)
  }
  return out
}

function trackPath(shot: Shot, id: number, size: TableSize): [number, number, number][] {
  const track = shot.trajectory.tracks.find((t) => t.id === id)
  if (!track || track.frames.length < 2) return []
  const pts: [number, number, number][] = []
  const step = Math.max(1, Math.floor(track.frames.length / 240))
  for (let i = 0; i < track.frames.length; i += step) {
    const f = track.frames[i]
    pts.push(toWorld(f[0], f[1], LIFT, size))
  }
  const last = track.frames[track.frames.length - 1]
  pts.push(toWorld(last[0], last[1], LIFT, size))
  return pts
}

export function ShotOverlay({ shot, balls, size, dim }: { shot: Shot; balls: Ball[]; size: TableSize; dim: boolean }) {
  const cue = balls.find((b) => b.id === 0)
  const target = balls.find((b) => b.id === shot.target_ball)
  const data = useMemo(() => {
    const ghost = shot.cues.ghost_ball
    const contact = shot.cues.contact_point
    return {
      ghost: toWorld(ghost[0], ghost[1], R, size),
      contact: toWorld(contact[0], contact[1], R, size),
      objPath: trackPath(shot, shot.target_ball, size),
      cuePath: trimCuePath(trackPath(shot, 0, size), toWorld(ghost[0], ghost[1], LIFT, size)),
      cueRest: (() => {
        const f = shot.trajectory.tracks.find((t) => t.id === 0)?.frames
        const last = f?.[f.length - 1]
        return last ? toWorld(last[0], last[1], 0.0016, size) : null
      })(),
      spread: (shot.cb_spread ?? []).map(([x, y]) => toWorld(x, y, 0.0015, size)),
    }
  }, [shot, size])

  if (!cue || !target) return null
  const cuePos = toWorld(cue.x, cue.y, R, size)
  const op = dim ? 0.35 : 1
  // kicks: the aim line bends at each rail contact
  const aim = (shot.aim_path ?? []).length >= 2
    ? (shot.aim_path ?? []).map(([x, y]) => toWorld(x, y, R, size))
    : [cuePos, data.ghost]

  return (
    <group>
      {/* aim: cue ball -> ghost ball */}
      <Line points={aim} color={AIM} toneMapped={false} lineWidth={1.5} transparent opacity={0.85 * op} />
      <mesh position={data.ghost}>
        <sphereGeometry args={[R, 32, 24]} />
        <meshPhysicalMaterial color="#ffffff" transparent opacity={0.28 * op} roughness={0.1} depthWrite={false} />
      </mesh>
      {/* where the cue ball meets the object ball */}
      <mesh position={data.contact}>
        <sphereGeometry args={[0.0045, 16, 12]} />
        <meshBasicMaterial color={GOLD} toneMapped={false} transparent opacity={op} />
      </mesh>
      {data.objPath.length > 1 && <Line points={data.objPath} color={GOLD} toneMapped={false} lineWidth={2.2} transparent opacity={0.95 * op} />}
      {data.cuePath.length > 1 && (
        <Line points={data.cuePath} color={CUE} toneMapped={false} lineWidth={1.6} dashed dashSize={0.025} gapSize={0.02} transparent opacity={0.75 * op} />
      )}
      {/* where the cue ball comes to rest */}
      {data.cueRest && (
        <mesh position={data.cueRest} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[R * 1.05, R * 1.25, 40]} />
          <meshBasicMaterial color={CUE} toneMapped={false} transparent opacity={0.7 * op} depthWrite={false} />
        </mesh>
      )}
      {data.spread.map((p, i) => (
        <mesh key={i} position={p} rotation={[-Math.PI / 2, 0, 0]}>
          <circleGeometry args={[0.006, 12]} />
          <meshBasicMaterial color={CUE} toneMapped={false} transparent opacity={0.14 * op} depthWrite={false} side={THREE.DoubleSide} />
        </mesh>
      ))}
    </group>
  )
}
