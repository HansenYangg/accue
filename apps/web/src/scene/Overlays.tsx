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
/**
 * The cue ball's path *after* it meets the object ball (from the point of closest approach to
 * the ghost ball onward), so it never overlaps the solid shot line drawn before contact.
 */
function afterContact(pts: [number, number, number][], ghost: [number, number, number]): [number, number, number][] {
  if (pts.length < 2) return []
  let hit = 0
  let best = Infinity
  pts.forEach((p, i) => {
    const d = (p[0] - ghost[0]) ** 2 + (p[2] - ghost[2]) ** 2
    if (d < best) {
      best = d
      hit = i
    }
  })
  return pts.slice(hit)
}

function trackPath(shot: Shot, id: number, size: TableSize): [number, number, number][] {
  const track = shot.trajectory.tracks.find((t) => t.id === id)
  if (!track || track.frames.length < 2) return []
  const fps = shot.trajectory.fps
  // samples plus the exact contact points (so bounces show as crisp corners at the cushion)
  const pts: { t: number; x: number; y: number }[] = track.frames.map((f, i) => ({ t: i / fps, x: f[0], y: f[1] }))
  for (const e of shot.trajectory.events) {
    if (e.kind === 'cue' || e.kind === 'pocket') continue
    for (const [bid, x, y] of (e as { pos?: [number, number, number][] }).pos ?? []) {
      if (bid === id && e.t < pts[pts.length - 1].t) pts.push({ t: e.t, x, y })
    }
  }
  pts.sort((a, b) => a.t - b.t)
  return pts.map((p) => toWorld(p.x, p.y, LIFT, size))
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
      cuePath: afterContact(trackPath(shot, 0, size), toWorld(ghost[0], ghost[1], LIFT, size)),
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
      {/* the shot you play: cue ball (via any rails) -> contact */}
      <Line points={aim} color={AIM} toneMapped={false} lineWidth={2.2} transparent opacity={0.95 * op} />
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
        <Line points={data.cuePath} color={CUE} toneMapped={false} lineWidth={1.8} dashed dashSize={0.012} gapSize={0.016} transparent opacity={0.85 * op} />
      )}
      {/* where the cue ball comes to rest */}
      {data.cueRest && (
        <mesh position={data.cueRest} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[R * 1.05, R * 1.25, 40]} />
          <meshBasicMaterial color={CUE} toneMapped={false} transparent opacity={0.7 * op} depthWrite={false} />
        </mesh>
      )}
    </group>
  )
}
