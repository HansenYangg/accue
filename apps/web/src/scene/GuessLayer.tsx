import { useFrame } from '@react-three/fiber'
import { useRef, useState } from 'react'
import * as THREE from 'three'
import { BALL_RADIUS as R, type Ball, type TableSize } from '../api/types'
import { BallShadow, baseQuat, sphere, useBallMaterial } from './Balls'
import { toWorld } from './coords'
import { pocketCenters } from './Table'

function PickBall({ ball, size, chosen, dim, onPick }: { ball: Ball; size: TableSize; chosen: boolean; dim: boolean; onPick: () => void }) {
  const mat = useBallMaterial(ball.id, ball.colour)
  const [hover, setHover] = useState(false)
  const ring = useRef<THREE.Mesh>(null)
  useFrame(({ clock }) => {
    if (ring.current) ring.current.scale.setScalar(1 + 0.08 * Math.sin(clock.elapsedTime * 5))
  })
  return (
    <group position={toWorld(ball.x, ball.y, R, size)}>
      <BallShadow />
      <mesh geometry={sphere} material={mat} quaternion={baseQuat(ball.id)}
        onPointerOver={(e) => { e.stopPropagation(); setHover(true); document.body.style.cursor = dim ? '' : 'pointer' }}
        onPointerOut={() => { setHover(false); document.body.style.cursor = '' }}
        onClick={(e) => { e.stopPropagation(); if (!dim) onPick() }} />
      {(chosen || hover) && !dim && (
        <mesh ref={ring} position={[0, -R + 0.0015, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[R * 1.2, R * 1.45, 48]} />
          <meshBasicMaterial color={chosen ? new THREE.Color(2.6, 1.8, 0.5) : new THREE.Color(0.6, 2.2, 2.6)} toneMapped={false} transparent depthWrite={false} />
        </mesh>
      )}
    </group>
  )
}

function PocketSpot({ c, r, size, active, onPick }: { c: [number, number]; r: number; size: TableSize; active: boolean; onPick: () => void }) {
  const ref = useRef<THREE.Mesh>(null)
  const [hover, setHover] = useState(false)
  useFrame(({ clock }) => {
    if (!ref.current) return
    const m = ref.current.material as THREE.MeshBasicMaterial
    m.opacity = active ? (hover ? 0.95 : 0.45 + 0.3 * Math.sin(clock.elapsedTime * 3.2)) : 0
  })
  return (
    <mesh ref={ref} position={toWorld(c[0], c[1], 0.05, size)} rotation={[-Math.PI / 2, 0, 0]}
      onPointerOver={() => { setHover(true); if (active) document.body.style.cursor = 'pointer' }}
      onPointerOut={() => { setHover(false); document.body.style.cursor = '' }}
      onClick={(e) => { e.stopPropagation(); if (active) onPick() }}>
      <ringGeometry args={[r * 0.55, r * 1.05, 48]} />
      <meshBasicMaterial color={new THREE.Color(0.7, 2.4, 2.9)} toneMapped={false} transparent depthWrite={false} />
    </mesh>
  )
}

/** Training: pick the ball, then the pocket, before the engine reveals its answer. */
export function GuessLayer({ balls, size, guess, legal, onPick }: {
  balls: Ball[]
  size: TableSize
  guess: { target?: number; pocket?: string }
  legal: (id: number) => boolean
  onPick: (g: { target?: number; pocket?: string }) => void
}) {
  const pockets = pocketCenters(size)
  return (
    <group>
      {balls.map((b) => (
        <PickBall key={b.id} ball={b} size={size} chosen={guess.target === b.id} dim={b.id === 0 || !legal(b.id)}
          onPick={() => onPick({ target: b.id })} />
      ))}
      {Object.entries(pockets).map(([pid, p]) => (
        <PocketSpot key={pid} c={p.c} r={p.r} size={size} active={guess.target !== undefined} onPick={() => onPick({ pocket: pid })} />
      ))}
    </group>
  )
}
