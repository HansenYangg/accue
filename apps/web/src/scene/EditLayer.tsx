import { Html, RoundedBox } from '@react-three/drei'
import { useFrame, type ThreeEvent } from '@react-three/fiber'
import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { BALL_COLORS, BALL_RADIUS as R, TABLE_DIMS, ballName, type Ball, type TableSize } from '../api/types'
import { BallShadow, baseQuat, sphere, useBallMaterial } from './Balls'
import { usePlayback } from './playback'
import { useStore } from '../store'
import { CLOTHS, clothColor } from './Table'
import { playImpact } from './sound'
import { fromWorld, toWorld } from './coords'
import { CUSHION_W, RAIL_W } from './Table'

const ALL = Array.from({ length: 16 }, (_, i) => i)
const REDUCED = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
const SPACING = 0.074

/** The ball tray sits just beyond the far rail (screen top), clear of the controls. */
export function trayZ(size: TableSize) {
  return -(TABLE_DIMS[size].w / 2 + CUSHION_W + RAIL_W + 0.11)
}

function trayPos(i: number, n: number, size: TableSize): THREE.Vector3 {
  return new THREE.Vector3((i - (n - 1) / 2) * SPACING, R, trayZ(size))
}

interface Drag {
  id: number
  from: 'table' | 'tray'
  pos: THREE.Vector3
  start: THREE.Vector3
  moved: boolean
}

/** A ball that drops onto the cloth when it first appears. */
function DropBall({ id, colour, target, delay, selected, warn, onDown }: {
  id: number
  colour?: string | null
  target: THREE.Vector3
  delay: number
  selected?: boolean
  warn?: boolean
  onDown: (e: ThreeEvent<PointerEvent>) => void
}) {
  const g = useRef<THREE.Group>(null)
  const born = useRef<number | null>(null)
  const mat = useBallMaterial(id, colour)
  const q = useMemo(() => baseQuat(id), [id])
  const ring = useRef<THREE.Mesh>(null)
  const landed = useRef(false)
  useFrame(({ clock }) => {
    if (!g.current) return
    if (born.current === null) born.current = clock.elapsedTime + delay - (REDUCED ? 10 : 0)
    const t = clock.elapsedTime - born.current
    if (!landed.current && t > 0.3) {
      landed.current = true // first touch-down: a soft clack (only with sound on)
      if (usePlayback.getState().sound && t < 1) playImpact('ball_ball', 0.25)
    }
    let y = target.y
    if (t < 0) y = target.y + 0.5
    else if (t < 0.9) {
      // fall + two damped bounces
      const k = t / 0.9
      y = target.y + 0.5 * Math.abs(Math.cos(k * Math.PI * 1.5)) * Math.pow(1 - k, 2.2)
    }
    g.current.position.set(target.x, y, target.z)
    if (ring.current) {
      const m = ring.current.material as THREE.MeshBasicMaterial
      m.opacity = warn && !selected ? 0.4 + 0.35 * Math.sin(clock.elapsedTime * 4) : 0.95
    }
  })
  return (
    <group ref={g} position={[target.x, target.y + 0.5, target.z]}>
      <mesh geometry={sphere} material={mat} quaternion={q} onPointerDown={onDown}
        onPointerOver={() => (document.body.style.cursor = 'grab')} onPointerOut={() => (document.body.style.cursor = '')} />
      <BallShadow />
      {(selected || warn) && (
        <mesh ref={ring} position={[0, -R + 0.0012, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[R * 1.18, R * 1.36, 48]} />
          <meshBasicMaterial color={selected ? new THREE.Color(0.6, 2.2, 2.6) : '#ff9b8a'} toneMapped={false} transparent depthWrite={false} />
        </mesh>
      )}
    </group>
  )
}

function DraggedBall({ id, colour, pos }: { id: number; colour?: string | null; pos: THREE.Vector3 }) {
  const mat = useBallMaterial(id, colour)
  const q = useMemo(() => baseQuat(id), [id])
  return (
    <group position={pos}>
      <mesh geometry={sphere} material={mat} quaternion={q} />
      <BallShadow />
    </group>
  )
}

function Picker({ ball, onPick, onRemove }: { ball: Ball; onPick: (id: number) => void; onRemove: () => void }) {
  const stripe = ball.id > 8
  const colourOf = (id: number) => (id > 8 ? id - 8 : id)
  return (
    <div className="picker" onPointerDown={(e) => e.stopPropagation()}>
      <div className="picker-title">{ballName(ball.id, ball.colour)}</div>
      <div className="picker-row">
        {[1, 2, 3, 4, 5, 6, 7].map((c) => (
          <button key={c} className={`sw ${colourOf(ball.id) === c ? 'on' : ''}`} style={{ background: BALL_COLORS[c] }}
            onClick={() => onPick(stripe ? c + 8 : c)} aria-label={ballName(stripe ? c + 8 : c)} />
        ))}
      </div>
      <div className="picker-row">
        <button className={`pk ${ball.id > 0 && ball.id < 8 ? 'on' : ''}`} onClick={() => onPick(ball.id > 8 ? ball.id - 8 : ball.id === 0 || ball.id === 8 ? 1 : ball.id)}>Solid</button>
        <button className={`pk ${stripe ? 'on' : ''}`} onClick={() => onPick(ball.id > 0 && ball.id < 8 ? ball.id + 8 : ball.id > 8 ? ball.id : 9)}>Stripe</button>
        <button className={`pk ${ball.id === 8 ? 'on' : ''}`} onClick={() => onPick(8)}>8</button>
        <button className={`pk ${ball.id === 0 ? 'on' : ''}`} onClick={() => onPick(0)}>Cue</button>
        <button className="pk ok" onClick={() => onPick(ball.id)} aria-label="That's right" title="That's right">✓</button>
        <button className="pk del" onClick={onRemove} aria-label="Remove ball">✕</button>
      </div>
    </div>
  )
}

export function EditLayer({ balls, size, selected, onSelect, onPlace, onRemove, onRelabel }: {
  balls: Ball[]
  size: TableSize
  selected: number | null
  onSelect: (id: number | null) => void
  onPlace: (id: number, x: number, y: number) => void
  onRemove: (id: number) => void
  onRelabel: (id: number, to: number) => void
}) {
  const [drag, setDrag] = useState<Drag | null>(null)
  const { w, l } = TABLE_DIMS[size]
  const onTable = new Set(balls.map((b) => b.id))
  const tray = ALL.filter((i) => !onTable.has(i))
  const cueMissing = !onTable.has(0)

  const begin = (id: number, from: Drag['from'], p: THREE.Vector3) => (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation()
    document.body.style.cursor = 'grabbing'
    setDrag({ id, from, pos: p.clone(), start: e.point.clone(), moved: false })
  }

  const end = () => {
    document.body.style.cursor = ''
    if (!drag) return
    const d = drag
    setDrag(null)
    if (!d.moved) {
      if (d.from === 'table') onSelect(selected === d.id ? null : d.id)
      return
    }
    const t = fromWorld(d.pos.x, d.pos.z, size)
    const inside = t.x > -0.03 && t.x < w + 0.03 && t.y > -0.03 && t.y < l + 0.03
    if (inside) onPlace(d.id, t.x, t.y)
    else if (d.from === 'table') onRemove(d.id)
  }

  // releasing outside the canvas still ends the drag
  const endRef = useRef(end)
  endRef.current = end
  useEffect(() => {
    const up = () => endRef.current()
    window.addEventListener('pointerup', up)
    return () => window.removeEventListener('pointerup', up)
  }, [])

  const selBall = selected !== null && !drag ? balls.find((b) => b.id === selected) : undefined
  const clothKind = useStore((st) => st.look.cloth)
  const lining = useMemo(() => clothColor(CLOTHS[clothKind].hex).multiplyScalar(0.8), [clothKind])

  return (
    <group>
      {balls.map((b, i) => {
        if (drag?.id === b.id) return null
        const p = new THREE.Vector3(...toWorld(b.x, b.y, R, size))
        return (
          <DropBall key={b.id} id={b.id} colour={b.colour} target={p} delay={0.05 * i} selected={selected === b.id}
            warn={(b.flags ?? []).includes('low_confidence')} onDown={begin(b.id, 'table', p)} />
        )
      })}

      {/* the tray: missing balls wait here; drag them onto the cloth */}
      <group position={[0, 0, trayZ(size)]}>
        {/* a lacquered wooden ball tray, lined with the table's cloth */}
        <RoundedBox args={[Math.max(0.3, tray.length * SPACING + 0.07), 0.022, 0.1]} radius={0.01} smoothness={3} position={[0, -0.011, 0]}>
          <meshPhysicalMaterial color="#2c1d15" roughness={0.45} clearcoat={1} clearcoatRoughness={0.1} />
        </RoundedBox>
        <mesh position={[0, 0.0006, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <planeGeometry args={[Math.max(0.3, tray.length * SPACING + 0.07) - 0.018, 0.082]} />
          <meshStandardMaterial color={lining} roughness={0.95} />
        </mesh>
      </group>
      {tray.map((id, i) => {
        if (drag?.id === id) return null
        const p = trayPos(i, tray.length, size)
        return <DropBall key={`t${id}`} id={id} target={p} delay={0.4 + 0.02 * i} warn={id === 0 && cueMissing} onDown={begin(id, 'tray', p)} />
      })}

      {drag && <DraggedBall id={drag.id} colour={balls.find((b) => b.id === drag.id)?.colour} pos={drag.pos} />}

      {/* drag surface + click-away */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, R, 0]}
        onPointerMove={(e) => {
          if (!drag) return
          const moved = drag.moved || e.point.distanceTo(drag.start) > 0.006
          setDrag({ ...drag, moved, pos: new THREE.Vector3(e.point.x, R + (moved ? 0.012 : 0), e.point.z) })
        }}
        onPointerDown={(e) => {
          if (e.object === e.eventObject) onSelect(null)
        }}
      >
        <planeGeometry args={[8, 6]} />
        <meshBasicMaterial visible={false} />
      </mesh>

      {selBall && (
        <Html position={toWorld(selBall.x, selBall.y, R * 2.4, size)} center zIndexRange={[20, 0]}>
          <Picker
            ball={selBall}
            onPick={(to) => onRelabel(selBall.id, to)}
            onRemove={() => onRemove(selBall.id)}
          />
        </Html>
      )}
    </group>
  )
}
