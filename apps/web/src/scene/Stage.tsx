import { OrbitControls, PerformanceMonitor } from '@react-three/drei'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { Suspense, useEffect, useMemo, useRef, useState, type ComponentRef } from 'react'
import * as THREE from 'three'
import { BALL_RADIUS as R, TABLE_DIMS, type Ball, type Shot, type TableSize } from '../api/types'
import { legalTargets, useStore } from '../store'
import { BallShadow, ReplayBalls, baseQuat, sphere, useBallMaterial } from './Balls'
import { toWorld } from './coords'
import { EditLayer, trayZ } from './EditLayer'
import { GuessLayer } from './GuessLayer'
import { ShotOverlay } from './Overlays'
import { usePlayback } from './playback'
import { playImpact, setRolling } from './sound'
import { CueStick } from './CueStick'
import { Room } from './Room'
import { SearchViz } from './SearchViz'
import { CUSHION_W, RAIL_W, Table } from './Table'

export type Mood = 'hero' | 'top' | 'shot'

// dev only: ?hq keeps full quality even on slow (software) renderers, for visual checks
const PIN_HIGH = import.meta.env.DEV && typeof location !== 'undefined' && location.search.includes('hq')

const UP = new THREE.Vector3(0, 1, 0)

/** Unity-style SmoothDamp on a vector (critically damped spring), in place. */
function smoothDamp(cur: THREE.Vector3, target: THREE.Vector3, vel: THREE.Vector3, smoothTime: number, dt: number) {
  const omega = 2 / smoothTime
  const step = Math.min(dt, 0.25) // stable for big steps too (slow devices still finish the move)
  const x = omega * step
  const exp = 1 / (1 + x + 0.48 * x * x + 0.235 * x * x * x)
  for (const k of ['x', 'y', 'z'] as const) {
    const change = cur[k] - target[k]
    const temp = (vel[k] + omega * change) * step
    vel[k] = (vel[k] - omega * temp) * exp
    cur[k] = target[k] + (change + temp) * exp
  }
}
// dev-only switches for profiling (?aa0, ?noshadow)
const Q = import.meta.env.DEV && typeof location !== 'undefined' ? new URLSearchParams(location.search) : new URLSearchParams()

const REDUCED_MOTION = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

/* ---------------------------------------------------------------- decor */

function rack(size: TableSize): Ball[] {
  const { w, l } = TABLE_DIMS[size]
  const order = [1, 9, 2, 10, 8, 3, 11, 7, 14, 4, 5, 13, 15, 6, 12]
  const out: Ball[] = [{ id: 0, x: w / 2 + 0.06, y: l * 0.24 }]
  let k = 0
  const d = 2 * R + 0.0004
  for (let row = 0; row < 5; row++) {
    for (let j = 0; j <= row; j++) {
      out.push({ id: order[k++], x: w / 2 + (j - row / 2) * d, y: l * 0.73 + row * d * 0.866 })
    }
  }
  return out
}

function StaticBall({ ball, size }: { ball: Ball; size: TableSize }) {
  const mat = useBallMaterial(ball.id)
  const q = useMemo(() => baseQuat(ball.id), [ball.id])
  return (
    <group position={toWorld(ball.x, ball.y, R, size)}>
      <mesh geometry={sphere} material={mat} quaternion={q} />
      <BallShadow />
    </group>
  )
}

/** A sheet of light sweeping the cloth while the image is being read. */
function Scan({ size }: { size: TableSize }) {
  const ref = useRef<THREE.Mesh>(null)
  const { w, l } = TABLE_DIMS[size]
  useFrame(({ clock }) => {
    if (!ref.current) return
    const t = (clock.elapsedTime * 0.55) % 1
    ref.current.position.x = -l / 2 + t * l
    ;(ref.current.material as THREE.MeshBasicMaterial).opacity = Math.sin(t * Math.PI) * 0.9
  })
  return (
    <mesh ref={ref} position={[0, 0.003, 0]} rotation={[-Math.PI / 2, 0, 0]}>
      <planeGeometry args={[0.05, w]} />
      <meshBasicMaterial color={new THREE.Color(0.8, 2.6, 3.0)} toneMapped={false} transparent blending={THREE.AdditiveBlending} depthWrite={false} />
    </mesh>
  )
}

/* ---------------------------------------------------------------- camera */

function Rig({ mood, size, balls, shot }: { mood: Mood; size: TableSize; balls: Ball[]; shot: Shot | null }) {
  const { camera, size: view } = useThree()
  const controls = useRef<ComponentRef<typeof OrbitControls>>(null)
  const settled = useRef(false)
  const last = useRef<string>('')
  const pos = useMemo(() => new THREE.Vector3(), [])
  const target = useMemo(() => new THREE.Vector3(), [])
  const look = useMemo(() => new THREE.Vector3(), [])
  const tmp = useMemo(() => ({ right: new THREE.Vector3(), c: new THREE.Vector3(), g: new THREE.Vector3(), dir: new THREE.Vector3(), upT: new THREE.Vector3() }), [])
  const vel = useMemo(() => ({ pos: new THREE.Vector3(), look: new THREE.Vector3(), up: new THREE.Vector3() }), [])

  useFrame(({ clock }, dt) => {
    const key = `${mood}|${shot?.rank ?? ''}|${size}|${view.width}x${view.height}`
    if (key !== last.current) {
      last.current = key
      settled.current = false
    }
    const { w, l } = TABLE_DIMS[size]
    const cam = camera as THREE.PerspectiveCamera
    const aspect = view.width / Math.max(1, view.height)
    const vfov = THREE.MathUtils.degToRad(cam.fov)
    const halfL = l / 2 + CUSHION_W + RAIL_W + 0.05
    const halfW = w / 2 + CUSHION_W + RAIL_W + 0.05

    if (mood === 'hero') {
      // slow, low orbit: the table as a product shot (still frame if reduced motion is asked for)
      const devT = import.meta.env.DEV ? (window as unknown as { __heroT?: number }).__heroT : undefined
      // a still frame when motion is unwelcome or the browser renders on the CPU (no GPU)
      const still = REDUCED_MOTION || useStore.getState().softwareGL
      const t = devT ?? (still ? 0.6 : clock.elapsedTime * 0.06)
      // a product shot: table to the right, clean paper backdrop on the left for the type
      const wide = aspect > 1.1
      // portrait: a fixed distance, table in the upper half of the screen above the type
      const r = wide ? Math.max(4.4, (halfL * 3.1) / Math.min(1.5, aspect)) : 8.6
      pos.set(Math.sin(t) * r, wide ? 2.0 : 4.2, Math.cos(t) * r * 0.82)
      target.set(0, wide ? -0.2 : -1.8, 0)
      if (wide) {
        tmp.right.subVectors(target, pos).cross(UP).setY(0).normalize()
        target.addScaledVector(tmp.right, -0.85 * Math.min(1.5, aspect / 1.2))
      }
    } else if (mood === 'top') {
      // overhead, framing the table plus the tray beyond the far rail, with room for the dock
      const extra = -trayZ(size) + 0.07 - halfW
      if (aspect < 0.9) {
        // portrait phones: run the table top-to-bottom so it fills the screen (tray on the right)
        // screen-down is world +X here: shift the view so the table sits above the dock
        const dock = 0.66 // world metres reserved for the (wrapped) dock on phones
        const fitH = Math.max((halfL + dock / 2 + 0.08) / Math.tan(vfov / 2), (halfW + extra / 2) / (Math.tan(vfov / 2) * aspect)) * 1.03
        pos.set(dock / 2, fitH, -extra / 2 + 0.0001)
        target.set(dock / 2, 0, -extra / 2)
      } else {
        const fitH = Math.max((halfW + extra / 2 + 0.12) / Math.tan(vfov / 2), halfL / (Math.tan(vfov / 2) * aspect)) * 1.05
        pos.set(0, fitH, -extra / 2 + 0.07)
        target.set(0, 0, -extra / 2 + 0.0699)
      }
    } else {
      const cue = balls.find((b) => b.id === 0)
      if (cue && shot) {
        const c = tmp.c.set(...toWorld(cue.x, cue.y, R, size))
        const g = tmp.g.set(...toWorld(shot.cues.ghost_ball[0], shot.cues.ghost_ball[1], R, size))
        const dir = tmp.dir.copy(g).sub(c).setY(0).normalize()
        const phone = aspect < 0.9
        const back = phone ? 1.9 : 1.05 // phones: pull back so the shot fits above the card
        pos.copy(c).addScaledVector(dir, -back).setY(phone ? 1.7 : 0.62)
        // phones: look below the shot so it sits in the upper half of the screen, clear of the card
        target.copy(c).addScaledVector(dir, phone ? 0.2 : 0.55).setY(phone ? -0.42 : 0)
      }
    }
    const orbiting = mood === 'hero' && !(REDUCED_MOTION || useStore.getState().softwareGL)
    if (orbiting || !settled.current) {
      demand.until = Math.max(demand.until, performance.now() + 60) // keep frames coming while the camera moves
      const upTarget = tmp.upT.set(0, 1, 0)
      if (mood === 'top') {
        if (aspect < 0.9) upTarget.set(-1, 0, 0)
        else upTarget.set(0, 0, -1)
      }
      if (useStore.getState().softwareGL) {
        camera.position.copy(pos)
        look.copy(target)
        camera.up.copy(upTarget)
      } else if (orbiting) {
        const k = 1 - Math.exp(-dt * 1.5)
        camera.position.lerp(pos, k)
        look.lerp(target, k)
        camera.up.copy(upTarget)
      } else {
        // critically damped spring: eases in and out, never overshoots (no first-frame jolt)
        const T = 0.55
        smoothDamp(camera.position, pos, vel.pos, T, dt)
        smoothDamp(look, target, vel.look, T, dt)
        smoothDamp(camera.up, upTarget, vel.up, T * 0.8, dt)
        camera.up.normalize()
      }
      if (controls.current) controls.current.target.copy(look)
      camera.lookAt(look)
      if (!orbiting && camera.position.distanceTo(pos) < 0.002 && vel.pos.lengthSq() < 1e-6) settled.current = true
    }
  })

  return mood === 'shot' ? (
    <OrbitControls ref={controls} makeDefault enablePan={false} minDistance={0.5} maxDistance={5} maxPolarAngle={Math.PI * 0.46}
      onStart={() => (settled.current = true)} />
  ) : null
}

/**
 * The shadow map only needs re-rendering when something that casts a shadow moves: the cue stick
 * during a shot, or the table itself (size / finish changes). Balls use contact decals instead.
 * Skipping it otherwise saves a full extra render of the table every frame.
 */
function ShadowDriver({ live, deps }: { live: boolean; deps: string }) {
  const gl = useThree((st) => st.gl)
  const left = useRef(4)
  useEffect(() => {
    gl.shadowMap.autoUpdate = false
  }, [gl])
  useEffect(() => {
    left.current = 4 // a few frames: textures and matrices settle after a change
  }, [deps])
  useFrame(() => {
    if (live || left.current > 0) {
      gl.shadowMap.needsUpdate = true
      left.current = Math.max(0, left.current - 1)
    }
  })
  return null
}

/**
 * Software rendering only: draw frames on demand instead of continuously. Anything that changes
 * the picture (store updates, replay, camera moves, pointer input) asks for frames for a short
 * while; otherwise the page sits still and stays responsive.
 */
const demand = { until: 0 }
function DemandDriver() {
  const invalidate = useThree((st) => st.invalidate)
  useEffect(() => {
    const poke = (e?: Event) => {
      const hover = e?.type === 'pointermove' && !(e as PointerEvent).buttons
      demand.until = Math.max(demand.until, performance.now() + (hover ? 250 : 1500))
      invalidate()
    }
    const offs = [useStore.subscribe(() => poke()), usePlayback.subscribe(() => poke())]
    const evs = ['pointerdown', 'pointermove', 'wheel', 'keydown'] as const
    evs.forEach((e) => window.addEventListener(e, poke, { passive: true }))
    poke()
    return () => {
      offs.forEach((o) => o())
      evs.forEach((e) => window.removeEventListener(e, poke))
    }
  }, [invalidate])
  useFrame(() => {
    if (performance.now() < demand.until || usePlayback.getState().playing) invalidate()
  })
  return null
}

/** True when the browser is drawing WebGL on the CPU (hardware acceleration off or GPU blocked). */
export function isSoftwareRenderer(gl: THREE.WebGLRenderer): boolean {
  const ctx = gl.getContext()
  const ext = ctx.getExtension('WEBGL_debug_renderer_info')
  const name = String(ext ? ctx.getParameter(ext.UNMASKED_RENDERER_WEBGL) : ctx.getParameter(ctx.RENDERER))
  return /swiftshader|llvmpipe|softpipe|software|basic render|microsoft basic/i.test(name)
}

/** Fades the HTML boot screen once the first frame is on screen. */
function BootGate() {
  const done = useRef(false)
  useFrame(() => {
    if (done.current) return
    done.current = true
    requestAnimationFrame(() => {
      document.getElementById('boot')?.classList.add('gone')
      document.body.classList.add('ready') // releases the hero's entrance animations
    })
  })
  return null
}

function ReplayClock() {
  const wasPlaying = useRef(false)
  useFrame((_, dt) => {
    const p = usePlayback.getState()
    if (!p.playing) {
      if (wasPlaying.current) setRolling(0)
      wasPlaying.current = false
      return
    }
    wasPlaying.current = true
    // true physical time (scaled only by the slow-mo toggle): no remapping, so balls decelerate naturally
    const t0 = p.t
    const t = Math.min(p.duration, t0 + Math.min(dt, 0.05) * p.speed)
    if (p.sound) {
      for (const e of p.events) if (t0 < e.t && e.t <= t) playImpact(e.kind, e.strength)
      setRolling(p.roll[Math.floor(Math.max(0, t) * p.rollFps)] ?? 0)
    } else setRolling(0)
    p.set({ t, playing: t < p.duration })
  })
  return null
}

function ShotLayer({ shot, balls, size }: { shot: Shot; balls: Ball[]; size: TableSize }) {
  const started = usePlayback((s) => s.t > 0.02) // re-renders only when this flips, not every frame
  return (
    <>
      <ReplayBalls balls={balls} size={size} trajectory={shot.trajectory} />
      <ShotOverlay shot={shot} balls={balls} size={size} dim={started} />
      <CueStick shot={shot} balls={balls} size={size} />
    </>
  )
}

/* ---------------------------------------------------------------- stage */

export function Stage() {
  const s = useStore()
  const size: TableSize = s.layout?.size ?? '9ft'
  const shot = s.step === 'shots' ? (s.shots?.shots[s.active] ?? null) : null
  const view = usePlayback((p) => p.view)
  const mood: Mood = s.step === 'upload' ? 'hero' : s.step === 'shots' && shot && !s.guessing && view === 'behind' ? 'shot' : 'top'
  const decor = useMemo(() => rack(size), [size])
  const balls = s.layout?.balls ?? []
  // slow devices drop resolution only; nothing in the scene is swapped mid-session (no pops or flashes)
  const [dpr, setDpr] = useState(Math.min(2, typeof window !== 'undefined' ? window.devicePixelRatio : 1))
  const software = useStore((st) => st.softwareGL)

  return (
    <Canvas
      className="stage"
      shadows={Q.has('noshadow') ? false : 'percentage'}
      frameloop={software ? 'demand' : 'always'}
      dpr={software ? 0.6 : [1, dpr]}
      gl={{ antialias: !Q.has('aa0'), powerPreference: 'high-performance', toneMapping: THREE.NeutralToneMapping, toneMappingExposure: 1.0 }}
      onCreated={({ gl }) => {
        if (isSoftwareRenderer(gl) && !PIN_HIGH) {
          useStore.setState({ softwareGL: true })
          document.body.classList.add('software')
        }
      }}
      camera={{ fov: 30, near: 0.05, far: 40, position: [0, 1.2, 3] }}
    >
      <PerformanceMonitor onDecline={() => !PIN_HIGH && setDpr((d) => Math.max(1, d - 0.5))} />
      <Suspense fallback={null}>
      <Room size={size} />
      <Table size={size} wood={s.look.wood} clothKind={s.look.cloth} />

      {s.step === 'upload' && (
        <>
          {decor.map((b) => (
            <StaticBall key={b.id} ball={b} size={size} />
          ))}
          {s.reconBusy && <Scan size={size} />}
        </>
      )}
      {s.step === 'verify' && s.layout && (
        <EditLayer
          balls={balls}
          size={size}
          selected={s.selected}
          onSelect={s.select}
          onPlace={s.placeBall}
          onRemove={s.removeBall}
          onRelabel={s.relabel}
        />
      )}
      {s.step === 'shots' && s.layout && s.guessing && (
        <GuessLayer balls={balls} size={size} guess={s.guess} legal={(id) => legalTargets(s.layout).includes(id)} onPick={s.pickGuess} />
      )}
      {s.step === 'shots' && s.layout && !s.guessing && (shot ? <ShotLayer shot={shot} balls={balls} size={size} /> : (
        <ReplayBalls balls={balls} size={size} trajectory={null} />
      ))}
      {s.step === 'shots' && s.layout && s.shotsBusy && <SearchViz balls={balls} size={size} />}
      <ReplayClock />
      <BootGate />
      </Suspense>
      <Rig mood={mood} size={size} balls={balls} shot={shot} />
      {software && <DemandDriver />}
      <ShadowDriver live={mood === 'shot'} deps={`${size}|${s.look.wood}|${s.look.cloth}|${mood}`} />
    </Canvas>
  )
}
