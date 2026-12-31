import { create } from 'zustand'
import type { Shot } from '../api/types'

/** Seconds of cue-stick stroke before the balls start moving (t runs from -PRE_ROLL). */
export const PRE_ROLL = 1.5

export interface ReplayEvent {
  t: number
  kind: 'cue' | 'ball_ball' | 'cushion' | 'pocket'
  /** 0..1, from the real ball speeds at the moment (drives loudness and brightness) */
  strength: number
}

/** Replay clock shared by the 3D scene (writer) and the controls (reader). */
interface Playback {
  t: number
  duration: number
  playing: boolean
  speed: number
  sound: boolean
  events: ReplayEvent[]
  /** rolling-noise level per trajectory frame (total ball speed, 0..1) */
  roll: number[]
  rollFps: number
  view: 'behind' | 'above'
  set: (p: Partial<Omit<Playback, 'set'>>) => void
}

export const usePlayback = create<Playback>((set) => ({
  t: 0,
  duration: 0,
  playing: false,
  speed: 1,
  sound: (() => {
    try {
      return localStorage.getItem('accue.sound') !== 'off'
    } catch {
      return true
    }
  })(),
  events: [],
  roll: [],
  rollFps: 60,
  view: 'behind',
  set: (p) => {
    if (p.sound !== undefined) {
      try {
        localStorage.setItem('accue.sound', p.sound ? 'on' : 'off')
      } catch {
        /* storage unavailable: preference just won't persist */
      }
    }
    set(p)
  },
}))

/** Replay events with physically based loudness, plus a per-frame rolling level, from a shot. */
export function soundTrack(shot: Shot): { events: ReplayEvent[]; roll: number[]; rollFps: number } {
  const fps = shot.trajectory.fps
  const tracks = new Map(shot.trajectory.tracks.map((t) => [t.id, t.frames]))
  const speedAt = (id: number, t: number) => {
    const f = tracks.get(id)
    if (!f || f.length < 2) return 0
    const i = Math.min(f.length - 2, Math.max(0, Math.floor(t * fps) - 1)) // just before the impact
    return Math.hypot(f[i + 1][0] - f[i][0], f[i + 1][1] - f[i][1]) * fps
  }
  const events: ReplayEvent[] = [{ t: 0, kind: 'cue', strength: Math.min(1, shot.params.speed_mps / 5) }]
  for (const e of shot.trajectory.events) {
    if (e.kind === 'cue') continue
    const ids = (e as { balls?: number[] }).balls ?? []
    const v = Math.max(0, ...ids.map((id) => speedAt(id, e.t)))
    events.push({ t: e.t, kind: e.kind, strength: Math.min(1, v / 3.5) })
  }
  const n = Math.max(0, ...shot.trajectory.tracks.map((t) => t.frames.length))
  const roll: number[] = []
  for (let i = 0; i < n - 1; i++) {
    let sum = 0
    for (const f of tracks.values()) {
      if (i + 1 < f.length) sum += Math.hypot(f[i + 1][0] - f[i][0], f[i + 1][1] - f[i][1]) * fps
    }
    roll.push(Math.min(1, sum / 3))
  }
  return { events, roll, rollFps: fps }
}

if (import.meta.env.DEV && typeof window !== 'undefined') {
  ;(window as unknown as { __playback: typeof usePlayback }).__playback = usePlayback
}
