import { create } from 'zustand'

/** Seconds of cue-stick stroke before the balls start moving (t runs from -PRE_ROLL). */
export const PRE_ROLL = 1.5

export interface ReplayEvent {
  t: number
  kind: 'cue' | 'ball_ball' | 'cushion' | 'pocket'
}

/** Replay clock shared by the 3D scene (writer) and the controls (reader). */
interface Playback {
  t: number
  duration: number
  playing: boolean
  speed: number
  sound: boolean
  events: ReplayEvent[]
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

/** Time-remap for drama: the clock slows briefly around each impact (bullet-time). */
export function rampFactor(t: number, events: ReplayEvent[]): number {
  let dip = 0
  for (const e of events) {
    if (e.kind === 'cushion') continue
    const d = (t - e.t) / (e.kind === 'cue' ? 0.07 : 0.06)
    dip = Math.max(dip, Math.exp(-d * d))
  }
  return 1 - 0.68 * dip
}
