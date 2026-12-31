/**
 * Synthesized billiards sound kit (no audio files, nothing to license).
 *
 * - Ball on ball: modal synthesis. A phenolic-resin ball rings at a handful of inharmonic
 *   frequencies for a few tens of milliseconds; a harder hit is louder and excites the
 *   upper modes more (brighter).
 * - Cushion: a felted rubber thump plus a faint knock from the wooden rail.
 * - Pocket: a rattle on the jaw, a drop, then the ball rolling away down the return.
 * - Cue tip: a short leather "tock".
 * - Rolling: a soft continuous cloth rumble that follows how fast the balls are moving.
 * Everything runs through a gentle compressor and a short synthetic room reverb so it sits
 * in one space instead of sounding like isolated beeps.
 */

export type ImpactKind = 'cue' | 'ball_ball' | 'cushion' | 'pocket'

interface Kit {
  a: AudioContext
  dry: GainNode
  wet: GainNode
  noise: AudioBuffer
  roll: { gain: GainNode; filter: BiquadFilterNode } | null
}

let kit: Kit | null = null

function roomImpulse(a: AudioContext): AudioBuffer {
  // a small, well-damped room: dense early reflections, ~0.5 s tail
  const len = Math.floor(a.sampleRate * 0.55)
  const buf = a.createBuffer(2, len, a.sampleRate)
  for (let ch = 0; ch < 2; ch++) {
    const d = buf.getChannelData(ch)
    for (let i = 0; i < len; i++) {
      const t = i / a.sampleRate
      d[i] = (Math.random() * 2 - 1) * Math.exp(-t / 0.09) * (t < 0.004 ? t / 0.004 : 1)
    }
  }
  return buf
}

function getKit(): Kit | null {
  try {
    if (!kit) {
      const a = new AudioContext()
      const comp = a.createDynamicsCompressor()
      comp.threshold.value = -16
      comp.knee.value = 12
      comp.ratio.value = 3
      comp.attack.value = 0.002
      comp.release.value = 0.15
      const master = a.createGain()
      master.gain.value = 0.9
      comp.connect(master).connect(a.destination)
      const dry = a.createGain()
      dry.connect(comp)
      const verb = a.createConvolver()
      verb.buffer = roomImpulse(a)
      const wet = a.createGain()
      wet.gain.value = 0.22
      wet.connect(verb).connect(comp)
      const noise = a.createBuffer(1, a.sampleRate, a.sampleRate)
      const nd = noise.getChannelData(0)
      for (let i = 0; i < nd.length; i++) nd[i] = Math.random() * 2 - 1
      kit = { a, dry, wet, noise, roll: null }
    }
    if (kit.a.state === 'suspended') void kit.a.resume()
    return kit
  } catch {
    return null
  }
}

/** Route a source to the dry bus and (a little of it) to the room. */
function send(k: Kit, node: AudioNode, gain: number, room = 1) {
  const g = k.a.createGain()
  g.gain.value = gain
  node.connect(g)
  g.connect(k.dry)
  const r = k.a.createGain()
  r.gain.value = room
  g.connect(r).connect(k.wet)
}

/** One damped sine mode. */
function mode(k: Kit, t: number, freq: number, amp: number, decay: number, room = 1) {
  const o = k.a.createOscillator()
  o.frequency.value = freq
  const env = k.a.createGain()
  env.gain.setValueAtTime(0, t)
  env.gain.linearRampToValueAtTime(amp, t + 0.0008)
  env.gain.exponentialRampToValueAtTime(0.00001, t + decay * 7)
  o.connect(env)
  send(k, env, 1, room)
  o.start(t)
  o.stop(t + decay * 7 + 0.02)
}

/** A filtered noise burst with a fast attack and exponential decay. */
function burst(k: Kit, t: number, type: BiquadFilterType, freq: number, q: number, amp: number, decay: number, room = 1) {
  const src = k.a.createBufferSource()
  src.buffer = k.noise
  src.playbackRate.value = 0.8 + Math.random() * 0.4
  const f = k.a.createBiquadFilter()
  f.type = type
  f.frequency.value = freq
  f.Q.value = q
  const env = k.a.createGain()
  env.gain.setValueAtTime(0, t)
  env.gain.linearRampToValueAtTime(amp, t + 0.0006)
  env.gain.exponentialRampToValueAtTime(0.00001, t + decay * 7)
  src.connect(f).connect(env)
  send(k, env, 1, room)
  src.start(t, Math.random() * 0.5)
  src.stop(t + decay * 7 + 0.02)
}

const jitter = (x: number, pct = 0.03) => x * (1 + (Math.random() * 2 - 1) * pct)

/** strength: roughly impact speed / 4 m/s (0..1). */
export function playImpact(kind: ImpactKind, strength = 0.6, when = 0) {
  const k = getKit()
  if (!k) return
  const t = k.a.currentTime + when
  const v = Math.min(1, Math.max(0.08, strength))
  const loud = Math.pow(v, 0.8)
  if (kind === 'ball_ball') {
    // contact click, then the ball's ringing modes (brighter for harder hits)
    burst(k, t, 'highpass', 2500, 0.7, 0.5 * loud, 0.0012, 0.6)
    const modes: [number, number, number][] = [[2780, 1, 0.012], [4190, 0.55, 0.009], [5930, 0.35 * v, 0.006], [8120, 0.22 * v, 0.004]]
    for (const [f, a, d] of modes) mode(k, t, jitter(f), 0.16 * a * loud, d * (0.8 + 0.4 * v), 0.8)
  } else if (kind === 'cushion') {
    const o = k.a.createOscillator()
    o.frequency.setValueAtTime(115, t)
    o.frequency.exponentialRampToValueAtTime(62, t + 0.09)
    const env = k.a.createGain()
    env.gain.setValueAtTime(0, t)
    env.gain.linearRampToValueAtTime(0.34 * loud, t + 0.003)
    env.gain.exponentialRampToValueAtTime(0.00001, t + 0.16)
    o.connect(env)
    send(k, env, 1, 0.7)
    o.start(t)
    o.stop(t + 0.18)
    burst(k, t, 'lowpass', 420, 0.7, 0.32 * loud, 0.012, 0.8) // felt and rubber
    mode(k, t, jitter(360), 0.05 * loud, 0.02, 1) // the wooden rail
  } else if (kind === 'pocket') {
    // jaw rattle, the drop into the pocket, and a roll away down the return
    burst(k, t, 'bandpass', 1900, 3, 0.18 * loud, 0.006)
    mode(k, t, jitter(1250), 0.06 * loud, 0.01)
    burst(k, t + 0.035, 'bandpass', 1500, 3, 0.1 * loud, 0.005)
    const drop = t + 0.09
    const o = k.a.createOscillator()
    o.frequency.setValueAtTime(140, drop)
    o.frequency.exponentialRampToValueAtTime(70, drop + 0.08)
    const env = k.a.createGain()
    env.gain.setValueAtTime(0, drop)
    env.gain.linearRampToValueAtTime(0.32 * loud, drop + 0.004)
    env.gain.exponentialRampToValueAtTime(0.00001, drop + 0.2)
    o.connect(env)
    send(k, env, 1, 1)
    o.start(drop)
    o.stop(drop + 0.22)
    // rolling away
    const src = k.a.createBufferSource()
    src.buffer = k.noise
    const f = k.a.createBiquadFilter()
    f.type = 'lowpass'
    f.frequency.value = 260
    const rg = k.a.createGain()
    rg.gain.setValueAtTime(0, drop + 0.08)
    rg.gain.linearRampToValueAtTime(0.16 * loud, drop + 0.18)
    rg.gain.exponentialRampToValueAtTime(0.00001, drop + 0.9)
    src.connect(f).connect(rg)
    send(k, rg, 1, 0.6)
    src.start(drop + 0.08)
    src.stop(drop + 0.95)
  } else {
    // leather tip on the cue ball: a short woody tock with a chalky top
    burst(k, t, 'bandpass', 950, 1.4, 0.38 * loud, 0.006, 0.7)
    mode(k, t, jitter(1320), 0.07 * loud, 0.008, 0.7)
    burst(k, t, 'highpass', 4500, 0.7, 0.06 * loud, 0.0015, 0.4)
  }
}

/** Continuous rolling on cloth: level 0..1 from the balls' total speed. */
export function setRolling(level: number) {
  const k = kit
  if (!k) {
    if (level > 0.01) getKit()
    return
  }
  if (!k.roll) {
    const src = k.a.createBufferSource()
    src.buffer = k.noise
    src.loop = true
    const filter = k.a.createBiquadFilter()
    filter.type = 'lowpass'
    filter.frequency.value = 180
    filter.Q.value = 0.5
    const gain = k.a.createGain()
    gain.gain.value = 0
    src.connect(filter).connect(gain)
    send(k, gain, 1, 0.3)
    src.start()
    k.roll = { gain, filter }
  }
  const t = k.a.currentTime
  const l = Math.min(1, Math.max(0, level))
  k.roll.gain.gain.setTargetAtTime(0.11 * Math.sqrt(l), t, 0.05)
  k.roll.filter.frequency.setTargetAtTime(150 + 260 * l, t, 0.05)
}

/**
 * Build the audio graph (context, room reverb, noise) ahead of time: on the first user gesture,
 * in idle time. Doing it on the first impact cost a ~150 ms main-thread stall mid-replay.
 */
export function primeAudioOnFirstGesture() {
  if (typeof window === 'undefined') return
  const go = () => {
    window.removeEventListener('pointerdown', go)
    window.removeEventListener('keydown', go)
    const idle = (window as unknown as { requestIdleCallback?: (cb: () => void) => void }).requestIdleCallback
    if (idle) idle(() => getKit())
    else setTimeout(() => getKit(), 50)
  }
  window.addEventListener('pointerdown', go)
  window.addEventListener('keydown', go)
}
