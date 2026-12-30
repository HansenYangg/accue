/** Tiny synthesized sound kit (no audio files): ball clack, cushion thud, pocket drop, cue tip. */

let ctx: AudioContext | null = null

function audio(): AudioContext | null {
  try {
    ctx ??= new AudioContext()
    if (ctx.state === 'suspended') void ctx.resume()
    return ctx
  } catch {
    return null
  }
}

function noiseBurst(a: AudioContext, dur: number): AudioBufferSourceNode {
  const buf = a.createBuffer(1, Math.ceil(a.sampleRate * dur), a.sampleRate)
  const d = buf.getChannelData(0)
  for (let i = 0; i < d.length; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / d.length, 3)
  const src = a.createBufferSource()
  src.buffer = buf
  return src
}

function out(a: AudioContext, gain: number): GainNode {
  const g = a.createGain()
  g.gain.value = gain
  g.connect(a.destination)
  return g
}

export function playImpact(kind: 'cue' | 'ball_ball' | 'cushion' | 'pocket', strength = 1) {
  const a = audio()
  if (!a) return
  const now = a.currentTime
  const v = Math.min(1, Math.max(0.15, strength))
  if (kind === 'ball_ball') {
    // phenolic resin clack: bright band-passed transient + a short ring
    const n = noiseBurst(a, 0.04)
    const f = a.createBiquadFilter()
    f.type = 'bandpass'
    f.frequency.value = 3600 + Math.random() * 600
    f.Q.value = 6
    n.connect(f).connect(out(a, 0.55 * v))
    n.start(now)
    const o = a.createOscillator()
    o.frequency.value = 2400 + Math.random() * 300
    const g = out(a, 0)
    g.gain.setValueAtTime(0.08 * v, now)
    g.gain.exponentialRampToValueAtTime(0.0001, now + 0.06)
    o.connect(g)
    o.start(now)
    o.stop(now + 0.07)
  } else if (kind === 'cushion') {
    const o = a.createOscillator()
    o.type = 'sine'
    o.frequency.setValueAtTime(150, now)
    o.frequency.exponentialRampToValueAtTime(70, now + 0.12)
    const g = out(a, 0)
    g.gain.setValueAtTime(0.22 * v, now)
    g.gain.exponentialRampToValueAtTime(0.0001, now + 0.16)
    o.connect(g)
    o.start(now)
    o.stop(now + 0.18)
  } else if (kind === 'pocket') {
    // the ball drops through the leather: low knock, then a rattle down the return
    for (let k = 0; k < 4; k++) {
      const n = noiseBurst(a, 0.05)
      const f = a.createBiquadFilter()
      f.type = 'lowpass'
      f.frequency.value = 700 - k * 120
      n.connect(f).connect(out(a, (0.35 - k * 0.07) * v))
      n.start(now + k * 0.11)
    }
  } else {
    // leather tip on the cue ball: soft, woody tock
    const n = noiseBurst(a, 0.03)
    const f = a.createBiquadFilter()
    f.type = 'bandpass'
    f.frequency.value = 1400
    f.Q.value = 2
    n.connect(f).connect(out(a, 0.4 * v))
    n.start(now)
  }
}
