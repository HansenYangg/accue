import type { Shot } from '../api/types'

/** Face of the cue ball as the shooter sees it, with the exact tip contact point. */
export function StrikeDiagram({ shot }: { shot: Shot }) {
  const S = 200
  const c = S / 2
  const r = 80
  const a = shot.params.tip_a
  const b = shot.params.tip_b
  const tx = c + a * r
  const ty = c - b * r
  return (
    <svg viewBox={`0 0 ${S} ${S}`} width="100%" style={{ maxWidth: 220 }} role="img"
      aria-label={`Hit the cue ball ${shot.cues.tip_clock}`}>
      <defs>
        <radialGradient id="cb" cx="38%" cy="32%" r="75%">
          <stop offset="0%" stopColor="#ffffff" />
          <stop offset="55%" stopColor="#ece7dc" />
          <stop offset="100%" stopColor="#a9a295" />
        </radialGradient>
        <radialGradient id="tipglow">
          <stop offset="0%" stopColor="#d9bb85" stopOpacity="0.55" />
          <stop offset="100%" stopColor="#d9bb85" stopOpacity="0" />
        </radialGradient>
      </defs>
      <circle cx={c} cy={c} r={r} fill="url(#cb)" />
      <line x1={c - r} y1={c} x2={c + r} y2={c} stroke="#000" strokeOpacity="0.12" />
      <line x1={c} y1={c - r} x2={c} y2={c + r} stroke="#000" strokeOpacity="0.12" />
      {[0.25, 0.5].map((k) => (
        <circle key={k} cx={c} cy={c} r={r * k} fill="none" stroke={k === 0.5 ? '#ff9b8a' : '#000'}
          strokeOpacity={k === 0.5 ? 0.8 : 0.1} strokeDasharray={k === 0.5 ? '4 4' : undefined} />
      ))}
      <circle cx={tx} cy={ty} r={22} fill="url(#tipglow)" />
      <circle cx={tx} cy={ty} r={9} fill="#2a7bd6" stroke="#ffffff" strokeWidth="2" />
      <circle cx={tx} cy={ty} r={2.5} fill="#ffffff" />
      <text x={c} y={S - 4} textAnchor="middle" fontSize="9" fill="#ff9b8a" fontFamily="Geist Mono, monospace" letterSpacing="1.5">
        MISCUE LIMIT
      </text>
    </svg>
  )
}

export function SpeedGauge({ level, label }: { level: number; label: string }) {
  return (
    <div className="gauge" aria-label={`Speed ${level} of 7, ${label}`}>
      <div className="gauge-bars">
        {Array.from({ length: 7 }, (_, i) => (
          <span key={i} className={i < level ? 'on' : ''} style={{ height: 8 + i * 3 }} />
        ))}
      </div>
      <span className="mono">{label}</span>
    </div>
  )
}
