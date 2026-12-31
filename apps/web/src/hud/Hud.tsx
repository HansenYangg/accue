import { useEffect, useRef, useState } from 'react'
import { ballColor, ballName, capitalize, type PlayerGroup, type Shot, type TableSize } from '../api/types'
import { PhotoOverlay } from '../features/verify/PhotoOverlay'
import { PRE_ROLL, soundTrack, usePlayback } from '../scene/playback'
import { layoutIssues, legalTargets, useStore } from '../store'
import { SpeedGauge, StrikeDiagram } from '../ui/StrikeDiagram'
import { CursorRing, Reveal, useMagnetic } from './motion'


function useColourOf() {
  const balls = useStore((s) => s.layout?.balls ?? [])
  return (id: number) => balls.find((b) => b.id === id)?.colour ?? null
}

/** "Bank: red stripe → top-left corner", "Safety off the 8-ball", "Combo: blue solid → red stripe → …" */
function shotTitle(shot: Shot, colourOf: (id: number) => string | null): string {
  const name = (id: number) => ballName(id, colourOf(id))
  switch (shot.type) {
    case 'safety':
      return `Safety off the ${name(shot.target_ball)}`
    case 'kick':
      return `Kick: ${name(shot.target_ball)} → ${shot.cues.pocket_name}`
    case 'combo':
      return `Combo: ${name(shot.via_ball ?? 0)} → ${name(shot.target_ball)} → ${shot.cues.pocket_name}`
    case 'kiss':
      return `Kiss: ${name(shot.target_ball)} → ${shot.cues.pocket_name}`
    case 'bank':
      return `Bank: ${name(shot.target_ball)} → ${shot.cues.pocket_name}`
    default:
      return `${capitalize(name(shot.target_ball))} → ${shot.cues.pocket_name}`
  }
}

const TYPE_LABEL: Record<string, string> = { direct: '', bank: 'bank', kick: 'kick', combo: 'combo', kiss: 'kiss', safety: 'safety' }

function Dot({ id, size = 14, colour }: { id: number; size?: number; colour?: string | null }) {
  const c = ballColor(id, colour)
  return (
    <span
      className="dot-ball"
      style={{
        width: size,
        height: size,
        background: id > 8 ? `linear-gradient(180deg,#f4f1ea 0 28%,${c} 28% 72%,#f4f1ea 72%)` : c,
      }}
    />
  )
}

/* ---------------------------------------------------------------- empty state */

function Hero({ onPick }: { onPick: () => void }) {
  const { reconBusy, reconError, uploadError, recon, uploads, runReconstruct, startManual } = useStore()
  const conflict = recon?.conflict
  return (
    <section className={`hero-hud ${reconBusy ? 'busy' : ''}`}>
      <p className="eyebrow">8-ball shot finder</p>
      <h1 className="reveal">
        <Reveal words={['Drop', 'a', 'screenshot.']} delay={0.35} />
        <br />
        <Reveal words={['Get', 'the', 'shot.']} delay={0.55} accent={[2]} />
      </h1>
      <p className="lead">Real ball physics on your exact layout. Where to aim, where to hit the cue ball, and why.</p>
      {conflict ? (
        <div className="conflict">
          <p>{conflict.message}</p>
          <div className="conflict-row">
            {uploads.map((u, i) => (
              <button key={u.id} onClick={() => runReconstruct(i)}>
                <img src={u.url} alt={`Image ${i + 1}`} />
                <span>Use this one</span>
              </button>
            ))}
          </div>
        </div>
      ) : (
        <>
          <div className="hero-actions">
            <button className="cta magnetic" onClick={onPick} disabled={reconBusy}>
              {reconBusy ? 'Reading the table…' : 'Choose an image'}
            </button>
            {!reconBusy && (
              <button className="quiet magnetic" onClick={startManual}>
                Set up by hand
              </button>
            )}
          </div>
          <span className="hint">or drop / paste an image anywhere</span>
        </>
      )}
      {(reconError || uploadError) && <p className="err">{reconError?.message ?? uploadError}</p>}
    </section>
  )
}

/* ---------------------------------------------------------------- edit */

const WOODS = [
  { k: 'ebony', name: 'Dark walnut', c: '#2e1d15' },
  { k: 'walnut', name: 'Walnut', c: '#6a4630' },
  { k: 'oak', name: 'Oak', c: '#8b6238' },
] as const
const CLOTH_SW = [
  { k: 'red', name: 'Red', c: '#8e1d24' },
  { k: 'tournament', name: 'Tournament blue', c: '#134a6b' },
  { k: 'green', name: 'Championship green', c: '#1d5a38' },
  { k: 'graphite', name: 'Graphite', c: '#2a2f34' },
] as const

function LookPicker() {
  const [open, setOpen] = useState(false)
  const { look, setLook } = useStore()
  return (
    <div className="look">
      <button className="round" onClick={() => setOpen(!open)} title="Table finish" aria-expanded={open}>
        ◐
      </button>
      {open && (
        <div className="look-pop" onMouseLeave={() => setOpen(false)}>
          <p>Rails</p>
          <div className="look-row">
            {WOODS.map((w) => (
              <button key={w.k} className={`sw big ${look.wood === w.k ? 'on' : ''}`} style={{ background: w.c }}
                onClick={() => setLook({ wood: w.k })} title={w.name} aria-label={w.name} />
            ))}
          </div>
          <p>Cloth</p>
          <div className="look-row">
            {CLOTH_SW.map((c) => (
              <button key={c.k} className={`sw big ${look.cloth === c.k ? 'on' : ''}`} style={{ background: c.c }}
                onClick={() => setLook({ cloth: c.k })} title={c.name} aria-label={c.name} />
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

function EditBar({ onFixEdges }: { onFixEdges?: () => void }) {
  const s = useStore()
  const L = s.layout!
  const issues = layoutIssues(L)
  const cueMissing = !L.balls.some((b) => b.id === 0)
  const unsure = L.balls.filter((b) => (b.flags ?? []).includes('low_confidence'))
  const nextUnsure = () => {
    const i = unsure.findIndex((b) => b.id === s.selected)
    s.select(unsure[(i + 1) % unsure.length].id)
  }
  const hint = cueMissing
    ? 'Drag the glowing cue ball from the tray onto the table'
    : issues[0] ?? 'Drag balls to adjust · tap one to change it · drag off the table to remove'
  return (
    <div className="dock">
      <p className={`dock-hint ${cueMissing ? 'warn' : ''}`}>
        {hint}
        {unsure.length > 0 && (
          <>
            {' · '}
            <button className="inline-link warn" onClick={nextUnsure}>
              check {unsure.length} uncertain ball{unsure.length > 1 ? 's' : ''}
            </button>
          </>
        )}
        {onFixEdges && (
          <>
            {' · '}
            <button className="inline-link" onClick={onFixEdges}>positions off? fix table edges</button>
          </>
        )}
      </p>
      <div className="bar">
        <div className="seg">
          {(['open', 'solids', 'stripes'] as PlayerGroup[]).map((g) => (
            <button key={g} className={L.group === g ? 'on' : ''} onClick={() => s.setGroup(g)}>
              {g === 'open' ? 'Open table' : `I'm ${g}`}
            </button>
          ))}
        </div>
        <div className="seg small">
          {(['7ft', '8ft', '9ft'] as TableSize[]).map((t) => (
            <button key={t} className={L.size === t ? 'on' : ''} onClick={() => s.setSize(t)}>
              {t}
            </button>
          ))}
        </div>
        <button className="cta magnetic" disabled={issues.length > 0 || s.shotsBusy} onClick={() => s.runShots()}>
          Find the shot
        </button>
      </div>
    </div>
  )
}

/* ---------------------------------------------------------------- shots */

function WhyText({ text }: { text: string }) {
  const [open, setOpen] = useState(false)
  return (
    <p className={`why ${open ? 'open' : ''}`} onClick={() => setOpen(!open)}>
      {text}
    </p>
  )
}

function ViewToggle() {
  const view = usePlayback((p) => p.view)
  const set = usePlayback((p) => p.set)
  return (
    <button className="slow" onClick={() => set({ view: view === 'behind' ? 'above' : 'behind' })} title="Camera">
      {view === 'behind' ? 'overhead' : 'behind cue'}
    </button>
  )
}

function SoundToggle() {
  const sound = usePlayback((p) => p.sound)
  const set = usePlayback((p) => p.set)
  return (
    <button className={`slow ${sound ? 'on' : ''}`} onClick={() => set({ sound: !sound })} aria-label={sound ? 'Mute' : 'Sound on'} title={sound ? 'Mute' : 'Sound on'}>
      {sound ? '♪' : '♪̸'}
    </button>
  )
}

/** Scrub bar driven straight from the replay clock (no React render per frame). */
function Scrubber() {
  const ref = useRef<HTMLInputElement>(null)
  const duration = usePlayback((p) => p.duration)
  useEffect(
    () =>
      usePlayback.subscribe((p) => {
        if (ref.current && document.activeElement !== ref.current) ref.current.value = String(Math.max(0, p.t))
      }),
    [],
  )
  return (
    <input ref={ref} type="range" min={0} max={duration} step={0.001} defaultValue={0}
      onChange={(e) => usePlayback.getState().set({ t: Number(e.target.value), playing: false })} aria-label="Scrub" />
  )
}

function ReplayControls() {
  const playing = usePlayback((p) => p.playing)
  const speed = usePlayback((p) => p.speed)
  const done = usePlayback((p) => p.t >= p.duration && p.t > 0)
  const set = usePlayback((p) => p.set)
  return (
    <div className="replay-row">
      <button className="play" onClick={() => set({ playing: !playing, t: done ? -PRE_ROLL : usePlayback.getState().t })} aria-label={playing ? 'Pause' : 'Play'}>
        {playing ? '❚❚' : done ? '↺' : '▶'}
      </button>
      <Scrubber />
      <button className={`slow ${speed < 1 ? 'on' : ''}`} onClick={() => set({ speed: speed < 1 ? 1 : 0.35 })}>
        slow-mo
      </button>
      <ViewToggle />
      <SoundToggle />
    </div>
  )
}

function ShotCard({ shot }: { shot: Shot }) {
  const colourOf = useColourOf()
  const safety = shot.type === 'safety'
  return (
    <aside className="card">
      <header>
        <Dot id={shot.target_ball} size={18} colour={colourOf(shot.target_ball)} />
        <div>
          <h3>{shotTitle(shot, colourOf)}</h3>
          <span className="sub">
            {safety
              ? `${Math.round(shot.p_make * 100)}% clean hit · leaves them ${Math.round((1 - shot.position_value) * 10)}/10`
              : `${Math.round(shot.p_make * 100)}% make · ${shot.difficulty}`}
            {!safety && shot.scratch_risk >= 0.05 ? ` · ${Math.round(shot.scratch_risk * 100)}% scratch` : ''}
          </span>
        </div>
      </header>
      <div className="how">
        <StrikeDiagram shot={shot} />
        <dl>
          <dt>Hit</dt>
          <dd>
            {shot.cues.tip_clock} <small>{shot.cues.tip_summary}</small>
          </dd>
          <dt>Speed</dt>
          <dd>
            <SpeedGauge level={shot.cues.speed_level} label={shot.cues.speed_label} />
          </dd>
          <dt>Aim</dt>
          <dd>
            {safety
              ? 'Contact as shown by the ghost ball'
              : shot.type === 'kick'
                ? 'Aim at the rail point on the line'
                : shot.cues.cut_angle_deg < 2
                  ? 'Straight in'
                  : `${shot.cues.cut_angle_deg.toFixed(0)}° cut, at the ghost ball`}
          </dd>
        </dl>
      </div>
      <div className="legend" aria-hidden="true">
        <span><i className="lg-shot" />shot</span>
        {!safety && <span><i className="lg-obj" />object ball</span>}
        <span><i className="lg-cue" />cue ball after</span>
      </div>
      <WhyText text={shot.explanation} />
      <ReplayControls />
    </aside>
  )
}

function GuessPrompt() {
  const { guess, layout, pickGuess, runShots } = useStore()
  const legal = legalTargets(layout)
  return (
    <div className="dock">
      <p className="dock-hint warn">
        {guess.target === undefined ? 'Your call: tap the ball you would shoot' : `Now tap the pocket for the ${ballName(guess.target, layout?.balls.find((b) => b.id === guess.target)?.colour)}`}
      </p>
      <div className="bar">
        <button className="level" onClick={() => pickGuess({ target: guess.target ?? legal[0], pocket: '' })}>I'd play safe</button>
        <button className="level" onClick={() => runShots()}>Skip, just show me</button>
      </div>
    </div>
  )
}

function Verdict() {
  const { shots, active, setActive } = useStore()
  const v = shots?.verdict
  if (!v) return null
  const good = v.rank === 1
  const mine = v.shot ? shots!.shots.findIndex((s) => s.rank === v.shot!.rank) : -1
  return (
    <div className={`verdict ${good ? 'good' : v.shot ? 'ok' : 'bad'}`} role="status">
      <span className="v-dot" />
      <span>{v.message}</span>
      {mine >= 0 && !good && (
        <button className="inline-link" onClick={() => setActive(active === mine ? 0 : mine)}>
          {active === mine ? 'back to the best' : 'replay your call'}
        </button>
      )}
    </div>
  )
}

/** What the engine is doing, so a long search in a hard position never looks like a hang. */
function BusyStatus() {
  const [secs, setSecs] = useState(0)
  useEffect(() => {
    const t0 = performance.now()
    const id = setInterval(() => setSecs((performance.now() - t0) / 1000), 500)
    return () => clearInterval(id)
  }, [])
  const msg =
    secs < 6 ? 'Simulating thousands of strokes…'
      : secs < 16 ? 'Tricky position: trying kicks, banks and combinations…'
        : 'Hard position: sweeping every angle and spin for anything that works…'
  return (
    <div className="pill-status" role="status">
      <span className="spin" /> {msg}
    </div>
  )
}

function ShotsHud() {
  const { shots, shotsBusy, shotsError, active, setActive, goto, runShots, guessing } = useStore()
  const colourOf = useColourOf()
  const shot = shots?.shots[active] ?? null
  useEffect(() => {
    if (!shot) return
    usePlayback.getState().set({
      t: -PRE_ROLL, duration: shot.trajectory.duration, playing: false, speed: 1,
      ...soundTrack(shot),
    })
    const id = setTimeout(() => usePlayback.getState().set({ playing: true }), 1100) // as the camera settles
    return () => clearTimeout(id)
  }, [shot])
  if (guessing) {
    return (
      <>
        <button className="back" onClick={() => goto('verify')}>← Edit layout</button>
        <GuessPrompt />
      </>
    )
  }
  return (
    <>
      <button className="back" onClick={() => goto('verify')}>
        ← Edit layout
      </button>
      <Verdict />
      {shotsBusy && <BusyStatus />}
      {shotsError && (
        <div className="pill-status err">
          {shotsError.message} <button onClick={() => runShots()}>Retry</button>
        </div>
      )}
      {shots && (
        <nav className="shot-list" aria-label="Shot options">
          {shots.shots.map((s, i) => (
            <button key={s.rank} className={i === active ? 'on' : ''} onClick={() => setActive(i)}>
              <span className="n">{s.rank}</span>
              <Dot id={s.target_ball} colour={colourOf(s.target_ball)} />
              <span className="t">
                {capitalize(ballName(s.target_ball, colourOf(s.target_ball)))}
                {TYPE_LABEL[s.type] && <em className="tag">{TYPE_LABEL[s.type]}</em>}
              </span>
              <span className="p">{s.type === 'safety' ? 'safe' : `${Math.round(s.p_make * 100)}%`}</span>
            </button>
          ))}
          {shots.message && <p className="msg">{shots.message}</p>}
        </nav>
      )}
      {shot && <ShotCard shot={shot} />}
    </>
  )
}

/* ---------------------------------------------------------------- shell */

/** Shown when the browser renders 3D without the GPU (e.g. Chrome with hardware acceleration off). */
function SoftwareNotice() {
  const [hidden, setHidden] = useState(false)
  if (hidden) return null
  return (
    <div className="sw-notice" role="status">
      <span>
        Your browser is drawing 3D without the graphics card, so motion is paused. In Chrome, turn on
        <b> Settings → System → Use graphics acceleration</b>, then relaunch.
      </span>
      <button className="pk" onClick={() => setHidden(true)} aria-label="Dismiss">✕</button>
    </div>
  )
}

export function Hud() {
  const s = useStore()
  const input = useRef<HTMLInputElement>(null)
  const [over, setOver] = useState(false)
  const [compare, setCompare] = useState(false)

  useEffect(() => {
    const files = (list: FileList | null | undefined) => Array.from(list ?? []).filter((f) => f.type.startsWith('image/') || /\.hei[cf]$/i.test(f.name))
    const onPaste = (e: ClipboardEvent) => {
      const f = files(e.clipboardData?.files)
      if (f.length) useStore.getState().analyse(f, useStore.getState().step === 'upload')
    }
    const onOver = (e: DragEvent) => {
      e.preventDefault()
      setOver(true)
    }
    const onLeave = (e: DragEvent) => {
      if (!e.relatedTarget) setOver(false)
    }
    const onDrop = (e: DragEvent) => {
      e.preventDefault()
      setOver(false)
      const f = files(e.dataTransfer?.files)
      if (f.length) useStore.getState().analyse(f, useStore.getState().step === 'upload')
    }
    window.addEventListener('paste', onPaste)
    window.addEventListener('dragover', onOver)
    window.addEventListener('dragleave', onLeave)
    window.addEventListener('drop', onDrop)
    return () => {
      window.removeEventListener('paste', onPaste)
      window.removeEventListener('dragover', onOver)
      window.removeEventListener('dragleave', onLeave)
      window.removeEventListener('drop', onDrop)
    }
  }, [])

  useMagnetic()
  const first = s.uploads[0]
  return (
    <div className={`hud ${over ? 'dropping' : ''} ${compare ? 'modal-open' : ''}`}>
      <input ref={input} type="file" accept="image/*,.heic,.heif" multiple hidden
        onChange={(e) => {
          if (e.target.files) s.analyse(e.target.files, true)
          e.target.value = ''
        }} />
      <CursorRing />
      <button className="brand" onClick={s.reset} aria-label="accue, start over">
        <span className="mark" aria-hidden="true" />
        accue
      </button>
      <div className="corner">
        <LookPicker />
      {s.step !== 'upload' && (
        <>
          {first && s.recon && (
            <button className="thumb" onClick={() => setCompare(true)} title="Compare with your image">
              <img src={first.url} alt="Your image" />
            </button>
          )}
          <button className="round" onClick={() => input.current?.click()} title="New image">
            +
          </button>
        </>
      )}
      </div>
      {s.softwareGL && <SoftwareNotice />}
      {s.step === 'upload' && <Hero onPick={() => input.current?.click()} />}
      {s.step === 'verify' && s.layout && <EditBar onFixEdges={s.recon ? () => setCompare(true) : undefined} />}
      {s.step === 'shots' && <ShotsHud />}
      {over && <div className="drop-veil">Drop to read the table</div>}
      {compare && s.recon && (
        <div className="modal" onClick={() => setCompare(false)}>
          <div className="modal-body" onClick={(e) => e.stopPropagation()}>
            <PhotoOverlay uploads={s.uploads} images={s.recon.images} selected={s.selected} onSelect={s.select}
              onCorners={(i, c) => {
                setCompare(false)
                void s.runReconstruct(undefined, s.uploads.map((_, k) => (k === i ? c : null)))
              }} />
            <button className="quiet" onClick={() => setCompare(false)}>Close</button>
          </div>
        </div>
      )}
    </div>
  )
}
