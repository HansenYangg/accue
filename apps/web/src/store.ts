import { create } from 'zustand'
import { ApiError, findShots, reconstruct } from './api/client'
import type { Ball, PlayerGroup, ReconstructResponse, ShotResponse, Skill, TableSize, Warning } from './api/types'
import { BALL_RADIUS, TABLE_DIMS } from './api/types'
import type { ClothKind } from './scene/Table'
import type { WoodKind } from './scene/textures'

export type Step = 'upload' | 'verify' | 'shots'
export const MAX_FILES = 6
export const MAX_FILE_MB = 15
const ACCEPTED = ['image/jpeg', 'image/png', 'image/webp', 'image/heic', 'image/heif']
const R = BALL_RADIUS

export interface Upload {
  id: string
  file: File
  url: string
}

export interface Layout {
  size: TableSize
  cloth: string
  group: PlayerGroup
  balls: Ball[]
}

export interface Look {
  wood: WoodKind
  cloth: ClothKind
}

function loadLook(): Look {
  try {
    const v = JSON.parse(localStorage.getItem('accue.look.v2') ?? 'null')
    if (v?.wood && v?.cloth) return v
  } catch {
    /* no storage: defaults */
  }
  return { wood: 'ebony', cloth: 'red' }
}

interface State {
  look: Look
  /** WebGL is running on the CPU (e.g. Chrome with hardware acceleration off) */
  softwareGL: boolean
  setLook: (l: Partial<Look>) => void
  step: Step
  uploads: Upload[]
  uploadError: string | null
  recon: ReconstructResponse | null
  reconBusy: boolean
  reconError: ApiError | null
  layout: Layout | null
  warnings: Warning[]
  selected: number | null
  skill: Skill
  shots: ShotResponse | null
  shotsBusy: boolean
  shotsError: ApiError | null
  active: number

  addFiles: (files: FileList | File[]) => void
  removeUpload: (id: string) => void
  runReconstruct: (only?: number, corners?: (number[][] | null)[]) => Promise<void>
  startManual: () => void
  reset: () => void
  goto: (step: Step) => void

  select: (id: number | null) => void
  moveBall: (id: number, x: number, y: number) => void
  relabel: (id: number, to: number) => void
  removeBall: (id: number) => void
  addBall: (id: number) => void
  /** Add (from the tray) or move a ball to an exact spot; overlaps are nudged apart. */
  placeBall: (id: number, x: number, y: number) => void
  /** Add files and analyse straight away (replace=true starts a new table). */
  analyse: (files: FileList | File[], replace?: boolean) => void
  setGroup: (g: PlayerGroup) => void
  setSize: (s: TableSize) => void
  setSkill: (s: Skill) => void

  runShots: (call?: { target: number; pocket: string }) => Promise<void>
  setActive: (i: number) => void
  /** Training: make your own call before the engine reveals its answer. */
  train: boolean
  setTrain: (v: boolean) => void
  guessing: boolean
  guess: { target?: number; pocket?: string }
  pickGuess: (g: { target?: number; pocket?: string }) => void
  startGuess: () => void
}

let inflight: AbortController | null = null

function clampToTable(x: number, y: number, size: TableSize) {
  const { w, l } = TABLE_DIMS[size]
  return { x: Math.min(Math.max(x, R), w - R), y: Math.min(Math.max(y, R), l - R) }
}

/** Nudge a ball out of any overlap with others (keeps the editor physically valid). */
function resolveOverlap(balls: Ball[], id: number, size: TableSize): Ball[] {
  const out = balls.map((b) => ({ ...b }))
  const me = out.find((b) => b.id === id)
  if (!me) return out
  for (let iter = 0; iter < 12; iter++) {
    let moved = false
    for (const o of out) {
      if (o.id === id) continue
      const dx = me.x - o.x
      const dy = me.y - o.y
      const d = Math.hypot(dx, dy)
      if (d < 2 * R) {
        const ux = d > 1e-9 ? dx / d : 1
        const uy = d > 1e-9 ? dy / d : 0
        me.x = o.x + ux * (2 * R + 1e-4)
        me.y = o.y + uy * (2 * R + 1e-4)
        moved = true
      }
    }
    const c = clampToTable(me.x, me.y, size)
    me.x = c.x
    me.y = c.y
    if (!moved) break
  }
  return out
}

function freeSpot(balls: Ball[], size: TableSize) {
  const { w, l } = TABLE_DIMS[size]
  for (let k = 0; k < 400; k++) {
    // deterministic spiral from the centre so new balls appear somewhere sensible
    const a = k * 2.399963
    const r = 0.02 * Math.sqrt(k) * 3
    const p = clampToTable(w / 2 + r * Math.sin(a), l * 0.62 + r * Math.cos(a), size)
    if (balls.every((b) => Math.hypot(b.x - p.x, b.y - p.y) >= 2 * R + 0.002)) return p
  }
  return { x: w / 2, y: l / 2 }
}

/** 8-ball legal targets for the shooter (mirror of the backend rules). */
export function legalTargets(layout: Layout | null): number[] {
  if (!layout) return []
  const on = new Set(layout.balls.map((b) => b.id))
  const solids = [1, 2, 3, 4, 5, 6, 7].filter((i) => on.has(i))
  const stripes = [9, 10, 11, 12, 13, 14, 15].filter((i) => on.has(i))
  const own = layout.group === 'solids' ? solids : layout.group === 'stripes' ? stripes : [...solids, ...stripes]
  return own.length ? own : on.has(8) ? [8] : []
}

export function layoutIssues(layout: Layout | null): string[] {
  if (!layout) return ['No table yet.']
  const issues: string[] = []
  const ids = layout.balls.map((b) => b.id)
  if (!ids.includes(0)) issues.push('Place the cue ball.')
  const dupes = ids.filter((id, i) => ids.indexOf(id) !== i)
  if (dupes.length) issues.push(`Two balls are labelled ${[...new Set(dupes)].join(', ')}.`)
  if (ids.filter((i) => i !== 0).length === 0) issues.push('Add at least one object ball.')
  return issues
}

export const useStore = create<State>((set, get) => ({
  look: loadLook(),
  softwareGL: false,
  setLook: (l) => {
    const look = { ...get().look, ...l }
    try {
      localStorage.setItem('accue.look.v2', JSON.stringify(look))
    } catch {
      /* fine: it just won't be remembered */
    }
    set({ look })
  },
  step: 'upload',
  uploads: [],
  uploadError: null,
  recon: null,
  reconBusy: false,
  reconError: null,
  layout: null,
  warnings: [],
  selected: null,
  skill: 'intermediate',
  shots: null,
  shotsBusy: false,
  shotsError: null,
  active: 0,

  addFiles: (files) => {
    const list = Array.from(files)
    const current = get().uploads
    const errors: string[] = []
    const accepted: Upload[] = []
    for (const f of list) {
      const typeOk = ACCEPTED.includes(f.type) || /\.(heic|heif)$/i.test(f.name)
      if (!typeOk) {
        errors.push(`${f.name} isn't an image (use JPEG, PNG, WebP or HEIC).`)
        continue
      }
      if (f.size > MAX_FILE_MB * 2 ** 20) {
        errors.push(`${f.name} is larger than ${MAX_FILE_MB} MB.`)
        continue
      }
      if (current.length + accepted.length >= MAX_FILES) {
        errors.push(`Up to ${MAX_FILES} images of the same position.`)
        break
      }
      accepted.push({ id: crypto.randomUUID(), file: f, url: URL.createObjectURL(f) })
    }
    set({ uploads: [...current, ...accepted], uploadError: errors[0] ?? null, reconError: null })
  },

  removeUpload: (id) => {
    const u = get().uploads.find((x) => x.id === id)
    if (u) URL.revokeObjectURL(u.url)
    set({ uploads: get().uploads.filter((x) => x.id !== id), reconError: null })
  },

  runReconstruct: async (only, corners) => {
    inflight?.abort()
    inflight = new AbortController()
    let uploads = get().uploads
    if (only !== undefined) {
      uploads = [uploads[only]]
      set({ uploads })
    }
    set({ reconBusy: true, reconError: null })
    try {
      const recon = await reconstruct(
        uploads.map((u) => u.file),
        inflight.signal,
        corners,
      )
      const t = recon.table
      set({
        recon,
        reconBusy: false,
        layout: t
          ? {
              size: t.spec.size as TableSize,
              cloth: t.spec.cloth_color ?? '#1f6fa8',
              group: (t.player_group ?? 'open') as PlayerGroup,
              balls: t.balls,
            }
          : null,
        warnings: t?.warnings ?? [],
        shots: null,
        step: recon.conflict ? 'upload' : 'verify',
      })
    } catch (e) {
      if ((e as Error).name === 'AbortError') return
      set({ reconBusy: false, reconError: e instanceof ApiError ? e : new ApiError('unknown', String(e)) })
    }
  },

  startManual: () => {
    const size: TableSize = '9ft'
    const { w, l } = TABLE_DIMS[size]
    set({
      recon: null,
      warnings: [],
      shots: null,
      layout: {
        size,
        cloth: '#17506e',
        group: 'open',
        balls: [{ id: 0, x: w / 2, y: l * 0.25, confidence: 1, source: 'manual' }],
      },
      step: 'verify',
    })
  },

  reset: () => {
    get().uploads.forEach((u) => URL.revokeObjectURL(u.url))
    set({
      step: 'upload', uploads: [], recon: null, layout: null, shots: null, warnings: [],
      reconError: null, shotsError: null, uploadError: null, selected: null, active: 0,
    })
  },

  goto: (step) => set({ step, guessing: false }),

  select: (id) => set({ selected: id }),

  moveBall: (id, x, y) => {
    const L = get().layout
    if (!L) return
    const c = clampToTable(x, y, L.size)
    const balls = L.balls.map((b) => (b.id === id ? { ...b, ...c, source: 'edited' as const, confidence: 1, flags: [] } : b))
    set({ layout: { ...L, balls: resolveOverlap(balls, id, L.size) }, shots: null })
  },

  relabel: (id, to) => {
    const L = get().layout
    if (!L) return
    if (id === to) {
      // re-picking the same label = "yes, that's right": clear the uncertainty flag
      set({ layout: { ...L, balls: L.balls.map((b) => (b.id === id ? { ...b, flags: [], confidence: 1, source: 'edited' as const } : b)) } })
      return
    }
    // swap labels if the target number is already on the table
    // an explicit pick defines the colour, so drop any observed-colour override
    const balls = L.balls.map((b) => {
      if (b.id === id) return { ...b, id: to, source: 'edited' as const, confidence: 1, flags: [], colour: undefined }
      if (b.id === to) return { ...b, id, source: 'edited' as const, colour: undefined }
      return b
    })
    set({ layout: { ...L, balls }, selected: to, shots: null })
  },

  removeBall: (id) => {
    const L = get().layout
    if (!L) return
    set({ layout: { ...L, balls: L.balls.filter((b) => b.id !== id) }, selected: null, shots: null })
  },

  addBall: (id) => {
    const L = get().layout
    if (!L || L.balls.some((b) => b.id === id)) return
    const p = freeSpot(L.balls, L.size)
    set({
      layout: { ...L, balls: [...L.balls, { id, ...p, confidence: 1, source: 'manual' }] },
      selected: id,
      shots: null,
    })
  },

  placeBall: (id, x, y) => {
    const L = get().layout
    if (!L) return
    const c = clampToTable(x, y, L.size)
    const exists = L.balls.some((b) => b.id === id)
    const balls = exists
      ? L.balls.map((b) => (b.id === id ? { ...b, ...c, source: 'edited' as const, confidence: 1, flags: [] } : b))
      : [...L.balls, { id, ...c, confidence: 1, source: 'manual' as const }]
    set({ layout: { ...L, balls: resolveOverlap(balls, id, L.size) }, shots: null })
  },

  analyse: (files, replace = false) => {
    if (replace) {
      get().uploads.forEach((u) => URL.revokeObjectURL(u.url))
      set({ uploads: [] })
    }
    get().addFiles(files)
    if (get().uploads.length) void get().runReconstruct()
  },

  setGroup: (group) => {
    const L = get().layout
    if (L) set({ layout: { ...L, group }, shots: null })
  },

  setSize: (size) => {
    const L = get().layout
    if (!L || L.size === size) return
    const a = TABLE_DIMS[L.size]
    const b = TABLE_DIMS[size]
    const balls = L.balls.map((ball) => ({
      ...ball,
      ...clampToTable((ball.x * b.w) / a.w, (ball.y * b.l) / a.l, size),
    }))
    set({ layout: { ...L, size, balls }, shots: null })
  },

  setSkill: (skill) => set({ skill, shots: null }),

  runShots: async (call) => {
    const L = get().layout
    if (!L || layoutIssues(L).length) return
    inflight?.abort()
    inflight = new AbortController()
    set({ shotsBusy: true, shotsError: null, shots: null, step: 'shots', active: 0, guessing: false })
    try {
      const shots = await findShots(
        {
          table: {
            spec: { size: L.size, cloth_color: L.cloth },
            balls: L.balls.map(({ id, x, y, colour }) => ({ id, x, y, colour: colour ?? null })),
            player_group: L.group,
          },
          skill: get().skill,
          max_shots: 4,
          explain: true,
          call: call ?? null,
        },
        inflight.signal,
      )
      set({ shots, shotsBusy: false })
    } catch (e) {
      if ((e as Error).name === 'AbortError') return
      set({ shotsBusy: false, shotsError: e instanceof ApiError ? e : new ApiError('unknown', String(e)) })
    }
  },

  setActive: (active) => set({ active }),

  train: false, // "guess first" mode is switched off in the UI for now
  setTrain: (train) => {
    try {
      localStorage.setItem('accue.train', train ? 'on' : 'off')
    } catch {
      /* not remembered */
    }
    set({ train })
  },
  guessing: false,
  guess: {},
  startGuess: () => {
    const L = get().layout
    if (!L || layoutIssues(L).length) return
    set({ step: 'shots', guessing: true, guess: {}, shots: null, shotsError: null })
  },
  pickGuess: (g) => {
    const guess = { ...get().guess, ...g }
    set({ guess })
    if (guess.target !== undefined && guess.pocket !== undefined) {
      set({ guessing: false })
      void get().runShots({ target: guess.target, pocket: guess.pocket })
    }
  },
}))

// dev-only handle for automated UI tests (eval/ui_smoke.py)
if (import.meta.env.DEV && typeof window !== 'undefined') {
  ;(window as unknown as { __accue: typeof useStore }).__accue = useStore
}
