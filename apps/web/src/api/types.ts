// Friendly aliases over the generated OpenAPI types (npm run gen:api regenerates schema.d.ts).
import type { components } from './schema'

type S = components['schemas']
type ApiBall = S['Ball']
/** Editor ball: server-defaulted fields are optional (manual balls don't have them). */
export type Ball = Pick<ApiBall, 'id' | 'x' | 'y'> & Partial<Omit<ApiBall, 'id' | 'x' | 'y'>>
export type TableSpec = S['TableSpec']
export type TableState = S['TableState']
export type DraftTable = S['DraftTable']
export type Shot = S['Shot']
export type ShotResponse = S['ShotResponse']
export interface ShotRequest {
  table: {
    spec: { size: string; cloth_color?: string }
    balls: { id: number; x: number; y: number; colour?: string | null }[]
    player_group: string
  }
  skill: string
  max_shots: number
  explain: boolean
  call?: { target: number; pocket: string } | null
}
export type CallVerdict = S['CallVerdict']
export type ReconstructResponse = S['ReconstructResponse']
export type ImageResult = S['ImageResult']
export type Trajectory = S['Trajectory']
export type Warning = S['Warning_']

export type TableSize = '7ft' | '8ft' | '9ft'
export type PlayerGroup = 'open' | 'solids' | 'stripes'
export type Skill = 'beginner' | 'intermediate' | 'advanced'

export const BALL_RADIUS = 0.028575

/** Playing-surface dimensions (width = short side = table x, length = long side = table y). */
export const TABLE_DIMS: Record<TableSize, { w: number; l: number }> = {
  '7ft': { w: 0.9906, l: 1.9812 },
  '8ft': { w: 1.1176, l: 2.2352 },
  '9ft': { w: 1.27, l: 2.54 },
}

export const BALL_COLORS: Record<number, string> = {
  0: '#f4f1ea',
  1: '#f2b705',
  2: '#1f4fbf',
  3: '#d62828',
  4: '#5b2a86',
  5: '#f26b1d',
  6: '#127a45',
  7: '#7a1f24',
  8: '#141414',
}

export const COLOUR_INDEX: Record<string, number> = {
  yellow: 1, blue: 2, red: 3, purple: 4, orange: 5, green: 6, maroon: 7,
}

/** Display colour: the observed colour when the image showed a non-standard one. */
export function ballColor(id: number, colour?: string | null): string {
  if (colour && id !== 0 && id !== 8 && COLOUR_INDEX[colour]) return BALL_COLORS[COLOUR_INDEX[colour]]
  return BALL_COLORS[id <= 8 ? id : id - 8]
}

const COLOUR_NAMES: Record<number, string> = {
  1: 'yellow', 2: 'blue', 3: 'red', 4: 'purple', 5: 'orange', 6: 'green', 7: 'maroon',
}

/** 8-ball only needs cue / 8 / solid / stripe + colour, so that's how balls are named.
 *  Ids (0-15) stay internal: colour + type fixes the number, and 9-ball will need it. */
export function ballName(id: number, colour?: string | null): string {
  if (id === 0) return 'cue ball'
  if (id === 8) return '8-ball'
  return `${colour ?? COLOUR_NAMES[id < 8 ? id : id - 8]} ${id < 8 ? 'solid' : 'stripe'}`
}

export const capitalize = (s: string) => s.charAt(0).toUpperCase() + s.slice(1)
