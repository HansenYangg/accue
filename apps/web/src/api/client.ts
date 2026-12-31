import type { ReconstructResponse, ShotRequest, ShotResponse } from './types'

export class ApiError extends Error {
  code: string
  imageIndex: number | null
  constructor(code: string, message: string, imageIndex: number | null = null) {
    super(message)
    this.code = code
    this.imageIndex = imageIndex
  }
}

async function handle<T>(res: Response): Promise<T> {
  if (res.ok) return (await res.json()) as T
  let code = 'server_error'
  let message =
    res.status === 404 || res.status === 405
      ? "The analysis server isn't connected to this site yet."
      : res.status === 502 || res.status === 503 || res.status === 504
      ? "The analysis server isn't responding right now (it may be restarting). Give it a few seconds and try again."
      : res.status === 413
        ? 'That image is too large to upload. Try a smaller screenshot or photo.'
        : `Something went wrong on our side (error ${res.status}). Please try again.`
  let imageIndex: number | null = null
  try {
    const body = await res.json()
    if (body?.error) {
      code = body.error.code ?? code
      message = body.error.message ?? message
      imageIndex = body.error.image_index ?? null
    }
  } catch {
    /* non-JSON error body */
  }
  throw new ApiError(code, message, imageIndex)
}

/** Where the analysis server lives. Empty = same origin (local dev, via Vite's /api proxy).
 *  In production set VITE_API_URL (e.g. https://you-accue.hf.space) in the host's env vars. */
const API_BASE = ((import.meta.env.VITE_API_URL as string | undefined) ?? '').replace(/\/+$/, '')

const TIMEOUT_MS = 180_000 // the hardest positions take ~30 s; anything near this means the server is stuck

async function request<T>(input: string, init: RequestInit): Promise<T> {
  // our own timeout, separate from the caller's cancel signal (a cancel stays a silent AbortError)
  const timer = new AbortController()
  const id = setTimeout(() => timer.abort(), TIMEOUT_MS)
  const outer = init.signal
  const onOuter = () => timer.abort()
  outer?.addEventListener('abort', onOuter)
  let res: Response
  try {
    res = await fetch(API_BASE + input, { ...init, signal: timer.signal })
  } catch (e) {
    if (outer?.aborted) throw e // cancelled by the app (a newer request replaced this one)
    if (timer.signal.aborted) {
      throw new ApiError('timeout', 'This is taking far longer than it should, so it was stopped. Please try again; if it keeps happening, move a ball slightly.')
    }
    throw new ApiError('offline', "Can't reach the accue server. Check your connection and try again.")
  } finally {
    clearTimeout(id)
    outer?.removeEventListener('abort', onOuter)
  }
  return handle<T>(res)
}

export function reconstruct(files: File[], signal?: AbortSignal, corners?: (number[][] | null)[]): Promise<ReconstructResponse> {
  const form = new FormData()
  files.forEach((f) => form.append('files', f, f.name))
  if (corners) form.append('corners', JSON.stringify(corners))
  return request<ReconstructResponse>('/api/reconstruct', { method: 'POST', body: form, signal })
}

export function findShots(req: ShotRequest, signal?: AbortSignal): Promise<ShotResponse> {
  return request<ShotResponse>('/api/shots', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
    signal,
  })
}
