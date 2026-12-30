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
  let message = `Something went wrong (${res.status}). Please try again.`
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

async function request<T>(input: string, init: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(input, init)
  } catch {
    throw new ApiError('offline', "Can't reach the accue server. Check your connection and try again.")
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
