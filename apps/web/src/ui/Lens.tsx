/**
 * Photographic finish as a static CSS layer over the 3D canvas: a soft lens falloff toward the
 * corners and fine film grain. The browser composites it for free; doing the same as
 * full-screen GPU passes cost four extra passes every frame.
 */
function grainUrl(): string {
  const S = 160
  const c = document.createElement('canvas')
  c.width = c.height = S
  const g = c.getContext('2d')!
  const img = g.createImageData(S, S)
  let seed = 7
  for (let i = 0; i < S * S; i++) {
    seed = (seed * 1664525 + 1013904223) >>> 0
    const v = seed >>> 24
    img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v
    img.data[i * 4 + 3] = 255
  }
  g.putImageData(img, 0, 0)
  return c.toDataURL('image/png')
}

const GRAIN = typeof document !== 'undefined' ? grainUrl() : ''

export function Lens() {
  return (
    <div className="lens" aria-hidden="true">
      <div className="lens-grain" style={{ backgroundImage: `url(${GRAIN})` }} />
    </div>
  )
}
