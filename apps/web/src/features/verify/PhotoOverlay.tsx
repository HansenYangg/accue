import { useEffect, useRef, useState } from 'react'
import { ballColor, type ImageResult } from '../../api/types'
import type { Upload } from '../../store'

/** The user's photo with what we detected drawn on top, in the photo's own pixels.
 *  The four table corners can be dragged onto the cushion noses and re-read (safety net
 *  for when the automatic outline is wrong). */
export function PhotoOverlay({
  uploads, images, selected, onSelect, onCorners,
}: {
  uploads: Upload[]
  images: ImageResult[]
  selected: number | null
  onSelect: (id: number) => void
  onCorners?: (index: number, corners: number[][]) => void
}) {
  const [idx, setIdx] = useState(0)
  const [show, setShow] = useState(true)
  const img = images[idx]
  const up = uploads[idx]
  const [corners, setCorners] = useState<number[][]>([])
  const [drag, setDrag] = useState<number | null>(null)
  const svg = useRef<SVGSVGElement>(null)

  useEffect(() => {
    setCorners((img?.play_corners ?? []).map(([u, v]) => [u, v]))
  }, [img])

  if (!img || !up) return null
  const moved = JSON.stringify(corners) !== JSON.stringify((img.play_corners ?? []).map(([u, v]) => [u, v]))

  const toImage = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect()
    return [((e.clientX - r.left) / r.width) * img.width, ((e.clientY - r.top) / r.height) * img.height]
  }

  return (
    <div className="photo">
      <div className="photo-frame">
        <img src={up.url} alt={`Your photo ${idx + 1}`} />
        {img.ok && show && (
          <svg ref={svg} viewBox={`0 0 ${img.width} ${img.height}`} preserveAspectRatio="xMidYMid meet"
            onPointerMove={(e) => {
              if (drag === null) return
              const p = toImage(e)
              setCorners((c) => c.map((q, i) => (i === drag ? p : q)))
            }}
            onPointerUp={() => setDrag(null)}
            onPointerLeave={() => setDrag(null)}>
            {corners.length === 4 && (
              <polygon
                points={corners.map(([u, v]) => `${u},${v}`).join(' ')}
                fill="none"
                stroke="#d9bb85"
                strokeOpacity="0.8"
                strokeWidth={Math.max(1.5, img.width / 700)}
                strokeDasharray={`${img.width / 120} ${img.width / 180}`}
              />
            )}
            {(img.balls ?? []).map((b) => {
              const sel = b.id === selected
              const sw = Math.max(1.5, img.width / 600)
              return (
                <g key={b.id} onClick={() => onSelect(b.id)} style={{ cursor: 'pointer' }}>
                  <circle cx={b.u} cy={b.v} r={b.r * 1.25} fill="none"
                    stroke={sel ? '#d9bb85' : b.confidence < 0.6 ? '#ff9b8a' : '#ffffff'}
                    strokeOpacity={sel ? 1 : 0.85} strokeWidth={sel ? sw * 2 : sw} />
                  <circle cx={b.u + b.r * 1.1} cy={b.v - b.r * 1.1} r={Math.max(b.r * 0.6, img.width / 160)} fill={ballColor(b.id)} stroke="#fff" strokeWidth={sw * 0.6} />
                </g>
              )
            })}
            {onCorners && corners.map(([u, v], i) => (
              <circle key={i} cx={u} cy={v} r={Math.max(7, img.width / 90)} fill="rgba(217,187,133,0.25)" stroke="#d9bb85"
                strokeWidth={Math.max(1.5, img.width / 500)} style={{ cursor: 'grab' }}
                onPointerDown={(e) => {
                  e.stopPropagation()
                  ;(e.target as Element).setPointerCapture?.(e.pointerId)
                  setDrag(i)
                }} />
            ))}
          </svg>
        )}
        {!img.ok && <div className="photo-error">{img.error}</div>}
      </div>
      <div className="photo-bar">
        {uploads.length > 1 && (
          <div className="seg">
            {uploads.map((_, i) => (
              <button key={i} className={i === idx ? 'on' : ''} onClick={() => setIdx(i)}>
                {i + 1}
              </button>
            ))}
          </div>
        )}
        <label className="toggle">
          <input type="checkbox" checked={show} onChange={(e) => setShow(e.target.checked)} /> overlay
        </label>
        {onCorners && (
          <span className="corner-help">
            {moved ? (
              <button className="cta small" onClick={() => onCorners(idx, corners)}>Re-read with these corners</button>
            ) : (
              'Table edge off? Drag the 4 corner handles onto the cushion noses.'
            )}
          </span>
        )}
      </div>
    </div>
  )
}
