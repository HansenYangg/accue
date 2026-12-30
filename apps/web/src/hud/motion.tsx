import gsap from 'gsap'
import { useEffect, useRef } from 'react'

const FINE = typeof window !== 'undefined' && window.matchMedia?.('(pointer: fine)').matches
const REDUCED = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

/**
 * Magnetic hover for every `.magnetic` element: it leans toward the pointer and springs back
 * on leave (same feel as the author's site: power3 in, elastic out).
 */
export function useMagnetic() {
  useEffect(() => {
    if (!FINE || REDUCED) return
    let current: HTMLElement | null = null
    const move = (e: PointerEvent) => {
      const el = (e.target as HTMLElement | null)?.closest?.('.magnetic') as HTMLElement | null
      if (current && current !== el) {
        gsap.to(current, { x: 0, y: 0, duration: 0.9, ease: 'elastic.out(1, 0.4)' })
        current = null
      }
      if (!el || (el as HTMLButtonElement).disabled) return
      current = el
      const r = el.getBoundingClientRect()
      const dx = e.clientX - (r.left + r.width / 2)
      const dy = e.clientY - (r.top + r.height / 2)
      gsap.to(el, { x: dx * 0.3, y: dy * 0.4, duration: 0.6, ease: 'power3.out' })
    }
    window.addEventListener('pointermove', move)
    return () => window.removeEventListener('pointermove', move)
  }, [])
}

/** A soft ring that trails the pointer and swells over anything clickable. */
export function CursorRing() {
  const ring = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!FINE || REDUCED || !ring.current) return
    const el = ring.current
    const pos = { x: innerWidth / 2, y: innerHeight / 2 }
    const target = { ...pos }
    let raf = 0
    const move = (e: PointerEvent) => {
      target.x = e.clientX
      target.y = e.clientY
      const hot = (e.target as HTMLElement | null)?.closest?.('button, a, input, label, [role="button"]')
      el.classList.toggle('hot', !!hot)
      el.classList.add('on')
    }
    const leave = () => el.classList.remove('on')
    const tick = () => {
      pos.x += (target.x - pos.x) * 0.18
      pos.y += (target.y - pos.y) * 0.18
      el.style.transform = `translate3d(${pos.x}px, ${pos.y}px, 0)`
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    window.addEventListener('pointermove', move)
    document.addEventListener('pointerleave', leave)
    return () => {
      cancelAnimationFrame(raf)
      window.removeEventListener('pointermove', move)
      document.removeEventListener('pointerleave', leave)
    }
  }, [])
  return <div ref={ring} className="cursor-ring" aria-hidden="true" />
}

/** Headline words that rise out of a mask, one after another. */
export function Reveal({ words, delay = 0, accent }: { words: string[]; delay?: number; accent?: number[] }) {
  return (
    <>
      {words.map((w, i) => (
        <span className="w" key={i}>
          {accent?.includes(i) ? (
            <em className="i" style={{ animationDelay: `${delay + i * 0.06}s` }}>{w}</em>
          ) : (
            <span className="i" style={{ animationDelay: `${delay + i * 0.06}s` }}>{w}</span>
          )}
        </span>
      ))}
    </>
  )
}
