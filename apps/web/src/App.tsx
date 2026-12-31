import { lazy, Suspense } from 'react'
import { Hud } from './hud/Hud'
import { Lens } from './ui/Lens'
import { primeAudioOnFirstGesture } from './scene/sound'

primeAudioOnFirstGesture()

// three.js is the heavy part; the HUD paints instantly while the stage loads
const Stage = lazy(() => import('./scene/Stage').then((m) => ({ default: m.Stage })))

export default function App() {
  return (
    <>
      <Suspense fallback={null}>
        <Stage />
      </Suspense>
      <Lens />
      <Hud />
    </>
  )
}
