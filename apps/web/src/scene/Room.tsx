import { ContactShadows, Environment } from '@react-three/drei'
import { useThree } from '@react-three/fiber'
import { useMemo } from 'react'
import * as THREE from 'three'
import { TABLE_DIMS, type TableSize } from '../api/types'

export const TABLE_HEIGHT = 0.79 // floor to cloth

/** Paper-white studio: the seamless floor fades into the backdrop through fog of the same colour. */
export const STUDIO_BG = '#ebe7e0'

/**
 * A bright photo studio. A real HDRI (Poly Haven, CC0) supplies the light and every reflection,
 * so lacquer, chrome and ball clearcoat pick up real windows and softboxes instead of
 * looking like plastic. One soft key light casts the rail and cue shadows on the cloth.
 */
export function Room({ size }: { size: TableSize }) {
  const { l, w } = TABLE_DIMS[size]
  const target = useMemo(() => new THREE.Object3D(), [])
  // portrait screens frame the table from further back; push the fog out to match
  const portrait = useThree((st) => st.size.width / Math.max(1, st.size.height) < 1.1)
  return (
    <>
      <color attach="background" args={[STUDIO_BG]} />
      <fog attach="fog" args={[STUDIO_BG, portrait ? 13 : 6, portrait ? 28 : 16]} />
      <Environment files="/assets/studio_1k.hdr" environmentIntensity={0.6} />

      {/* seamless floor */}
      <mesh position={[0, -TABLE_HEIGHT, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[60, 60]} />
        <meshStandardMaterial color="#e9e4dc" emissive="#e3ddd3" emissiveIntensity={0.62} roughness={0.95} envMapIntensity={0.3} />
      </mesh>
      {/* the table's soft footprint on the floor (static: rendered once) */}
      <ContactShadows position={[0, -TABLE_HEIGHT + 0.002, 0]} scale={[l + 2.2, w + 2.2]} resolution={512}
        far={TABLE_HEIGHT + 0.1} blur={2.4} opacity={0.55} frames={6} color="#2b2115" />

      {/* soft key from above, a little toward the head of the table: a pool of light with natural
          falloff toward the rails, plus the rail and cue shadows on the cloth */}
      <primitive object={target} />
      <spotLight position={[-0.45, 2.5, 0.65]} target={target} angle={0.78} penumbra={1} decay={0} intensity={3.8}
        color="#fff4e6" castShadow shadow-mapSize={[2048, 2048]} shadow-bias={-0.0004} shadow-normalBias={0.006}
        shadow-radius={5} shadow-camera-near={0.8} shadow-camera-far={5} />
      <hemisphereLight args={['#ffffff', '#cfc4b4', 0.12]} />
    </>
  )
}
