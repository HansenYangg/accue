import { useTexture } from '@react-three/drei'
import { useLayoutEffect, useMemo } from 'react'
import * as THREE from 'three'
import { TABLE_DIMS, type TableSize } from '../api/types'
import { mottleTexture, type WoodKind } from './textures'

// Physical dimensions (m). Pocket geometry mirrors pooltool's PocketTableSpecs defaults so
// what you see matches what the physics engine simulates.
export const CUSHION_W = 0.0508
export const CUSHION_H = 0.0366
export const RAIL_W = 0.12
const RAIL_TOP = 0.047
const BODY_DEPTH = 0.2 // apron below the rails
const CORNER_C = 0.029486 // corner pocket centre sits this far outside both noses
const CORNER_R = 0.062
const SIDE_C = 0.0685
const SIDE_R = 0.0645
const CORNER_MOUTH = 0.083 // nose ends this far from the corner along each rail
const SIDE_MOUTH = 0.0685

type P = [number, number] // table frame (x, y)

export function pocketCenters(size: TableSize): Record<string, { c: P; r: number }> {
  const { w, l } = TABLE_DIMS[size]
  return {
    lb: { c: [-CORNER_C, -CORNER_C], r: CORNER_R },
    rb: { c: [w + CORNER_C, -CORNER_C], r: CORNER_R },
    lt: { c: [-CORNER_C, l + CORNER_C], r: CORNER_R },
    rt: { c: [w + CORNER_C, l + CORNER_C], r: CORNER_R },
    lc: { c: [-SIDE_C, l / 2], r: SIDE_R },
    rc: { c: [w + SIDE_C, l / 2], r: SIDE_R },
  }
}

/** Table (x, y) -> Shape space so that rotateX(-90deg) lands on world (X, Z). */
function shapePt(p: P, w: number, l: number): THREE.Vector2 {
  return new THREE.Vector2(p[1] - l / 2, -(p[0] - w / 2))
}

function polyShape(points: P[], w: number, l: number): THREE.Shape {
  return new THREE.Shape(points.map((p) => shapePt(p, w, l)))
}

/** Points on the arc of circle (c, r) from a to b that bulges toward `out`. */
function arc(c: P, r: number, a: P, b: P, out: P, n = 18): P[] {
  const a0 = Math.atan2(a[1] - c[1], a[0] - c[0])
  let a1 = Math.atan2(b[1] - c[1], b[0] - c[0])
  const am = Math.atan2(out[1], out[0])
  const norm = (t: number) => ((t % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)
  // choose the sweep direction that passes through the outward angle
  const ccwSpan = norm(a1 - a0)
  const ccwHasMid = norm(am - a0) < ccwSpan
  if (!ccwHasMid) a1 = a0 - norm(a0 - a1)
  else a1 = a0 + ccwSpan
  const pts: P[] = []
  for (let i = 0; i <= n; i++) {
    const t = a0 + ((a1 - a0) * i) / n
    pts.push([c[0] + r * Math.cos(t), c[1] + r * Math.sin(t)])
  }
  return pts
}

function railHole(size: TableSize): P[] {
  const { w, l } = TABLE_DIMS[size]
  const cw = CUSHION_W
  const pk = pocketCenters(size)
  const rC = CORNER_R + 0.004
  const rS = SIDE_R + 0.002
  const cornerHit = Math.sqrt(rC * rC - (cw - CORNER_C) ** 2) - CORNER_C // where the arc meets a rail-side edge
  const sideHit = Math.sqrt(rS * rS - (SIDE_C - cw) ** 2)
  return [
    ...arc(pk.lb.c, rC, [-cw, cornerHit], [cornerHit, -cw], [-1, -1]),
    ...arc(pk.rb.c, rC, [w - cornerHit, -cw], [w + cw, cornerHit], [1, -1]),
    ...arc(pk.rc.c, rS, [w + cw, l / 2 - sideHit], [w + cw, l / 2 + sideHit], [1, 0]),
    ...arc(pk.rt.c, rC, [w + cw, l - cornerHit], [w - cornerHit, l + cw], [1, 1]),
    ...arc(pk.lt.c, rC, [cornerHit, l + cw], [-cw, l - cornerHit], [-1, 1]),
    ...arc(pk.lc.c, rS, [-cw, l / 2 + sideHit], [-cw, l / 2 - sideHit], [-1, 0]),
  ]
}

function cushionPolys(size: TableSize): P[][] {
  const { w, l } = TABLE_DIMS[size]
  const cw = CUSHION_W
  const jc = 0.034 // corner jaw: back of the cushion reaches this much closer to the pocket
  const js = 0.012 // side jaw
  const longRail = (xNose: number, xBack: number): P[][] => [
    [[xNose, CORNER_MOUTH], [xNose, l / 2 - SIDE_MOUTH], [xBack, l / 2 - SIDE_MOUTH + js], [xBack, CORNER_MOUTH - jc]],
    [[xNose, l / 2 + SIDE_MOUTH], [xNose, l - CORNER_MOUTH], [xBack, l - CORNER_MOUTH + jc], [xBack, l / 2 + SIDE_MOUTH - js]],
  ]
  const shortRail = (yNose: number, yBack: number): P[] => [
    [CORNER_MOUTH, yNose], [w - CORNER_MOUTH, yNose], [w - CORNER_MOUTH + jc, yBack], [CORNER_MOUTH - jc, yBack],
  ]
  return [...longRail(0, -cw), ...longRail(w, w + cw), shortRail(0, -cw), shortRail(l, l + cw)]
}

export function clothColor(hex: string): THREE.Color {
  // keep detected cloth colours but stay inside a range that renders well
  const c = new THREE.Color(hex)
  const hsl = { h: 0, s: 0, l: 0 }
  c.getHSL(hsl)
  return new THREE.Color().setHSL(hsl.h, Math.min(0.75, hsl.s), Math.min(0.45, Math.max(0.22, hsl.l)))
}

/** One fixed, premium table for every layout: championship-blue cloth, walnut rails.
 *  Only the balls come from the user's image. */
export const CLOTHS = {
  tournament: { name: 'Tournament blue', hex: '#134a6b' },
  green: { name: 'Championship green', hex: '#1d5a38' },
  red: { name: 'Red', hex: '#8e1d24' },
  graphite: { name: 'Graphite', hex: '#2a2f34' },
} as const
export type ClothKind = keyof typeof CLOTHS
export const CLOTH = CLOTHS.tournament.hex
const LEG_HEIGHT = 0.79 - BODY_DEPTH - 0.01

/**
 * Real-cloth cues the plain PBR material lacks: the weave normal sampled at two scales (kills
 * visible tiling, adds nap up close), faint low-frequency dye mottling, and (on the bed) the soft
 * darkening where the cloth runs under the cushion noses.
 */
function clothDetail(m: THREE.MeshPhysicalMaterial, l: number, w: number, bed: boolean) {
  const mottle = mottleTexture()
  m.onBeforeCompile = (sh) => {
    sh.uniforms.uMottle = { value: mottle }
    sh.uniforms.uHalf = { value: new THREE.Vector2(l / 2, w / 2) }
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', `#include <common>
varying vec3 vClothW;`)
      .replace('#include <fog_vertex>', `#include <fog_vertex>
vClothW = (modelMatrix * vec4(transformed, 1.0)).xyz;`)
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>
varying vec3 vClothW;
uniform sampler2D uMottle;
uniform vec2 uHalf;`)
      .replace(
        '#include <map_fragment>',
        `#include <map_fragment>
        float mot = texture2D(uMottle, vClothW.xz * 0.37).r * 0.6 + texture2D(uMottle, vClothW.xz * 1.9 + 0.3).r * 0.4;
        diffuseColor.rgb *= 0.95 + 0.1 * mot;
        ${bed ? `float edge = min(uHalf.x - abs(vClothW.x), uHalf.y - abs(vClothW.z));
        diffuseColor.rgb *= mix(0.62, 1.0, smoothstep(-0.004, 0.045, edge));` : ''}`,
      )
      .replace(
        'vec3 mapN = texture2D( normalMap, vNormalMapUv ).xyz * 2.0 - 1.0;',
        `vec3 mapN = normalize((texture2D( normalMap, vNormalMapUv ).xyz * 2.0 - 1.0) + 0.7 * (texture2D( normalMap, vNormalMapUv * 4.7 + 0.37 ).xyz * 2.0 - 1.0) * vec3(1.0, 1.0, 0.0));`,
      )
  }
  m.customProgramCacheKey = () => (bed ? 'cloth-bed' : 'cloth-cushion')
}

/**
 * Surfaces that face downward under a table see shadow, not the bright studio floor. Without this
 * the rounded underside of the rail catches a thin floor reflection that reads as a dashed line.
 */
function underside(m: THREE.MeshPhysicalMaterial) {
  m.onBeforeCompile = (sh) => {
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', `#include <common>
varying float vDownness;`)
      .replace('#include <beginnormal_vertex>', `#include <beginnormal_vertex>
vDownness = clamp(-normalize(mat3(modelMatrix) * objectNormal).y, 0.0, 1.0);`)
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>
varying float vDownness;`)
      .replace('#include <opaque_fragment>', `outgoingLight *= mix(1.0, 0.18, smoothstep(0.05, 0.6, vDownness));
#include <opaque_fragment>`)
  }
  m.customProgramCacheKey = () => 'wood-underside'
}

/** Lacquer tone per species, multiplied over the photographed veneer. */
const WOOD_TINT: Record<WoodKind, string> = { walnut: '#a07c66', ebony: '#94735f', oak: '#efe2d2' }

const WOODS: WoodKind[] = ['walnut', 'ebony', 'oak']

/**
 * Photographed PBR maps (Poly Haven, CC0; see public/assets/CREDITS.md). All three woods load up
 * front, so switching finishes never suspends the scene (which would blank the canvas).
 */
function useTableTextures(wood: WoodKind) {
  const urls: Record<string, string> = {
    clothTone: '/assets/cloth_tone.jpg', clothRough: '/assets/cloth_rough.jpg', clothNor: '/assets/cloth_nor.jpg',
    leatherDiff: '/assets/leather_diff.jpg', leatherNor: '/assets/leather_nor.jpg',
  }
  for (const k of WOODS) {
    urls[`${k}Diff`] = `/assets/${k}_diff.jpg`
    urls[`${k}Rough`] = `/assets/${k}_rough.jpg`
    urls[`${k}Nor`] = `/assets/${k}_nor.jpg`
  }
  const t = useTexture(urls) as Record<string, THREE.Texture>
  for (const k of WOODS) t[`${k}Diff`].colorSpace = THREE.SRGBColorSpace
  t.leatherDiff.colorSpace = THREE.SRGBColorSpace
  return {
    clothTone: t.clothTone, clothRough: t.clothRough, clothNor: t.clothNor, leatherDiff: t.leatherDiff, leatherNor: t.leatherNor,
    woodDiff: t[`${wood}Diff`], woodRough: t[`${wood}Rough`], woodNor: t[`${wood}Nor`],
  }
}

function legGeometry(): THREE.LatheGeometry {
  // a turned leg: foot, slim waist, bulb, collar (radius, height from the floor)
  const p = [
    [0.0, 0], [0.07, 0], [0.075, 0.03], [0.06, 0.05], [0.045, 0.12], [0.05, 0.2], [0.075, 0.29],
    [0.08, 0.33], [0.06, 0.4], [0.05, 0.47], [0.058, 0.52], [0.07, LEG_HEIGHT - 0.02], [0.0, LEG_HEIGHT],
  ]
  return new THREE.LatheGeometry(p.map(([r, h]) => new THREE.Vector2(r, h)), 32)
}

export function Table({ size, wood = 'walnut', clothKind = 'tournament' }: { size: TableSize; wood?: WoodKind; clothKind?: ClothKind }) {
  const cloth = CLOTHS[clothKind].hex
  const { w, l } = TABLE_DIMS[size]

  const tex = useTableTextures(wood)
  const mats = useMemo(() => {
    const col = clothColor(CLOTHS.red.hex) // recoloured in place below
    const tiled = (t: THREE.Texture, rx: number, ry: number) => {
      const c = t.clone()
      c.wrapS = c.wrapT = THREE.RepeatWrapping
      c.repeat.set(rx, ry)
      c.anisotropy = 8
      c.needsUpdate = true
      return c
    }
    // worsted cloth: matte, a fine nap in the normal map, and the soft sheen you see at grazing angles
    const clothMat = (rx: number, ry: number, shade: number) =>
      new THREE.MeshPhysicalMaterial({
        color: col.clone().offsetHSL(0, 0, shade),
        map: tiled(tex.clothTone, rx, ry),
        roughness: 1,
        roughnessMap: tiled(tex.clothRough, rx, ry),
        normalMap: tiled(tex.clothNor, rx, ry),
        normalScale: new THREE.Vector2(0.6, 0.6),
        sheen: 0.85,
        sheenRoughness: 0.42,
        sheenColor: col.clone().offsetHSL(0, -0.1, 0.18),
        specularIntensity: 0.08,
        envMapIntensity: 0.6,
      })
    const bed = clothMat(l * 9, w * 9, 0)
    const cushion = clothMat(9, 9, -0.02)
    clothDetail(bed, l, w, true)
    clothDetail(cushion, l, w, false)
    // lacquered hardwood: real grain, roughness and pores under a glossy clearcoat
    const tint = WOOD_TINT[wood]
    const woodMat = new THREE.MeshPhysicalMaterial({
      map: tiled(tex.woodDiff, 0.9, 0.9), roughnessMap: tiled(tex.woodRough, 0.9, 0.9), normalMap: tiled(tex.woodNor, 0.9, 0.9),
      normalScale: new THREE.Vector2(0.6, 0.6), color: tint, roughness: 0.7, clearcoat: 1, clearcoatRoughness: 0.06,
    })
    const body = new THREE.MeshPhysicalMaterial({
      map: tiled(tex.woodDiff, 2.5, 0.2), roughnessMap: tiled(tex.woodRough, 2.5, 0.2), normalMap: tiled(tex.woodNor, 2.5, 0.2),
      color: new THREE.Color(tint).multiplyScalar(0.85), roughness: 0.75, clearcoat: 0.8, clearcoatRoughness: 0.12,
    })
    underside(woodMat)
    underside(body)
    const iron = new THREE.MeshPhysicalMaterial({ color: wood === 'oak' ? '#c9a46a' : '#d4d2cd', metalness: 1, roughness: 0.14, clearcoat: 0.4 })
    const leather = new THREE.MeshPhysicalMaterial({
      map: tiled(tex.leatherDiff, 2, 1), normalMap: tiled(tex.leatherNor, 2, 1), color: '#2a1d14', roughness: 0.6, envMapIntensity: 0.3,
      sheen: 0.3, side: THREE.DoubleSide,
    })
    const hole = new THREE.MeshBasicMaterial({ color: '#050403' })
    const joint = new THREE.MeshBasicMaterial({ color: '#0c0806' })
    const pearl = new THREE.MeshPhysicalMaterial({ color: '#f6f2ea', roughness: 0.2, clearcoat: 1, iridescence: 0.4, sheen: 0.4 })
    const rim = new THREE.MeshPhysicalMaterial({ map: tiled(tex.leatherDiff, 3, 1), color: '#3a2618', roughness: 0.45, clearcoat: 0.5 })
    return { bed, cushion, wood: woodMat, body, leather, hole, joint, pearl, rim, iron }
  }, [wood, tex, l, w])

  // a new cloth colour only retints the two cloth materials: no shader rebuild, no hitch
  useLayoutEffect(() => {
    const col = clothColor(cloth)
    for (const [m, shade] of [[mats.bed, 0], [mats.cushion, -0.02]] as const) {
      m.color.copy(col).offsetHSL(0, 0, shade)
      m.sheenColor.copy(col).offsetHSL(0, -0.1, 0.18)
    }
  }, [cloth, mats])

  const geo = useMemo(() => {
    const cushions = cushionPolys(size).map((poly) => {
      const g = new THREE.ExtrudeGeometry(polyShape(poly, w, l), {
        depth: CUSHION_H, bevelEnabled: true, bevelThickness: 0.004, bevelSize: 0.003, bevelSegments: 3,
      })
      g.rotateX(-Math.PI / 2)
      g.translate(0, -0.004, 0)
      return g
    })

    const ow = w + 2 * (CUSHION_W + RAIL_W)
    const ol = l + 2 * (CUSHION_W + RAIL_W)
    const outer = new THREE.Shape()
    const rr = 0.06
    const x0 = -ol / 2
    const y0 = -ow / 2
    outer.moveTo(x0 + rr, y0)
    outer.lineTo(x0 + ol - rr, y0)
    outer.quadraticCurveTo(x0 + ol, y0, x0 + ol, y0 + rr)
    outer.lineTo(x0 + ol, y0 + ow - rr)
    outer.quadraticCurveTo(x0 + ol, y0 + ow, x0 + ol - rr, y0 + ow)
    outer.lineTo(x0 + rr, y0 + ow)
    outer.quadraticCurveTo(x0, y0 + ow, x0, y0 + ow - rr)
    outer.lineTo(x0, y0 + rr)
    outer.quadraticCurveTo(x0, y0, x0 + rr, y0)
    outer.holes.push(new THREE.Path(railHole(size).map((p) => shapePt(p, w, l))))
    const rail = new THREE.ExtrudeGeometry(outer, {
      depth: 0.05, bevelEnabled: true, bevelThickness: 0.008, bevelSize: 0.008, bevelSegments: 4, curveSegments: 24,
    })
    rail.rotateX(-Math.PI / 2)
    rail.translate(0, RAIL_TOP - 0.05 - 0.008, 0)

    const body = new THREE.BoxGeometry(ol - 0.02, BODY_DEPTH, ow - 0.02) // near flush: hides the rail underside
    // tuck the apron just under the rail's underside (y = -0.019): intersecting it showed a dashed seam
    body.translate(0, -BODY_DEPTH / 2 - 0.0196, 0)
    const leg = legGeometry()

    const bed = new THREE.BoxGeometry(l + 2 * CUSHION_W + 0.02, 0.03, w + 2 * CUSHION_W + 0.02)
    bed.translate(0, -0.015, 0)
    return { cushions, rail, body, bed, leg }
  }, [size, w, l])

  const legs = useMemo(() => {
    const xs = l > 2.2 ? [-l / 2 + 0.2, 0, l / 2 - 0.2] : [-l / 2 + 0.2, l / 2 - 0.2]
    const zs = [-w / 2 - 0.02, w / 2 + 0.02]
    return xs.flatMap((x) => zs.map((z) => [x, z] as const))
  }, [l, w])

  const pockets = useMemo(() => Object.values(pocketCenters(size)), [size])

  const diamonds = useMemo(() => {
    const out: [number, number][] = []
    const off = CUSHION_W + RAIL_W / 2
    for (let k = 1; k < 8; k++) {
      if (k === 4) continue
      out.push([-off, (l * k) / 8], [w + off, (l * k) / 8])
    }
    for (let k = 1; k < 4; k++) out.push([(w * k) / 4, -off], [(w * k) / 4, l + off])
    return out
  }, [w, l])

  return (
    <group>
      <mesh geometry={geo.bed} material={mats.bed} receiveShadow />
      {geo.cushions.map((g, i) => (
        <mesh key={i} geometry={g} material={mats.cushion} castShadow receiveShadow />
      ))}
      <mesh geometry={geo.rail} material={mats.wood} castShadow receiveShadow />
      {/* the apron's top face hides under the rail: keep it dark so the joint reads as a shadow line */}
      <mesh geometry={geo.body} material={[mats.body, mats.body, mats.joint, mats.body, mats.body, mats.body]} castShadow />
      {legs.map(([x, z], i) => (
        <mesh key={i} geometry={geo.leg} material={mats.body} position={[x, -0.79, z]} castShadow />
      ))}
      {pockets.map(({ c, r }, i) => (
        <group key={i} position={[c[1] - l / 2, 0, c[0] - w / 2]}>
          <mesh position={[0, 0.0008, 0]} rotation={[-Math.PI / 2, 0, 0]} material={mats.hole}>
            <circleGeometry args={[r, 40]} />
          </mesh>
          <mesh position={[0, (RAIL_TOP - 0.05) / 2, 0]} material={mats.leather}>
            <cylinderGeometry args={[r + 0.002, r + 0.002, RAIL_TOP + 0.05, 40, 1, true]} />
          </mesh>
          <mesh position={[0, RAIL_TOP + 0.001, 0]} rotation={[-Math.PI / 2, 0, 0]} material={mats.rim}>
            <ringGeometry args={[r + 0.002, r + 0.012, 48]} />
          </mesh>
          {/* metal pocket iron: wraps the outer side of the pocket only */}
          <mesh position={[0, RAIL_TOP + 0.003, 0]} rotation={[-Math.PI / 2, 0, 0]} material={mats.iron}>
            <ringGeometry args={[r + 0.012, r + 0.019, 48, 1, Math.atan2(-(c[0] - w / 2), c[1] - l / 2) - Math.PI * 0.5, Math.PI]} />
          </mesh>
        </group>
      ))}
      {/* foot spot sticker, as on a real table */}
      <mesh position={[l / 4, 0.0004, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[0.011, 24]} />
        <meshStandardMaterial color="#e9e4d8" roughness={0.9} />
      </mesh>
      {diamonds.map(([x, y], i) => (
        <mesh key={i} position={[y - l / 2, RAIL_TOP + 0.0005, x - w / 2]} rotation={[-Math.PI / 2, 0, 0]} material={mats.pearl}>
          <circleGeometry args={[0.007, 20]} />
        </mesh>
      ))}
    </group>
  )
}
