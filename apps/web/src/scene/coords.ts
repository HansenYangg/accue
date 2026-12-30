import * as THREE from 'three'
import { TABLE_DIMS, type TableSize } from '../api/types'

/*
 * Table frame (backend, pooltool): metres, x across the short side, y along the long side,
 * z up. World frame (three.js): Y up. The canonical view is landscape with table +y to the
 * right and table +x toward the viewer/down-screen. That mapping is a proper rotation
 * (det = +1), so nothing is ever mirrored relative to the user's photo:
 *     world X = table y - l/2,  world Y = table z,  world Z = table x - w/2
 */

export function toWorld(x: number, y: number, z: number, size: TableSize): [number, number, number] {
  const { w, l } = TABLE_DIMS[size]
  return [y - l / 2, z, x - w / 2]
}

export function fromWorld(X: number, Z: number, size: TableSize): { x: number; y: number } {
  const { w, l } = TABLE_DIMS[size]
  return { x: Z + w / 2, y: X + l / 2 }
}

const M = new THREE.Matrix4().set(0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1)
const qM = new THREE.Quaternion().setFromRotationMatrix(M)
const qMinv = qM.clone().invert()

/** Convert a table-frame rotation quaternion (x, y, z, w) into the world frame. */
export function tableQuatToWorld(q: ArrayLike<number>, out = new THREE.Quaternion()): THREE.Quaternion {
  out.set(q[0], q[1], q[2], q[3])
  return out.premultiply(qM).multiply(qMinv)
}
