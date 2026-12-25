import { useMemo } from 'react'
import * as THREE from 'three'
import { Canvas } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import type { Grid } from '../types'

interface LunarTerrain3DProps {
  grid: Grid
}

function TerrainMesh({ grid }: LunarTerrain3DProps) {
  const geometry = useMemo(() => {
    const { rows, cols, values, resolution, min, max } = grid
    const geometry = new THREE.BufferGeometry()

    const positions: number[] = []
    const colors: number[] = []
    const indices: number[] = []

    const widthKm = (cols * resolution) / 1000
    const depthKm = (rows * resolution) / 1000
    const verticalExaggeration = 3.5
    const range = Math.max(max - min, 1)

    const lowColor = new THREE.Color('#102d50')
    const midColor = new THREE.Color('#4c91a8')
    const highColor = new THREE.Color('#e2c58e')

    for (let row = 0; row < rows; row++) {
      for (let col = 0; col < cols; col++) {
        const index = row * cols + col
        const elevation = values[index]
        const normalized = THREE.MathUtils.clamp(
          (elevation - min) / range,
          0,
          1
        )

        const x = (col / Math.max(cols - 1, 1) - 0.5) * widthKm
        const z = (row / Math.max(rows - 1, 1) - 0.5) * depthKm
        const y = ((elevation - min) / 1000) * verticalExaggeration

        positions.push(x, y, z)

        const color = normalized < 0.5
          ? lowColor.clone().lerp(midColor, normalized * 2)
          : midColor.clone().lerp(highColor, (normalized - 0.5) * 2)

        colors.push(color.r, color.g, color.b)
      }
    }

    for (let row = 0; row < rows - 1; row++) {
      for (let col = 0; col < cols - 1; col++) {
        const a = row * cols + col
        const b = a + 1
        const c = a + cols
        const d = c + 1

        indices.push(a, c, b, b, c, d)
      }
    }

    geometry.setAttribute(
      'position',
      new THREE.Float32BufferAttribute(positions, 3)
    )
    geometry.setAttribute(
      'color',
      new THREE.Float32BufferAttribute(colors, 3)
    )
    geometry.setIndex(indices)
    geometry.computeVertexNormals()

    return geometry
  }, [grid])

  return (
    <mesh geometry={geometry} receiveShadow castShadow>
      <meshStandardMaterial
        vertexColors
        roughness={0.94}
        metalness={0}
        side={THREE.DoubleSide}
      />
    </mesh>
  )
}

export function LunarTerrain3D({ grid }: LunarTerrain3DProps) {
  const widthKm = (grid.cols * grid.resolution / 1000).toFixed(2)
  const depthKm = (grid.rows * grid.resolution / 1000).toFixed(2)

  return (
    <div style={{
      width: '100%',
      height: '100%',
      minHeight: 440,
      position: 'relative',
      overflow: 'hidden',
      border: '1px solid var(--color-border)',
      borderRadius: 5,
      background: '#080f1b',
    }}>
      <Canvas
        camera={{ position: [5.5, 4.5, 6.5], fov: 42, near: 0.01, far: 100 }}
        dpr={[1, 1.75]}
        gl={{ antialias: true }}
      >
        <color attach="background" args={['#080f1b']} />
        <ambientLight intensity={1.1} />
        <directionalLight
          position={[4, 8, 5]}
          intensity={2.2}
          castShadow
        />
        <directionalLight
          position={[-5, 3, -4]}
          intensity={0.65}
        />

        <TerrainMesh grid={grid} />

        <OrbitControls
          makeDefault
          enableDamping
          dampingFactor={0.08}
          minDistance={1}
          maxDistance={18}
          maxPolarAngle={Math.PI * 0.48}
        />
      </Canvas>

      <div style={{
        position: 'absolute',
        top: 12,
        left: 14,
        pointerEvents: 'none',
      }}>
        <div className="label-tag" style={{ color: '#8ccfff' }}>
          NASA LOLA · 3D ELEVATION MESH
        </div>
        <div style={{
          color: '#aebed0',
          fontSize: 10,
          marginTop: 5,
          fontFamily: 'monospace',
        }}>
          {grid.rows} × {grid.cols} vertices · {widthKm} × {depthKm} km
        </div>
      </div>

      <div style={{
        position: 'absolute',
        bottom: 12,
        left: 14,
        color: '#91a5ba',
        fontSize: 10,
        pointerEvents: 'none',
      }}>
        DRAG TO ROTATE · SCROLL TO ZOOM · RIGHT-DRAG TO PAN
      </div>
    </div>
  )
}
