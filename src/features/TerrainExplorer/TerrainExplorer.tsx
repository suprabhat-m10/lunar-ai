/**
 * features/TerrainExplorer/TerrainExplorer.tsx
 * Stage: TERRAIN
 * Lets operators inspect the loaded source DEM and launch the pipeline.
 */

import { useState, useMemo } from 'react'
import { ChevronRight, Crosshair, Layers, Info } from 'lucide-react'
import { useMissionStore } from '../../state/missionStore'
import { GridRenderer } from '../../visualization/GridRenderer'
import { LunarTerrain3D } from '../../visualization/LunarTerrain3D'

export function TerrainExplorer() {
  const { sourceGrid, advanceStage, regionMeta } = useMissionStore()
  const [hovered, setHovered] = useState<{ row: number; col: number; value: number } | null>(null)
  const isUncalibrated = regionMeta?.calibrationStatus === 'UNVERIFIED'
  const valueUnit = isUncalibrated ? 'DN' : 'm'
  const [viewMode, setViewMode] = useState<'3d' | '2d'>(
    isUncalibrated ? '2d' : '3d'
  )

  const stats = useMemo(() => {
    if (!sourceGrid) return null
    const valid = Array.from(sourceGrid.values).filter(Number.isFinite)
    if (!valid.length) return null
    const mean = valid.reduce((sum, value) => sum + value, 0) / valid.length
    let sq = 0
    for (const value of valid) sq += (value - mean) ** 2
    const std = Math.sqrt(sq / valid.length)
    return { mean, std, validCount: valid.length }
  }, [sourceGrid])

  if (!sourceGrid || !stats) return null

  // Narrowed non-null ref for use inside closures below
  const grid = sourceGrid

  // Convert cell indices to geographic cell-centre coordinates.
  function toGeo(row: number, col: number) {
    const lat = grid.bounds.latNorth -
      ((row + 0.5) / grid.rows) * (grid.bounds.latNorth - grid.bounds.latSouth)
    const lon = grid.bounds.lonWest +
      ((col + 0.5) / grid.cols) * (grid.bounds.lonEast - grid.bounds.lonWest)
    return { lat, lon }
  }

  const hoverGeo = hovered ? toGeo(hovered.row, hovered.col) : null
  const latitudeHemisphere = hoverGeo && hoverGeo.lat >= 0 ? 'N' : 'S'
  const longitudeHemisphere = hoverGeo && hoverGeo.lon >= 0 ? 'E' : 'W'
  const lunarRadiusM = 1_737_400
  const midLatitudeRad =
    ((grid.bounds.latNorth + grid.bounds.latSouth) / 2) * Math.PI / 180
  const longitudeSpanRad =
    (grid.bounds.lonEast - grid.bounds.lonWest) * Math.PI / 180
  const latitudeSpanRad =
    (grid.bounds.latNorth - grid.bounds.latSouth) * Math.PI / 180
  const coverageWidthM = isUncalibrated
    ? lunarRadiusM * Math.cos(midLatitudeRad) * longitudeSpanRad
    : grid.cols * grid.resolution
  const coverageHeightM = isUncalibrated
    ? lunarRadiusM * latitudeSpanRad
    : grid.rows * grid.resolution
  const targetResolutionM = regionMeta?.targetResolutionM ?? grid.resolution / 5

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 0, height: '100%' }}>

      {/* ── Top bar ── */}
      <div style={{
        padding: '12px 20px',
        borderBottom: '1px solid var(--color-border)',
        display: 'flex', justifyContent: 'space-between', alignItems: 'center',
        background: 'var(--color-bg-panel)',
      }}>
        <div>
          <div className="label-tag" style={{ marginBottom: 2 }}>STAGE 1 · TERRAIN INGESTION</div>
          <div style={{ fontSize: 13, fontWeight: 500, color: 'var(--color-text-primary)' }}>
            {regionMeta?.name || 'Unnamed lunar region'}
          </div>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span className="label-tag" style={{ color: isUncalibrated ? 'var(--color-warn)' : 'var(--color-ok)' }}>
            ● {isUncalibrated ? 'RAW DATA LOADED' : 'DEM LOADED'}
          </span>
          {!isUncalibrated && (
            <button
              className="btn-primary"
              onClick={advanceStage}
              style={{ display: 'flex', alignItems: 'center', gap: 6 }}
            >
              BEGIN ANALYSIS <ChevronRight size={14} />
            </button>
          )}
        </div>
      </div>

      {/* ── Main content ── */}
      <div style={{ display: 'flex', flex: 1, overflow: 'hidden' }}>

        {/* Terrain canvas panel */}
        <div style={{
          flex: 1, display: 'flex', flexDirection: 'column',
          padding: 20, gap: 12, overflow: 'auto',
        }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div className="label-tag" style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
              <Layers size={11} /> SOURCE GRID · {grid.resolution.toFixed(2)} m nominal sampling
            </div>
            <div className="label-tag">
              {grid.rows} × {grid.cols} cells · approximately{' '}
              {(coverageWidthM / 1000).toFixed(2)} km × {(coverageHeightM / 1000).toFixed(2)} km
            </div>
          </div>

          {!isUncalibrated && (
            <div style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'flex-end',
              gap: 6,
            }}>
              <button
                className={viewMode === '3d' ? 'btn-primary' : 'btn-ghost'}
                onClick={() => setViewMode('3d')}
                style={{ fontSize: 10, padding: '5px 10px' }}
              >
                3D TERRAIN
              </button>
              <button
                className={viewMode === '2d' ? 'btn-primary' : 'btn-ghost'}
                onClick={() => setViewMode('2d')}
                style={{ fontSize: 10, padding: '5px 10px' }}
              >
                2D DEM
              </button>
            </div>
          )}

          {viewMode === '3d' && !isUncalibrated ? (
            <LunarTerrain3D grid={grid} />
          ) : (
            <GridRenderer
              grid={grid}
              cellSize={14}
              showGridLines
              onCellHover={(row, col, value) =>
                setHovered({ row, col, value })
              }
            />
          )}

          {/* Colour scale */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span className="mono" style={{ fontSize: 10, color: 'var(--color-text-muted)' }}>
              {grid.min.toFixed(0)} {valueUnit}
            </span>
            <div style={{
              flex: 1, height: 10, borderRadius: 3,
              background: 'linear-gradient(to right, #0a1628, #1a5c8a, #7ac4e0, #f0e6c0, #e8b860, #a03010)',
            }} />
            <span className="mono" style={{ fontSize: 10, color: 'var(--color-text-muted)' }}>
              {grid.max.toFixed(0)} {valueUnit}
            </span>
          </div>
          <div style={{ textAlign: 'center' }}>
            <span className="label-tag">
              {isUncalibrated ? 'RAW SIGNED INT16 DIGITAL NUMBERS · NOT ELEVATION' : 'RELATIVE ELEVATION'}
              {' · '}{regionMeta?.name || 'LUNAR REGION'}
            </span>
          </div>
        </div>

        {/* Right sidebar */}
        <div style={{
          width: 280, borderLeft: '1px solid var(--color-border)',
          display: 'flex', flexDirection: 'column', gap: 0, overflow: 'auto',
        }}>

          {/* Cell inspector */}
          <SideSection title="CELL INSPECTOR" icon={<Crosshair size={11} />}>
            {hovered && hoverGeo ? (
              <>
                <DataRow label="Row"  value={hovered.row.toString()} mono />
                <DataRow label="Col"  value={hovered.col.toString()} mono />
                <DataRow label="Lat"  value={`${Math.abs(hoverGeo.lat).toFixed(5)}°${latitudeHemisphere}`} mono />
                <DataRow label="Lon"  value={`${Math.abs(hoverGeo.lon).toFixed(5)}°${longitudeHemisphere}`} mono />
                <DataRow label={isUncalibrated ? 'Raw DN' : 'Δh'}
                  value={Number.isFinite(hovered.value)
                    ? `${hovered.value > 0 ? '+' : ''}${hovered.value.toFixed(1)} ${valueUnit}`
                    : 'NoData'} mono accent />
              </>
            ) : (
              <div style={{ color: 'var(--color-text-muted)', fontSize: 11, padding: '8px 0' }}>
                Hover over terrain grid
              </div>
            )}
          </SideSection>

          {/* Elevation statistics */}
          <SideSection title={isUncalibrated ? 'RAW SAMPLE STATS' : 'ELEVATION STATS'} icon={<Info size={11} />}>
            <DataRow label="Min" value={`${grid.min.toFixed(1)} ${valueUnit}`} mono />
            <DataRow label="Max" value={`${grid.max.toFixed(1)} ${valueUnit}`} mono />
            <DataRow label="Mean" value={`${stats.mean.toFixed(1)} ${valueUnit}`} mono />
            <DataRow label="σ" value={`${stats.std.toFixed(1)} ${valueUnit}`} mono />
            <DataRow label="Range" value={`${(grid.max - grid.min).toFixed(0)} ${valueUnit}`} mono accent />
            <DataRow label="Valid cells" value={stats.validCount.toLocaleString()} mono />
          </SideSection>

          {/* Acquisition info */}
          <SideSection title="DATA SOURCE">
            <DataRow label="Instrument" value={regionMeta?.instrumentRef || 'Unknown'} />
            <DataRow label="Product"    value={regionMeta?.generatedBy || 'Unknown'} />
            <DataRow label="Grid sampling" value={`${grid.resolution.toFixed(2)} m (nominal)`} />
            <DataRow label="Calibration" value={regionMeta?.calibrationStatus || 'Not specified'} />
            <DataRow label="Sample units" value={regionMeta?.elevationUnits || 'Metres (m)'} />
            <DataRow label="CRS"        value={regionMeta?.coordinateSystem || 'Unknown'} />
          </SideSection>

          {/* Next step hint */}
          <div style={{ padding: 14, marginTop: 'auto' }}>
            <div style={{
              background: 'var(--color-accent-glow)',
              border: '1px solid var(--color-accent-dim)',
              borderRadius: 4, padding: 12,
            }}>
              <div className="label-tag" style={{ color: 'var(--color-accent)', marginBottom: 6 }}>
                {isUncalibrated ? 'CALIBRATION REQUIRED' : 'NEXT STAGE'}
              </div>
              <div style={{ fontSize: 11, color: 'var(--color-text-secondary)', lineHeight: 1.6 }}>
                {isUncalibrated
                  ? 'This ISRO product is currently available as raw signed Int16 digital numbers. Vertical calibration and the product accuracy metadata must be resolved before interpolation, terrain analysis, or hazard classification.'
                  : `The next stage targets approximately ${targetResolutionM.toFixed(2)} m/cell using a 5× interpolation baseline. Interpolation increases grid density; it does not create new measured terrain detail.`}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

// ── Sidebar helpers ────────────────────────────────────────

function SideSection({
  title, icon, children,
}: { title: string; icon?: React.ReactNode; children: React.ReactNode }) {
  return (
    <div style={{ padding: 14, borderBottom: '1px solid var(--color-border)' }}>
      <div className="label-tag" style={{ display: 'flex', alignItems: 'center', gap: 5, marginBottom: 10 }}>
        {icon} {title}
      </div>
      {children}
    </div>
  )
}

function DataRow({
  label, value, mono = false, accent = false,
}: { label: string; value: string; mono?: boolean; accent?: boolean }) {
  return (
    <div style={{
      display: 'flex', justifyContent: 'space-between', padding: '3px 0',
      borderBottom: '1px solid var(--color-border-dim)',
    }}>
      <span style={{ fontSize: 11, color: 'var(--color-text-label)' }}>{label}</span>
      <span className={mono ? 'mono' : ''} style={{
        fontSize: 11,
        color: accent ? 'var(--color-accent)' : 'var(--color-text-primary)',
      }}>
        {value}
      </span>
    </div>
  )
}
