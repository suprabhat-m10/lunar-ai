import type { Grid, RegionMeta } from '../types'

interface Tmc2CropPayload {
  name: string
  dataType: string
  instrumentRef: string
  sourceResolution: number
  rows: number
  cols: number
  bounds: Grid['bounds']
  values: number[]
  noDataValue: number
  elevationCalibration: 'UNVERIFIED' | 'VERIFIED'
  elevationUnits: string
  sourceProduct: string
}

/** Loads a small browser-served crop, not the original 1.6 GB TIFF. */
export async function loadIsroTmc2Crop(): Promise<{ grid: Grid; meta: RegionMeta }> {
  const response = await fetch('/data/isro_tmc2_20191125_5m_crop.json')
  if (!response.ok) {
    throw new Error(`TMC-2 crop request failed: HTTP ${response.status}`)
  }

  const payload = await response.json() as Tmc2CropPayload

  if (
    payload.rows !== 256 ||
    payload.cols !== 256 ||
    payload.values.length !== payload.rows * payload.cols
  ) {
    throw new Error('TMC-2 crop dimensions or sample count are invalid.')
  }

  const values = new Float32Array(payload.values.length)
  let min = Infinity
  let max = -Infinity
  let validCount = 0

  for (let i = 0; i < payload.values.length; i++) {
    const raw = payload.values[i]

    if (!Number.isFinite(raw)) {
      throw new Error(`Invalid TMC-2 sample at index ${i}.`)
    }

    if (raw === payload.noDataValue) {
      values[i] = Number.NaN
      continue
    }

    values[i] = raw
    min = Math.min(min, raw)
    max = Math.max(max, raw)
    validCount++
  }

  if (!validCount) {
    throw new Error('TMC-2 crop contains no valid samples.')
  }

  const grid: Grid = {
    rows: payload.rows,
    cols: payload.cols,
    values,
    // Nominal horizontal grid spacing; NOT calibrated elevation.
    resolution: payload.sourceResolution,
    bounds: payload.bounds,
    min,
    max,
  }

  // Approximate geographic footprint on a spherical Moon.
  const lunarRadiusM = 1_737_400
  const midLatitudeRad =
    ((payload.bounds.latNorth + payload.bounds.latSouth) / 2) * Math.PI / 180
  const longitudeSpanRad =
    (payload.bounds.lonEast - payload.bounds.lonWest) * Math.PI / 180
  const latitudeSpanRad =
    (payload.bounds.latNorth - payload.bounds.latSouth) * Math.PI / 180
  const footprintWidthKm =
    lunarRadiusM * Math.cos(midLatitudeRad) * longitudeSpanRad / 1000
  const footprintHeightKm =
    lunarRadiusM * latitudeSpanRad / 1000

  const meta: RegionMeta = {
    name: payload.name,
    dataType: payload.dataType,
    instrumentRef: payload.instrumentRef,
    sourceResolution: payload.sourceResolution,
    targetResolutionM: payload.sourceResolution,
    cellSizeM: payload.sourceResolution,
    width: payload.cols,
    height: payload.rows,
    areaCovered: `Approximately ${footprintWidthKm.toFixed(2)} km × ${footprintHeightKm.toFixed(2)} km (bounds-derived spherical estimate)`,
    totalCells: validCount,
    coordinateSystem: 'Selenographic (Moon)',
    generatedBy: `ISRO ${payload.sourceProduct}; raw Int16 samples`,
    bodyName: 'Moon',
    calibrationStatus: payload.elevationCalibration,
    elevationUnits: payload.elevationUnits,
  }

  return { grid, meta }
}
