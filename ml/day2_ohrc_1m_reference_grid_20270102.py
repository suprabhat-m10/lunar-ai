from pathlib import Path
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin

SRC = Path("data/aligned/ohrc_gcp_georeferenced_20270101.vrt")
OUT = Path("data/aligned/ohrc_reference_1m_20270102.tif")
REPORT = Path("reports/day2_ohrc_1m_reference_grid_20270102.txt")

CRS = (
    "+proj=eqc +lat_ts=5.396027 +lat_0=5.396027 "
    "+lon_0=234.686231 +x_0=0 +y_0=0 "
    "+R=1737400 +units=m +no_defs +type=crs"
)

left, bottom = -1667.110319339, -13309.29491604
right, top = 1662.889680661, 13310.70508396

resolution = 1.0
width = round((right-left)/resolution)
height = round((top-bottom)/resolution)
transform = from_origin(left, top, resolution, resolution)

with rasterio.open(SRC) as src:
    gcps, gcp_crs = src.gcps
    if not gcps:
        raise RuntimeError("Original OHRC GCPs unavailable.")

    profile = {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": 1,
        "dtype": "uint8",
        "crs": CRS,
        "transform": transform,
        "compress": "deflate",
        "predictor": 2,
        "tiled": True,
        "BIGTIFF": "IF_SAFER",
    }

    with rasterio.open(OUT, "w", **profile) as dst:
        reproject(
            source=rasterio.band(src, 1),
            destination=rasterio.band(dst, 1),
            gcps=gcps,
            src_crs=gcp_crs,
            dst_crs=CRS,
            dst_transform=transform,
            resampling=Resampling.nearest,
            dst_nodata=0,
        )

with rasterio.open(OUT) as ds:
    lines = [
        "DAY 2 — OHRC 1 M REFERENCE GRID",
        f"Source: {SRC}",
        f"Output: {OUT}",
        f"Dimensions: {ds.width} x {ds.height}",
        f"Resolution: {ds.res}",
        f"Bounds: {ds.bounds}",
        f"CRS: {ds.crs}",
        "Resampling: nearest",
        "CAUTION: 1 m grid spacing does not independently establish 1 m spatial detail.",
        "CAUTION: provisional lunar CRS; footprint and correspondence still require validation."
    ]

REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text("\n".join(lines) + "\n")
print(REPORT.read_text())
print("REPORT:", REPORT.resolve())
