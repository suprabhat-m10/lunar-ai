from pathlib import Path
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.transform import from_origin

src_path = Path("data/aligned/ohrc_gcp_georeferenced_20270101.vrt")
out_path = Path("data/aligned/ohrc_reference_4m_20270102.tif")
report_path = Path("reports/day2_ohrc_4m_reference_grid_20270102.txt")

crs = (
    "+proj=eqc +lat_ts=5.396027 +lat_0=5.396027 "
    "+lon_0=234.686231 +x_0=0 +y_0=0 "
    "+R=1737400 +units=m +no_defs +type=crs"
)

if not src_path.exists():
    raise FileNotFoundError(src_path)

# Preserve the existing common-area extent, aligned to a 4 m grid.
left, bottom, right, top = (
    -1667.110319339, -13309.29491604,
     1662.889680661,  13310.70508396
)

resolution = 4.0
width = round((right - left) / resolution)
height = round((top - bottom) / resolution)
transform = from_origin(left, top, resolution, resolution)

with rasterio.open(src_path) as src:
    profile = {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": 1,
        "dtype": "uint8",
        "crs": crs,
        "transform": transform,
        "compress": "deflate",
        "predictor": 2,
        "tiled": True,
        "BIGTIFF": "IF_SAFER",
    }

    with rasterio.open(out_path, "w", **profile) as dst:
        reproject(
            source=rasterio.band(src, 1),
            destination=rasterio.band(dst, 1),
            gcps=src.gcps[0],
            src_crs=src.gcps[1],
            dst_crs=crs,
            dst_transform=transform,
            resampling=Resampling.average,
            init_dest_nodata=True,
            dst_nodata=0,
        )

with rasterio.open(out_path) as ds:
    lines = [
        "DAY 2 — OHRC 4 M REFERENCE GRID",
        f"Source: {src_path}",
        f"Output: {out_path}",
        f"Width: {ds.width}",
        f"Height: {ds.height}",
        f"Resolution: {ds.res}",
        f"CRS: {ds.crs}",
        f"Bounds: {ds.bounds}",
        f"Valid pixels: {int((ds.dataset_mask() > 0).sum())}",
        "CAUTION: provisional lunar CRS; diagnostic resampling only.",
        "CAUTION: this is not yet a verified training reference."
    ]

report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text("\n".join(lines) + "\n")
print(report_path.read_text())
