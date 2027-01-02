from pathlib import Path
import json
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

ROOT = Path.home() / "LunarAI-ML/reference/lroc_nac_dtms"
EXTRA = ROOT / "additional_ifpasp_products"
OUT = Path.home() / "LunarAI-ML/data/ifpasp_goodpixel_masks_v1"
OUT.mkdir(parents=True, exist_ok=True)

PRODUCTS = [
    "12132N234124", "12141N234162",
    "17564N235098", "17557N235102",
    "17561N235129", "11981N234542",
    "11994N234579", "11987N234559",
]

summary = []

for pid in PRODUCTS:
    name = f"NAC_IFPASP_{pid}_1"
    folder = EXTRA / name if pid != "11987N234559" else ROOT / name

    dem_path = folder / f"{name}_DEM.TIF"
    gp_path = folder / f"{name}_GOODPIXEL.TIF"
    out_path = OUT / f"{name}_GOODPIXEL_ALIGNED.tif"

    print(f"\n========== {name} ==========")

    with rasterio.open(dem_path) as dem, rasterio.open(gp_path) as gp:
        rgb = gp.read()

        colors = np.moveaxis(rgb, 0, -1).reshape(-1, 3)
        unique = np.unique(colors, axis=0)

        allowed = {
            (200, 200, 200): 1,
            (255, 0, 0): 2,
            (0, 0, 0): 3,
        }

        unknown = [
            tuple(map(int, c)) for c in unique
            if tuple(map(int, c)) not in allowed
        ]
        if unknown:
            raise RuntimeError(f"Unexpected RGB classes: {unknown}")

        source = np.zeros((gp.height, gp.width), dtype=np.uint8)

        for color, code in allowed.items():
            match = np.all(rgb == np.array(color)[:, None, None], axis=0)
            source[match] = code

        aligned = np.zeros((dem.height, dem.width), dtype=np.uint8)

        reproject(
            source=source,
            destination=aligned,
            src_transform=gp.transform,
            src_crs=gp.crs,
            dst_transform=dem.transform,
            dst_crs=dem.crs,
            resampling=Resampling.nearest,
            dst_nodata=0,
        )

        dem_data = dem.read(1)
        dem_valid = np.isfinite(dem_data)
        if dem.nodata is not None:
            dem_valid &= dem_data != dem.nodata

        eligible = dem_valid & (aligned == 1)

        profile = dem.profile.copy()
        profile.update(
            driver="GTiff",
            count=1,
            dtype="uint8",
            nodata=0,
            compress="DEFLATE",
            predictor=2,
            tiled=True,
            blockxsize=512,
            blockysize=512,
        )

        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(aligned, 1)
            dst.set_band_description(
                1, "GoodPixel categorical class: 1=grey, 2=red, 3=black"
            )
            dst.update_tags(
                mask_method="nearest-neighbour geospatial reprojection",
                class_1="RGB_200_200_200_candidate",
                class_2="RGB_255_0_0_excluded",
                class_3="RGB_0_0_0_excluded",
                class_0="outside_coverage",
                candidate_rule="DEM_valid AND class_1",
                rgb_semantics="operational classes; exact colour semantics not independently documented",
            )

        counts = {
            "class_0_outside": int((aligned == 0).sum()),
            "class_1_grey": int((aligned == 1).sum()),
            "class_2_red": int((aligned == 2).sum()),
            "class_3_black": int((aligned == 3).sum()),
            "dem_valid": int(dem_valid.sum()),
            "candidate_eligible": int(eligible.sum()),
        }

        row = {"product": name, **counts, "mask": str(out_path)}
        summary.append(row)

        print(json.dumps(row, indent=2))

report = {
    "method": "nearest-neighbour categorical reprojection onto DEM grid",
    "candidate_rule": "DEM valid AND GoodPixel RGB class (200,200,200)",
    "rgb_semantics": "operational categories; not asserted as calibrated confidence",
    "products": summary,
}

report_path = OUT / "mask_manifest.json"
report_path.write_text(json.dumps(report, indent=2))

print("\n========== COMPLETE ==========")
print("Masks:", OUT)
print("Manifest:", report_path)
