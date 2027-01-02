from pathlib import Path
import json
import math
import sys
import numpy as np
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()

HOME = Path.home()
ROOT = HOME / "LunarAI-ML"
PATCH_SIZE = 256
NATIVE = ROOT / "data/tmc2_native_5m_input_v1"
NATIVE_MANIFEST = NATIVE / "manifest.json"
SOURCE_TMC2 = (
    HOME / "Downloads/LunarAI-ISRO-raw/extracted/tmc2/data/"
    "derived/20191125/"
    "ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif"
)
FOOTPRINTS = (
    ROOT / "reference/lroc_nac_dtms/"
    "nac_ifpasp_footprints_2025-12-15/"
    "extracted/NAC_IFPASP_DEMS_360.SHP"
)
MASK_DIR = ROOT / "data/ifpasp_goodpixel_masks_v1"
OUT = ROOT / "data/tmc2_ifpasp_multisite_v1"

PATCH = 256
MIN_VALID = 0.995
MIN_COVERAGE = 0.99
INPUT_NOMINAL_M = 5.0

# Stereo-image-connected products stay together.
PRODUCTS = {
    "A": [
        "NAC_IFPASP_12132N234124_1",
        "NAC_IFPASP_12141N234162_1",
    ],
    "B": [
        "NAC_IFPASP_17564N235098_1",
        "NAC_IFPASP_17557N235102_1",
        "NAC_IFPASP_17561N235129_1",
    ],
    "C": [
        "NAC_IFPASP_11981N234542_1",
        "NAC_IFPASP_11987N234559_1",
        "NAC_IFPASP_11994N234579_1",
    ],
}

def product_paths(name):
    old = ROOT / "reference/lroc_nac_dtms" / name
    new = ROOT / "reference/lroc_nac_dtms/additional_ifpasp_products" / name
    folder = old if old.is_dir() else new
    return (
        folder / f"{name}_DEM.TIF",
        MASK_DIR / f"{name}_GOODPIXEL_ALIGNED.tif",
    )

def make_mem(array, gt, projection, dtype):
    ds = gdal.GetDriverByName("MEM").Create(
        "", array.shape[1], array.shape[0], 1, dtype
    )
    ds.SetGeoTransform(gt)
    ds.SetProjection(projection)
    ds.GetRasterBand(1).WriteArray(array)
    return ds

def main():
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {OUT}")

    for p in (NATIVE_MANIFEST, SOURCE_TMC2, FOOTPRINTS):
        if not p.is_file():
            raise FileNotFoundError(p)

    native_manifest = json.loads(NATIVE_MANIFEST.read_text())

    # Exclude every native patch intersecting the historical 36
    # BOOSTIMPCT1 training windows.
    train_split_path = (
        ROOT / "models/tmc2_swinir_fixednorm_v1/spatial_split.json"
    )
    train_pair_manifest_path = (
        ROOT / "data/tmc2_boostimpct1_geospatial_pairs_v1/manifest.json"
    )
    for required in (train_split_path, train_pair_manifest_path):
        if not required.is_file():
            raise FileNotFoundError(required)

    historical_split = json.loads(train_split_path.read_text())
    historical_pairs = json.loads(train_pair_manifest_path.read_text())

    if len(historical_split["training_files"]) != 36:
        raise ValueError("Expected exactly 36 historical training files.")

    historical_pair_by_file = {
        item["file"]: item for item in historical_pairs["patches"]
    }
    historical_training_rectangles = []
    for filename in historical_split["training_files"]:
        item = historical_pair_by_file.get(filename)
        if item is None:
            raise ValueError(
                f"Missing historical training pair record: {filename}"
            )
        historical_training_rectangles.append((
            int(item["source_row"]),
            int(item["source_col"]),
            PATCH_SIZE,
            PATCH_SIZE,
            filename,
        ))

    def overlaps_historical_training(row, col):
        for tr, tc, height, width, filename in historical_training_rectangles:
            row_overlap = row < tr + height and tr < row + PATCH_SIZE
            col_overlap = col < tc + width and tc < col + PATCH_SIZE
            if row_overlap and col_overlap:
                return filename
        return None
    source = gdal.Open(str(SOURCE_TMC2), gdal.GA_ReadOnly)
    if source is None:
        raise RuntimeError("Cannot open native TMC-2 DEM.")

    source_srs = osr.SpatialReference()
    source_srs.ImportFromWkt(source.GetProjection())
    source_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    source_wkt = source_srs.ExportToWkt()

    # Native affine is Rasterio order: a,b,c,d,e,f.
    a, b, c, d, e, f = native_manifest["source_transform"]

    def patch_polygon(row, col):
        ring = ogr.Geometry(ogr.wkbLinearRing)
        for px, py in (
            (col, row), (col + PATCH, row),
            (col + PATCH, row + PATCH), (col, row + PATCH),
            (col, row),
        ):
            ring.AddPoint_2D(
                float(c + px * a + py * b),
                float(f + px * d + py * e),
            )
        poly = ogr.Geometry(ogr.wkbPolygon)
        poly.AddGeometry(ring)
        return poly

    shp = ogr.Open(str(FOOTPRINTS), 0)
    layer = shp.GetLayer()
    layer_srs = layer.GetSpatialRef().Clone()
    layer_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    to_source = osr.CoordinateTransformation(layer_srs, source_srs)

    geometries = {}
    for feature in layer:
        name = feature.GetField("Name")
        if name not in {p for group in PRODUCTS.values() for p in group}:
            continue
        geom = feature.GetGeometryRef().Clone()
        if geom.Transform(to_source) != 0:
            raise RuntimeError(f"Footprint transform failed: {name}")
        geometries[name] = geom

    expected = {p for group in PRODUCTS.values() for p in group}
    missing = expected - set(geometries)
    if missing:
        raise RuntimeError(f"Missing footprint geometries: {sorted(missing)}")

    # Open and validate all product rasters before creating output.
    product_data = {}
    for group, names in PRODUCTS.items():
        for name in names:
            dem_path, mask_path = product_paths(name)
            if not dem_path.is_file() or not mask_path.is_file():
                raise FileNotFoundError(
                    f"Missing DEM or aligned GoodPixel mask for {name}"
                )
            dem = gdal.Open(str(dem_path), gdal.GA_ReadOnly)
            mask = gdal.Open(str(mask_path), gdal.GA_ReadOnly)
            if dem is None or mask is None:
                raise RuntimeError(f"Cannot open product rasters: {name}")
            if dem.RasterCount != 1 or mask.RasterCount != 1:
                raise RuntimeError(f"Unexpected band count: {name}")
            if (
                dem.RasterXSize != mask.RasterXSize
                or dem.RasterYSize != mask.RasterYSize
                or dem.GetGeoTransform() != mask.GetGeoTransform()
                or dem.GetProjection() != mask.GetProjection()
            ):
                raise RuntimeError(f"Aligned mask grid mismatch: {name}")
            product_srs = osr.SpatialReference()
            product_srs.ImportFromWkt(dem.GetProjection())
            product_srs.SetAxisMappingStrategy(
                osr.OAMS_TRADITIONAL_GIS_ORDER
            )
            product_data[name] = {
                "group": group,
                "dem": dem,
                "mask": mask,
                "srs": product_srs,
                "wkt": product_srs.ExportToWkt(),
                "nodata": dem.GetRasterBand(1).GetNoDataValue(),
                "pixel_size": float(abs(dem.GetGeoTransform()[1])),
            }

    # Inventory native patches and assign each patch to at most one
    # product within a connected stereo cluster.
    candidates = []
    historical_overlap_count = 0
    historical_overlap_files = []
    counts = {
        group: {"source_valid": 0, "footprint_qualified": 0}
        for group in PRODUCTS
    }

    for record in native_manifest["patches"]:
        row = int(record["source_row"])
        col = int(record["source_col"])

        historical_overlap = overlaps_historical_training(row, col)
        if historical_overlap is not None:
            historical_overlap_count += 1
            historical_overlap_files.append({
                "native_file": record["file"],
                "historical_training_file": historical_overlap,
            })
            continue

        with np.load(NATIVE / record["file"]) as z:
            valid_fraction = float(np.mean(z["valid_mask"] > 0))
        if valid_fraction < MIN_VALID:
            continue

        poly = patch_polygon(row, col)
        area = poly.GetArea()
        if area <= 0:
            continue

        for group, names in PRODUCTS.items():
            matches = []
            for name in names:
                inter = poly.Intersection(geometries[name])
                coverage = (
                    inter.GetArea() / area
                    if inter is not None and not inter.IsEmpty()
                    else 0.0
                )
                if coverage >= MIN_COVERAGE:
                    matches.append((coverage, name))
            if not matches:
                continue

            counts[group]["source_valid"] += 1
            counts[group]["footprint_qualified"] += 1
            # Deterministic single-product assignment prevents duplicate
            # source patches within a connected stereo-image group.
            coverage, chosen = sorted(
                matches, key=lambda x: (-x[0], x[1])
            )[0]
            candidates.append({
                "file": record["file"],
                "row": row,
                "col": col,
                "valid_fraction": valid_fraction,
                "group": group,
                "product": chosen,
                "coverage": float(coverage),
            })

    print("\\n========== CLUSTER COVERAGE DIAGNOSTIC ==========")
    for group, names in PRODUCTS.items():
        group_items = [x for x in candidates if x["group"] == group]
        print(f"Cluster {group}: {len(group_items)} candidates")
        for name in names:
            print(f"  {name}: footprint envelope {geometries[name].GetEnvelope()}")
    print("Native patches examined:", len(native_manifest["patches"]))
    print("Native source CRS:", source_srs.GetAttrValue("AUTHORITY", 1))
    print("Candidate counts:", {
        group: sum(x["group"] == group for x in candidates)
        for group in PRODUCTS
    })

    if not candidates:
        raise RuntimeError("No qualifying native TMC-2 patches found.")

    # A native input patch cannot belong to multiple stereo clusters.
    patch_groups = {}
    for item in candidates:
        patch_groups.setdefault(item["file"], set()).add(item["group"])
    cross_group_duplicates = {
        filename: sorted(groups)
        for filename, groups in patch_groups.items()
        if len(groups) > 1
    }
    if cross_group_duplicates:
        raise RuntimeError(
            "Native patches overlap multiple stereo clusters; "
            f"geographic split is unsafe: {cross_group_duplicates}"
        )

    print("\\n========== ACTUAL PRODUCT ASSIGNMENTS ==========")
    for group in ("A", "B", "C"):
        items = [x for x in candidates if x["group"] == group]
        print(f"\\nCluster {group}: {len(items)}")
        for x in items:
            print(
                x["file"], x["product"],
                "row=", x["row"], "col=", x["col"],
                "coverage=", round(x["coverage"], 5)
            )

    # Cluster C is development; Cluster A is a retrospective
    # stereo-cluster holdout. Cluster B has no qualifying native patches.
    dev = [x for x in candidates if x["group"] == "C"]
    test = [x for x in candidates if x["group"] == "A"]

    if not dev or not test:
        raise RuntimeError(
            "Development Cluster C or retrospective holdout Cluster A is empty."
        )

    dev_rows = sorted({x["row"] for x in dev})
    if len(dev_rows) < 3:
        raise RuntimeError(
            f"Too few distinct development rows for spatial split: {dev_rows}"
        )

    cutoff_index = max(1, min(len(dev_rows) - 1, int(len(dev_rows) * 0.80)))
    val_start = dev_rows[cutoff_index]
    buffer_rows = set(
        dev_rows[max(0, cutoff_index - 1):cutoff_index + 1]
    )

    for item in candidates:
        if item["group"] == "A":
            item["split"] = "test_cluster_holdout_retrospective"
        elif item["row"] in buffer_rows:
            item["split"] = "buffer_excluded"
        elif item["row"] >= val_start:
            item["split"] = "validation_spatial_band"
        else:
            item["split"] = "train"

    split_counts = {
        key: sum(x["split"] == key for x in candidates)
        for key in (
            "train", "validation_spatial_band",
            "buffer_excluded", "test_cluster_holdout_retrospective",
        )
    }
    if not split_counts["train"] or not split_counts["validation_spatial_band"]:
        raise RuntimeError(f"Invalid development split: {split_counts}")

    print("\\n========== MULTISITE PREFLIGHT ==========")
    print("Candidate patches:", len(candidates))
    print("Unique native patches:", len(patch_groups))
    print("Cross-cluster duplicate patches:", len(cross_group_duplicates))
    print("Group counts:", {
        group: sum(x["group"] == group for x in candidates)
        for group in PRODUCTS
    })
    print("Split counts:", split_counts)
    print("Development group: C")
    print("Retrospective holdout group: A")
    print("Excluded group: B (zero qualifying patches)")
    print("Historical training-window overlaps excluded:", historical_overlap_count)
    print("Historical training windows:", len(historical_training_rectangles))
    print("Output directory:", OUT)

    if "--preflight" in sys.argv:
        print("PREFLIGHT ONLY: no output dataset written.")
        return

    # Preflight passed; create new output.
    OUT.mkdir(parents=True)
    records_out = []

    for index, item in enumerate(candidates, 1):
        name = item["product"]
        data = product_data[name]
        dem = data["dem"]
        mask = data["mask"]

        with np.load(NATIVE / item["file"]) as z:
            raw = z["raw_dn"].astype(np.int16)
            source_mask = z["valid_mask"].astype(np.uint8)
            affine = z["window_transform"].tolist()

        aa, bb, cc, dd, ee, ff = affine
        patch_gt = (cc, aa, bb, ff, dd, ee)
        raw_ds = make_mem(raw, patch_gt, source_wkt, gdal.GDT_Int16)
        valid_ds = make_mem(
            source_mask, patch_gt, source_wkt, gdal.GDT_Byte
        )

        # Project patch corners into the reference product's CRS.
        transform = osr.CoordinateTransformation(source_srs, data["srs"])

        def project_pixel(px, py):
            lon = patch_gt[0] + px * patch_gt[1] + py * patch_gt[2]
            lat = patch_gt[3] + px * patch_gt[4] + py * patch_gt[5]
            x, y, _ = transform.TransformPoint(lon, lat)
            return x, y

        corners = [
            project_pixel(0, 0), project_pixel(PATCH, 0),
            project_pixel(PATCH, PATCH), project_pixel(0, PATCH),
        ]
        xs, ys = [p[0] for p in corners], [p[1] for p in corners]
        bounds = (min(xs), min(ys), max(xs), max(ys))
        span_x, span_y = bounds[2] - bounds[0], bounds[3] - bounds[1]
        in_w = max(1, math.ceil(span_x / INPUT_NOMINAL_M))
        in_h = max(1, math.ceil(span_y / INPUT_NOMINAL_M))
        ref_w = max(1, math.ceil(span_x / data["pixel_size"]))
        ref_h = max(1, math.ceil(span_y / data["pixel_size"]))

        def warp(ds, width, height, resampling, nodata, out_type):
            result = gdal.Warp(
                "", ds, format="MEM", outputBounds=bounds,
                width=width, height=height, dstSRS=data["wkt"],
                resampleAlg=resampling, dstNodata=nodata,
                outputType=out_type,
            )
            if result is None:
                raise RuntimeError(f"Warp failed for {name}")
            return result

        in_warp = warp(
            raw_ds, in_w, in_h, "bilinear", -9999.0, gdal.GDT_Float32
        )
        in_mask_warp = warp(
            valid_ds, in_w, in_h, "near", 0, gdal.GDT_Byte
        )
        ref_warp = warp(
            dem, ref_w, ref_h, "bilinear", -9999.0, gdal.GDT_Float32
        )
        category_warp = warp(
            mask, ref_w, ref_h, "near", 0, gdal.GDT_Byte
        )

        input_array = in_warp.ReadAsArray().astype(np.float32)
        input_valid = (
            (in_mask_warp.ReadAsArray() > 0)
            & np.isfinite(input_array)
            & (input_array != -9999.0)
        )
        input_array[~input_valid] = np.nan

        support_warp = warp(
            in_mask_warp, ref_w, ref_h, "near", 0, gdal.GDT_Byte
        )
        input_support = support_warp.ReadAsArray() > 0

        elevation = ref_warp.ReadAsArray().astype(np.float32)
        nodata = data["nodata"]
        dem_valid = np.isfinite(elevation) & (elevation != -9999.0)
        if nodata is not None:
            dem_valid &= elevation != float(nodata)
        elevation[~dem_valid] = np.nan

        categories = category_warp.ReadAsArray().astype(np.uint8)
        category_coverage = categories != 0
        # Preserve categories. Grey-only is retained as a provisional
        # candidate mask, not as a calibrated confidence label.
        primary = dem_valid & input_support & (categories == 1)
        sensitivity = dem_valid & input_support & (categories == 2)

        filename = f"pair_{index:05d}.npz"
        np.savez_compressed(
            OUT / filename,
            input_raw_dn_5m=input_array,
            input_valid_mask_5m=input_valid.astype(np.uint8),
            reference_elevation=elevation,
            reference_dem_valid_mask=dem_valid.astype(np.uint8),
            reference_goodpixel_category=categories,
            reference_goodpixel_coverage_mask=category_coverage.astype(np.uint8),
            reference_input_support_mask=input_support.astype(np.uint8),
            reference_primary_candidate_mask=primary.astype(np.uint8),
            reference_sensitivity_candidate_mask=sensitivity.astype(np.uint8),
            common_projected_bounds=np.asarray(bounds, dtype=np.float64),
            input_shape_5m=np.asarray([in_h, in_w], dtype=np.int32),
            reference_shape=np.asarray([ref_h, ref_w], dtype=np.int32),
            input_actual_spacing_m=np.asarray(
                [span_y / in_h, span_x / in_w], dtype=np.float64
            ),
            reference_actual_spacing_m=np.asarray(
                [span_y / ref_h, span_x / ref_w], dtype=np.float64
            ),
            source_row=np.int64(item["row"]),
            source_col=np.int64(item["col"]),
            stereo_cluster=np.asarray(item["group"]),
            reference_product=np.asarray(name),
            split=np.asarray(item["split"]),
        )

        records_out.append({
            **item,
            "file": filename,
            "source_patch": item["file"],
            "input_shape": [in_h, in_w],
            "reference_shape": [ref_h, ref_w],
            "input_valid_pixels": int(input_valid.sum()),
            "reference_valid_pixels": int(dem_valid.sum()),
            "primary_candidate_pixels": int(primary.sum()),
            "sensitivity_candidate_pixels": int(sensitivity.sum()),
            "projected_bounds": list(bounds),
            "reference_nominal_sampling_m": data["pixel_size"],
        })

        print(
            f"[{index}/{len(candidates)}] {filename} "
            f"{item['product']} group={item['group']} "
            f"split={item['split']} valid={int(dem_valid.sum()):,}",
            flush=True,
        )

        raw_ds = valid_ds = None
        in_warp = in_mask_warp = ref_warp = category_warp = None
        support_warp = None

    summary = {
        "dataset": "TMC2_IFPASP_MULTISITE_V1",
        "pair_count": len(records_out),
        "source_product": "Chandrayaan-2 TMC-2 native DEM",
        "source_calibration": "UNVERIFIED_RAW_DN",
        "reference_nominal_sampling_m": "product-specific, approximately 3.9–4.0",
        "reference_vertical_datum": "product-specific details unresolved",
        "reference_signed_unsigned_encoding": (
            "unresolved: GDAL Int16 interpretation conflicts with PDS "
            "label MSB_UNSIGNED_INTEGER declaration"
        ),
        "goodpixel_categories": {
            "0": "outside or no mapped category",
            "1": "RGB grey category (200,200,200)",
            "2": "RGB red category (255,0,0)",
            "3": "RGB black category (0,0,0)",
            "semantics": "categorical operational labels; not verified confidence",
        },
        "primary_candidate_rule": (
            "DEM valid AND input support AND GoodPixel category 1; "
            "provisional only, not verified quality"
        ),
        "sensitivity_candidate_rule": (
            "DEM valid AND input support AND GoodPixel category 2; "
            "provisional only"
        ),
        "cluster_definitions": PRODUCTS,
        "split_policy": {
            "train": "Cluster C early source-row development blocks",
            "validation": "Cluster C spatial source-row band",
            "buffer": "adjacent Cluster C source-row band excluded",
            "test": (
                "Cluster A retrospective stereo-cluster holdout; "
                "not a fully independent geographic-site test"
            ),
            "excluded": "Cluster B has zero qualifying native patches",
            "cluster_C_caveat": (
                "retrospective development group: 11987 was previously "
                "used for external model evaluation"
            ),
            "cluster_A_caveat": (
                "12 candidate patches; geographically adjacent to and "
                "partly overlapping the Cluster C product footprint"
            ),
            "products_with_shared_stereo_images_never_split": True,
            "one_product_per_native_patch_per_cluster": True,
            "historical_boostimpct1_training_windows_excluded": True,
        },
        "historical_training_window_exclusion": {
            "training_window_count": len(historical_training_rectangles),
            "overlapping_native_patches_excluded": historical_overlap_count,
            "excluded_records": historical_overlap_files,
        },
        "counts_by_group": counts,
        "counts_by_split": split_counts,
        "one_metre_ground_truth": False,
        "scientific_limitations": [
            "Reference DEMs are approximately 3.9–4.0m sampling, not 1m truth.",
            "TMC-2 vertical calibration remains unresolved.",
            "Reference vertical datum details remain unresolved.",
            "PDS signed/unsigned sample declaration conflict remains unresolved.",
            "GoodPixel category meanings are not treated as calibrated confidence.",
            "Products sharing stereo images are grouped and not independent.",
            "Cluster A is a small retrospective cluster holdout, not an independent site.",
            "Cluster B has no qualifying native TMC-2 patches.",
            "No claim of true 1m spatial resolution or absolute elevation accuracy.",
        ],
        "patches": records_out,
    }
    (OUT / "manifest.json").write_text(json.dumps(summary, indent=2))
    print("\nMULTISITE DATASET COMPLETE")
    print("Output:", OUT)
    print("Pairs:", len(records_out))
    print("Splits:", split_counts)
    print("Calibration: UNVERIFIED_RAW_DN")

if __name__ == "__main__":
    main()
