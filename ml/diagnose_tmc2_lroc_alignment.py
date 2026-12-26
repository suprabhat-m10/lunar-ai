#!/usr/bin/env python3
"""Read-only horizontal alignment diagnostic for native TMC-2 P5 and LROC DTM."""

from pathlib import Path

import rasterio
from rasterio.warp import transform


TMC_PATH = (
    Path.home()
    / "Downloads/LunarAI-ISRO-raw/extracted/tmc2/data/derived/"
    / "20191125/ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif"
)

LROC_PATH = (
    Path.home() / "Downloads/NAC_DTM_BOOSTIMPCT1_E053N2345.IMG"
)

CONF_PATH = (
    Path.home() / "Downloads/NAC_DTM_BOOSTIMPCT1_CONF.IMG"
)


def normalize_longitude(longitude, reference):
    """Return the equivalent longitude nearest the raster's longitude centre."""
    return longitude + 360.0 * round((reference - longitude) / 360.0)


def main():
    for path in (TMC_PATH, LROC_PATH, CONF_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)

    with (
        rasterio.open(TMC_PATH) as tmc,
        rasterio.open(LROC_PATH) as lroc,
        rasterio.open(CONF_PATH) as conf,
    ):
        if conf.width != lroc.width or conf.height != lroc.height:
            raise RuntimeError("LROC confidence dimensions do not match DTM.")

        if conf.transform != lroc.transform or conf.crs != lroc.crs:
            raise RuntimeError("LROC confidence grid does not match DTM.")

        print("========== INPUT VALIDATION ==========")
        print("TMC-2 dimensions:", tmc.width, "x", tmc.height)
        print("LROC dimensions:", lroc.width, "x", lroc.height)
        print("Confidence grid matches LROC: YES")
        print("TMC-2 NoData:", tmc.nodata)
        print("LROC NoData:", lroc.nodata)
        print("Confidence NoData:", conf.nodata)

        left, bottom, right, top = (
            tmc.bounds.left,
            tmc.bounds.bottom,
            tmc.bounds.right,
            tmc.bounds.top,
        )
        reference_lon = (left + right) / 2.0

        # LROC projected footprint corners.
        l_bounds = lroc.bounds
        projected_x = [
            l_bounds.left, l_bounds.right,
            l_bounds.right, l_bounds.left,
        ]
        projected_y = [
            l_bounds.top, l_bounds.top,
            l_bounds.bottom, l_bounds.bottom,
        ]

        lon_values, lat_values = transform(
            lroc.crs,
            tmc.crs,
            projected_x,
            projected_y,
        )

        print("\n========== LROC FOOTPRINT IN TMC COORDINATES ==========")
        geographic_corners = []

        for index, (lon, lat) in enumerate(
            zip(lon_values, lat_values), start=1
        ):
            lon = normalize_longitude(lon, reference_lon)
            geographic_corners.append((lon, lat))

            print(
                f"Corner {index}: "
                f"longitude={lon:.9f}, latitude={lat:.9f}"
            )

        min_lon = min(p[0] for p in geographic_corners)
        max_lon = max(p[0] for p in geographic_corners)
        min_lat = min(p[1] for p in geographic_corners)
        max_lat = max(p[1] for p in geographic_corners)

        print("\nGeographic footprint bounds:")
        print(f"Longitude: {min_lon:.9f} to {max_lon:.9f}")
        print(f"Latitude:  {min_lat:.9f} to {max_lat:.9f}")

        # Convert geographic footprint bounds into TMC pixel coordinates.
        inverse = ~tmc.transform
        pixel_corners = [
            inverse * (lon, lat)
            for lon, lat in geographic_corners
        ]

        cols = [p[0] for p in pixel_corners]
        rows = [p[1] for p in pixel_corners]

        col_start = max(0, int(min(cols)))
        col_stop = min(tmc.width, int(max(cols)) + 1)
        row_start = max(0, int(min(rows)))
        row_stop = min(tmc.height, int(max(rows)) + 1)

        print("\n========== TMC-2 OVERLAP WINDOW ==========")
        print(f"Columns: {col_start} to {col_stop}")
        print(f"Rows:    {row_start} to {row_stop}")
        print(
            "Window dimensions:",
            max(0, col_stop - col_start),
            "x",
            max(0, row_stop - row_start),
        )

        if col_start >= col_stop or row_start >= row_stop:
            raise RuntimeError(
                "No geographic raster overlap detected. Stop here."
            )

        # Independent centre-point round-trip check.
        centre_x = (l_bounds.left + l_bounds.right) / 2.0
        centre_y = (l_bounds.bottom + l_bounds.top) / 2.0

        centre_lon, centre_lat = transform(
            lroc.crs, tmc.crs, [centre_x], [centre_y]
        )
        centre_lon = normalize_longitude(
            centre_lon[0], reference_lon
        )

        recovered_x, recovered_y = transform(
            tmc.crs,
            lroc.crs,
            [centre_lon],
            [centre_lat[0]],
        )

        recovered_col, recovered_row = (
            (~lroc.transform) * (recovered_x[0], recovered_y[0])
        )

        print("\n========== CENTRE-POINT ROUND TRIP ==========")
        print(
            f"TMC geographic: "
            f"{centre_lon:.9f}, {centre_lat[0]:.9f}"
        )
        print(
            f"LROC pixel: column={recovered_col:.4f}, "
            f"row={recovered_row:.4f}"
        )
        print(
            f"LROC raster centre: "
            f"column={lroc.width / 2:.4f}, "
            f"row={lroc.height / 2:.4f}"
        )

        print("\n========== SCIENTIFIC SAFEGUARDS ==========")
        print("Elevation values compared: NO")
        print("Vertical correction applied: NO")
        print("Registration shift applied: NO")
        print("NoData values modified: NO")
        print("Confidence classes modified: NO")
        print("Training data generated: NO")
        print("\nDiagnostic completed. Source rasters unchanged.")


if __name__ == "__main__":
    main()
