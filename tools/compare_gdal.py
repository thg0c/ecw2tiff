"""Compare ecw2tiff against the ERDAS ECW SDK (through GDAL) on one ECW file.

Run it with a Python that has GDAL built with the ECW driver and numpy, e.g. the
one bundled with QGIS on Windows (OSGeo4W Shell, or "python-qgis.bat"):

    python tools/compare_gdal.py input.ecw --exe target/release/ecw2tiff.exe
    python tools/compare_gdal.py input.ecw --exe ... --scale 4      # a reduced level
    python tools/compare_gdal.py input.ecw --exe ... --bands 4      # RGB + opacity
    python tools/compare_gdal.py input.ecw --tif already_converted.tif

With --exe the script converts the file itself (uncompressed BigTIFF in --workdir)
and times it. Both images are then read in strips, so gigapixel files fit in memory.
It reports, per band: max/mean absolute difference, RMSE, PSNR, a histogram of
differences, mean/stddev of each decoder and where the largest difference is, plus
the geotransform and SRS of both, and the timings. --json writes the same as JSON.
--crops saves 256x256 PNG crops of both decoders around the largest difference.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()
BUCKETS = [(0, 0), (1, 1), (2, 2), (3, 5), (6, 10), (11, 255)]


def sdk_name():
    drv = gdal.GetDriverByName("ECW")
    if drv is None:
        sys.exit("This GDAL has no ECW driver (use the Python bundled with QGIS).")
    return drv.GetMetadataItem("DMD_LONGNAME")


def srs_summary(ds):
    wkt = ds.GetProjection()
    if not wkt:
        return {"epsg": None, "name": None}
    srs = osr.SpatialReference(wkt=wkt)
    srs.AutoIdentifyEPSG()
    return {
        "epsg": srs.GetAuthorityCode(None),
        "name": srs.GetName(),
    }


def convert(exe, ecw, workdir, scale, bands):
    os.makedirs(workdir, exist_ok=True)
    out = os.path.join(workdir, os.path.splitext(os.path.basename(ecw))[0] + f"_s{scale}_b{bands or 0}.tif")
    cmd = [exe, ecw, out, "--compress", "none", "--scale", str(scale)]
    if bands:
        cmd += ["--bands", str(bands)]
    t = time.perf_counter()
    subprocess.run(cmd, check=True)
    return out, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ecw")
    ap.add_argument("--exe", help="ecw2tiff executable; converts and times the file")
    ap.add_argument("--tif", help="an existing uncompressed ecw2tiff output instead of --exe")
    ap.add_argument("--scale", type=int, default=1, help="compare the 1/scale level (power of two)")
    ap.add_argument("--bands", type=int, help="bands to compare (default: what ecw2tiff writes)")
    ap.add_argument("--strip", type=int, default=256, help="rows per strip")
    ap.add_argument("--workdir", default="out/compare")
    ap.add_argument("--json", help="write the report here as JSON")
    ap.add_argument("--crops", help="folder for PNG crops around the largest difference")
    a = ap.parse_args()
    if not a.exe and not a.tif:
        ap.error("give --exe or --tif")

    report = {"file": os.path.basename(a.ecw), "size_bytes": os.path.getsize(a.ecw),
              "sdk": sdk_name(), "scale": a.scale}
    if a.exe:
        tif, secs = convert(a.exe, a.ecw, a.workdir, a.scale, a.bands)
        report["ecw2tiff_seconds"] = round(secs, 2)
    else:
        tif = a.tif

    ref = gdal.Open(a.ecw)
    out = gdal.Open(tif)
    W, H = ref.RasterXSize, ref.RasterYSize
    w, h = out.RasterXSize, out.RasterYSize
    if (w, h) != (math.ceil(W / a.scale), math.ceil(H / a.scale)):
        sys.exit(f"size mismatch: ecw2tiff {w}x{h}, expected {math.ceil(W / a.scale)}x{math.ceil(H / a.scale)}")
    nb = min(out.RasterCount, ref.RasterCount)
    report.update({
        "width": W, "height": H, "bands_gdal": ref.RasterCount, "bands_ecw2tiff": out.RasterCount,
        "compared_bands": nb,
        "geotransform_gdal": ref.GetGeoTransform(), "geotransform_ecw2tiff": out.GetGeoTransform(),
        "srs_gdal": srs_summary(ref), "srs_ecw2tiff": srs_summary(out),
        "metadata_gdal": ref.GetMetadata(),
    })

    acc = [{"n": 0, "sum_abs": 0.0, "sum_sq": 0.0, "max": -1, "at": None,
            "hist": [0] * len(BUCKETS), "s_ref": 0.0, "s2_ref": 0.0, "s_out": 0.0, "s2_out": 0.0}
           for _ in range(nb)]
    t_gdal = 0.0
    for r0 in range(0, h, a.strip):
        rows = min(a.strip, h - r0)
        y0 = r0 * a.scale
        ysize = min(rows * a.scale, H - y0)
        t = time.perf_counter()
        A = ref.ReadAsArray(0, y0, W, ysize, buf_xsize=w, buf_ysize=rows,
                            band_list=list(range(1, nb + 1)),
                            resample_alg=gdal.GRIORA_NearestNeighbour)
        t_gdal += time.perf_counter() - t
        B = out.ReadAsArray(0, r0, w, rows, band_list=list(range(1, nb + 1)))
        A = A[None] if A.ndim == 2 else A
        B = B[None] if B.ndim == 2 else B
        for b in range(nb):
            a32, b32 = A[b].astype(np.int32), B[b].astype(np.int32)
            d = np.abs(a32 - b32)
            s = acc[b]
            s["n"] += d.size
            s["sum_abs"] += float(d.sum())
            s["sum_sq"] += float((d.astype(np.int64) ** 2).sum())
            m = int(d.max())
            if m > s["max"]:
                iy, ix = np.unravel_index(int(d.argmax()), d.shape)
                s["max"], s["at"] = m, (int(ix), int(r0 + iy))
            for k, (lo, hi) in enumerate(BUCKETS):
                s["hist"][k] += int(((d >= lo) & (d <= hi)).sum())
            s["s_ref"] += float(a32.sum()); s["s2_ref"] += float((a32.astype(np.int64) ** 2).sum())
            s["s_out"] += float(b32.sum()); s["s2_out"] += float((b32.astype(np.int64) ** 2).sum())
        print(f"\r{min(r0 + rows, h)}/{h} rows", end="", file=sys.stderr)
    print(file=sys.stderr)
    report["gdal_read_seconds"] = round(t_gdal, 2)

    report["bands"] = []
    for b, s in enumerate(acc):
        n = s["n"]
        mse = s["sum_sq"] / n
        mr, mo = s["s_ref"] / n, s["s_out"] / n
        report["bands"].append({
            "band": b + 1,
            "max_abs": s["max"], "max_at_xy": s["at"],
            "mean_abs": round(s["sum_abs"] / n, 4),
            "rmse": round(math.sqrt(mse), 4),
            "psnr_db": None if mse == 0 else round(10 * math.log10(255 ** 2 / mse), 2),
            "hist": {f"{lo}-{hi}" if lo != hi else str(lo): c for (lo, hi), c in zip(BUCKETS, s["hist"])},
            "pct_over_2": round(100 * sum(s["hist"][3:]) / n, 4),
            "mean_gdal": round(mr, 4), "std_gdal": round(math.sqrt(max(s["s2_ref"] / n - mr * mr, 0)), 4),
            "mean_ecw2tiff": round(mo, 4), "std_ecw2tiff": round(math.sqrt(max(s["s2_out"] / n - mo * mo, 0)), 4),
        })

    if a.crops:
        os.makedirs(a.crops, exist_ok=True)
        x, y = report["bands"][0]["max_at_xy"]
        cx, cy = max(0, min(x - 128, w - 256)), max(0, min(y - 128, h - 256))
        cw, ch = min(256, w), min(256, h)
        png = gdal.GetDriverByName("PNG")
        for name, ds, sc in (("gdal", ref, a.scale), ("ecw2tiff", out, 1)):
            arr = ds.ReadAsArray(cx * sc, cy * sc, min(cw * sc, ds.RasterXSize - cx * sc),
                                 min(ch * sc, ds.RasterYSize - cy * sc), buf_xsize=cw, buf_ysize=ch,
                                 band_list=list(range(1, min(nb, 3) + 1)))
            mem = gdal.GetDriverByName("MEM").Create("", cw, ch, min(nb, 3), gdal.GDT_Byte)
            mem.WriteArray(arr if arr.ndim == 3 else arr[None])
            png.CreateCopy(os.path.join(a.crops, f"{report['file']}_s{a.scale}_{name}_{cx}_{cy}.png"), mem)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
