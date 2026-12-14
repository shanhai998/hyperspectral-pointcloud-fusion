# -*- coding: utf-8 -*-
"""Fuse all physical bands with hpf_v1's unchanged quality and weight rules.

Run after 01_full_spectrum_observations.py. The full 1 ha cloud retains every
deduplicated LiDAR point and the existing 0.25 m spectral support. Only the
number of physical spectral bands changes. LAS/LAZ is written in chunks.
"""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import hpf_paths

import os
sys.dont_write_bytecode = True
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import csv
import json
import time
import numpy as np

# --------------------------- Editable settings ---------------------------
PROJECT_ROOT = hpf_paths.CODE_ROOT
OUTPUT_ROOT = (hpf_paths.RESULTS_ROOT / 'full_spectrum/1ha')
PRODUCT_NAME = "hpf_1ha_full_spectrum.laz"
FUSION_SCALE = "s0.25"
MIN_P_SELF, MIN_F_VALID = 0.5, 0.9
ACCUMULATE_ROWS = 20_000
WRITE_ROWS = 100_000
KEEP_CACHE = False
# -------------------------------------------------------------------------


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _save_json(path, obj):
    p = Path(path)
    tmp = p.with_name(p.name+".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def accumulate(manifest):
    scale = manifest["scales"][FUSION_SCALE]
    with np.load(scale["units_npz"]) as z:
        nu = len(z["n_points"])
    nb = len(manifest["bands_0based"])
    # 4.1 GiB total for the three 1.05M x 164 double-precision accumulators.
    # Single pass over scene files is faster than rereading every band block.
    s1, s2, s1_all = (np.zeros((nu, nb), dtype=np.float64) for _ in range(3))
    wc, wa, vz_sum = (np.zeros(nu, dtype=np.float64) for _ in range(3))
    nc, na = np.zeros(nu, np.int16), np.zeros(nu, np.int16)
    contributions = []
    for i, entry in enumerate(scale["scenes"]):
        y = np.load(entry["values_npy"], mmap_mode="r")
        if y.shape != tuple(entry["shape"]) or y.shape[1] != nb:
            raise ValueError(f"Invalid spectrum shape: {entry['values_npy']}")
        with np.load(entry["geometry_npz"]) as z:
            unit = z["unit"].astype(np.int64)
            weight = z["w"].astype(np.float64)
            clear_geom = (z["p_self"] >= MIN_P_SELF) & (z["f_valid"] >= MIN_F_VALID)
            vz = np.degrees(np.arccos(np.clip(z["vz"].astype(np.float64), -1, 1)))
        if len(unit) != len(y) or np.any(np.diff(unit) <= 0):
            raise ValueError("Geometry rows must match the spectra and have sorted unique units")
        num_clear, num_finite = 0, 0
        for start in range(0, len(unit), ACCUMULATE_ROWS):
            sl = slice(start, start+ACCUMULATE_ROWS)
            u, block, w = unit[sl], np.asarray(y[sl], dtype=np.float64), weight[sl]
            finite = np.all(np.isfinite(block), axis=1)
            clear = clear_geom[sl] & finite
            na[u] += 1
            ua, ya, weights = u[finite], block[finite], w[finite]
            s1_all[ua] += weights[:, None] * ya
            wa[ua] += weights
            uc, yc, weights = u[clear], block[clear], w[clear]
            s1[uc] += weights[:, None] * yc
            s2[uc] += weights[:, None] * yc * yc
            wc[uc] += weights
            vz_sum[uc] += weights * vz[sl][clear]
            nc[uc] += 1
            num_clear += int(clear.sum())
            num_finite += int(finite.sum())
        contributions.append({"scene_id": entry["scene_id"], "observations": len(unit),
                              "finite_observations": num_finite, "clear_observations": num_clear})
        del y
        print(f"[{i+1:02d}/{len(scale['scenes'])}] fused {entry['scene_id']}", flush=True)
    product_dir = OUTPUT_ROOT / "fusion"
    product_dir.mkdir(parents=True, exist_ok=True)
    final_path = product_dir / "fused_unit_spectra.npy"
    temp = final_path.with_name(final_path.name+".partial")
    fused = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(nu, nb))
    view_cv = np.full(nu, np.nan, np.float32)
    has_clear, has_any = wc > 0, wa > 0
    for start in range(0, nu, ACCUMULATE_ROWS):
        sl = slice(start, start+ACCUMULATE_ROWS)
        clear, any_ = has_clear[sl], has_any[sl]
        values = np.full((len(clear), nb), np.nan, dtype=np.float64)
        values[clear] = s1[sl][clear] / wc[sl][clear, None]
        fallback = any_ & ~clear
        values[fallback] = s1_all[sl][fallback] / wa[sl][fallback, None]
        fused[sl] = values
        variance = np.maximum(s2[sl][clear] / wc[sl][clear, None] - values[clear]**2, 0)
        cv = np.sqrt(variance)/np.maximum(np.abs(values[clear]), 1e-6)
        q = view_cv[sl]
        q[clear] = np.mean(cv, axis=1)
    fused.flush()
    del fused, s1, s2, s1_all
    temp.replace(final_path)
    mean_vz = np.full(nu, np.nan, np.float32)
    mean_vz[has_clear] = vz_sum[has_clear] / wc[has_clear]
    quality = {"n_views": na, "n_clear_views": nc, "fused_from_clear": has_clear.astype(np.uint8),
               "view_cv": view_cv, "mean_view_zenith_deg": mean_vz}
    qpath = product_dir/"unit_quality.npz"
    with qpath.with_name(qpath.name+".partial").open("wb") as f:
        np.savez(f, **quality)
    qpath.with_name(qpath.name+".partial").replace(qpath)
    with (product_dir/"scene_contributions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(contributions[0]))
        writer.writeheader()
        writer.writerows(contributions)
    return final_path, quality, contributions


def write_cloud(manifest, fused_path, quality):
    import laspy
    sys.path.insert(0, str(PROJECT_ROOT/"fusion"))
    from opf_hsi.pcio import _LAS_STANDARD, _norm_name, _safe_extra_name
    from opf_hsi.pcio import check_writer
    scale = manifest["scales"][FUSION_SCALE]
    with np.load(scale["points_npz"]) as z:
        points = {k: z[k] for k in z.files}
    xyz, pu = points["xyz"], points["unit"].astype(np.int64)
    fused = np.load(fused_path, mmap_mode="r")
    if pu.min() < 0 or pu.max() >= len(fused):
        raise ValueError("Fusion product geometry must contain the entire valid support-unit mapping")
    wavelengths, names = np.asarray(manifest["wavelengths_nm"]), manifest["band_names"]
    jr, jn = (int(np.argmin(abs(wavelengths-t))) for t in (670.0, 850.0))
    den = fused[:, jn].astype(np.float64) + fused[:, jr].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = ((fused[:, jn].astype(np.float64)-fused[:, jr].astype(np.float64))/den).astype(np.float32)
    ndvi[~np.isfinite(ndvi)] = np.nan
    # Preserve hpf_v1's source-field mapping and quality fields.
    extras = dict(quality)
    point_fields = {k: points[k] for k in ("sun_visibility", "sky_view_factor", "illumination_class",
                    "depth_below_canopy_m", "height_above_ground_m")}
    point_fields["support_unit"] = points["unit"].astype(np.int32)
    for k, v in points.items():
        if k.startswith("src_"):
            point_fields[k[4:]] = v
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.floor(np.nanmin(xyz, axis=0))
    used = {n.lower() for n in header.point_format.dimension_names}
    definitions = [laspy.ExtraBytesParams(name=n, type=np.float32, description=f"apparent DRF at {w:g} nm")
                   for n, w in zip(names, wavelengths)]
    used.update(n.lower() for n in names)
    definitions.append(laspy.ExtraBytesParams(name="NDVI", type=np.float32))
    used.add("ndvi")
    for n, a in extras.items():
        definitions.append(laspy.ExtraBytesParams(name=n, type=a.dtype))
        used.add(n.lower())
    mappings, assigned_standard = [], set()
    for name, a in point_fields.items():
        key = _norm_name(name)
        standard = _LAS_STANDARD.get(key)
        if standard and standard[0] not in assigned_standard:
            dim, low, high = standard
            valid = np.all(np.isfinite(a))
            if low is not None:
                valid &= bool(np.all(np.mod(a, 1) == 0) and a.min() >= low and a.max() <= high)
            if valid:
                mappings.append((name, dim))
                assigned_standard.add(dim)
                continue
        extra_name = _safe_extra_name(name, used)
        dt = a.dtype if a.dtype.kind in "iuf" and a.dtype.itemsize <= 8 else np.dtype(np.float32)
        if dt.kind == "f" and dt.itemsize < 4:
            dt = np.dtype(np.float32)
        definitions.append(laspy.ExtraBytesParams(name=extra_name, type=dt))
        mappings.append((name, extra_name))
    header.add_extra_dims(definitions)
    header.vlrs.append(laspy.VLR(user_id="HPF", record_id=1, description="Physical wavelength mapping",
        record_data=json.dumps({"wavelengths_nm": wavelengths.tolist(), "dimension_names": names,
                                "spectral_support_m": scale["support_m"]}).encode("utf-8")))
    rgb_spec = []
    for target in (650, 550, 450):
        j = int(np.argmin(abs(wavelengths-target)))
        a = fused[pu, j]
        lo, hi = np.percentile(a[np.isfinite(a)], [2, 98])
        rgb_spec.append((j, lo, hi))
    fmt = check_writer(Path(PRODUCT_NAME).suffix.lstrip("."))
    path = OUTPUT_ROOT/"fusion"/Path(PRODUCT_NAME).with_suffix("."+fmt)
    temp = path.with_name(path.stem+".partial"+path.suffix)
    with laspy.open(temp, mode="w", header=header, do_compress=(fmt == "laz")) as writer:
        for start in range(0, len(xyz), WRITE_ROWS):
            sl = slice(start, start+WRITE_ROWS)
            unit = pu[sl]
            rec = laspy.ScaleAwarePointRecord.zeros(len(unit), header=header)
            rec.x, rec.y, rec.z = xyz[sl, 0], xyz[sl, 1], xyz[sl, 2]
            values = fused[unit]
            for j, n in enumerate(names):
                rec[n] = values[:, j]
            rec.NDVI = ndvi[unit]
            for n, a in extras.items():
                rec[n] = a[unit]
            for source_name, dimension_name in mappings:
                rec[dimension_name] = point_fields[source_name][sl]
            for channel, (j, lo, hi) in zip(("red", "green", "blue"), rgb_spec):
                a = values[:, j]
                rgb = np.zeros(len(a), dtype=np.uint16)
                good = np.isfinite(a)
                rgb[good] = np.clip((a[good]-lo)/max(hi-lo, 1e-9)*255, 0, 255).astype(np.uint8).astype(np.uint16)*257
                rec[channel] = rgb
            writer.write_points(rec)
            if start // WRITE_ROWS % 10 == 0:
                print(f"Writing point cloud: {min(start+WRITE_ROWS, len(xyz)):,}/{len(xyz):,}", flush=True)
    with laspy.open(temp) as reader:
        if reader.header.point_count != len(xyz):
            raise RuntimeError("Written point count differs from input")
        head = reader.read_points(min(2000, len(xyz)))
        if not set(names).issubset(set(head.point_format.extra_dimension_names)):
            raise RuntimeError("Written cloud has missing spectral bands")
        for j, n in enumerate(names):
            np.testing.assert_array_equal(np.asarray(head[n]), fused[pu[:len(head)], j])
    temp.replace(path)
    return path, {"points_written": len(xyz), "support_units": len(fused),
                  "spectral_support_m": scale["support_m"], "physical_bands": len(names),
                  "ndvi_red_nm": float(wavelengths[jr]), "ndvi_nir_nm": float(wavelengths[jn]),
                  "observed_points": int(np.count_nonzero(quality["n_views"][pu])),
                  "clear_observed_points": int(np.count_nonzero(quality["n_clear_views"][pu])),
                  "point_record_bytes": header.point_format.size, "file_bytes": path.stat().st_size}


def main():
    start = time.perf_counter()
    manifest = _json(OUTPUT_ROOT/"observations"/"manifest.json")
    if manifest["schema"] != "hpf-full-spectrum-observations-v1":
        raise ValueError("Unknown observation manifest schema")
    if len(manifest["bands_0based"]) != 164:
        raise ValueError("The production fusion product must contain 164 physical bands")
    summary_path = OUTPUT_ROOT/"fusion"/"fusion_summary.json"
    if summary_path.exists():
        old = _json(summary_path)
        p = Path(old["output_pointcloud"])
        if p.exists() and p.stat().st_size == old["file_bytes"]:
            print(f"Verified completed product already exists: {p}")
            return
        raise RuntimeError("Existing product summary does not match its point-cloud file")
    fused, quality, contributions = accumulate(manifest)
    path, summary = write_cloud(manifest, fused, quality)
    summary.update({"output_pointcloud": str(path), "unit_spectra": str(fused),
                    "wavelengths_nm": manifest["wavelengths_nm"], "band_names": manifest["band_names"],
                    "source_observation_manifest": str(OUTPUT_ROOT/"observations"/"manifest.json"),
                    "excluded_scenes": manifest["excluded_scenes"],
                    "scenes": len(contributions), "observations_total": sum(r["observations"] for r in contributions),
                    "clear_observations_total": sum(r["clear_observations"] for r in contributions),
                    "fusion": "weighted mean of clear observations; all-observation fallback where no clear observation exists",
                    "weight": "unchanged registration weight times footprint purity",
                    "quantity": "multi-view composite of apparent directional reflectance factors (DRF)",
                    "runtime_s": round(time.perf_counter()-start, 3), "keep_cache": KEEP_CACHE})
    _save_json(summary_path, summary)
    print(f"Complete: {path} ({summary['runtime_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
