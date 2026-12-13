# -*- coding: utf-8 -*-
"""Add every physical spectral band to the existing registered observations.

Run with python -B 01_full_spectrum_observations.py.
Edit the settings below; no command-line arguments are required. Existing
registration, support units, visibility, purity, and weights are reused.
The original seven observed bands are copied exactly. Additional bands use
the identical fractional-pixel footprint averaging on the saved geometry.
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
import concurrent.futures as cf
import csv
import hashlib
import importlib.util
import json
import time
import numpy as np

# --------------------------- Editable settings ---------------------------
PROJECT_ROOT = hpf_paths.CODE_ROOT
SOURCE_FUSION = (hpf_paths.RESULTS_ROOT / 'fusion/1ha')
OUTPUT_ROOT = (hpf_paths.RESULTS_ROOT / 'full_spectrum/1ha')
WORKERS = 8  # all-point scenes require about 2--3 GiB each; avoid other large jobs
KEEP_CACHE = False  # observations are reusable final data, not disposable cache
SCALES = ("s0.01", "s0.25")  # point LOVO and the existing fusion-product support
ALLOW_PENDING_POINT_GEOMETRY = True  # export fusion support first, rerun after step 00
POINT_GEOMETRY_DIR = OUTPUT_ROOT / "geometry" / "03_observations" / "s0.01"
# Prepared by 00_prepare_all_point_geometry.py. All deduplicated LiDAR points
# are eligible for LOVO; no 25% spatial tile sampling is used.
SAMPLE_CHUNK = 100_000
AUDIT_ROWS = 30_000
AUDIT_BANDS_NM = (450.0, 786.0, 850.0)
AUDIT_MAX_ABS = 0.0001  # one native quantization step; fail rather than hide drift
# -------------------------------------------------------------------------


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _load_project():
    fusion = PROJECT_ROOT / "fusion"
    if str(fusion) not in sys.path:
        sys.path.insert(0, str(fusion))
    spec = importlib.util.spec_from_file_location("hpf_observation_reference", fusion / "scripts" / "03_build_observations.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import cv2
    cv2.setNumThreads(1)
    return mod


def _geometry_dir(scale):
    return POINT_GEOMETRY_DIR if scale == "s0.01" else SOURCE_FUSION / "03_observations" / scale


def _signature(scene, geometry_files, bands):
    paths = [Path(scene["data_path"]), Path(scene["hdr_path"]), *map(Path, geometry_files)]
    info = {"files": [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths],
            "bands_0based": bands, "sampling_version": 1}
    return hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()


def _stencil(x, y, h, image_shape):
    """Precompute the exact integral-image interpolation coefficients once.

    A one-pixel footprint reduces algebraically to bilinear image sampling;
    larger footprints use the same four bilinearly sampled integral corners
    as hpf_v1. No smoothing, jitter, rescaling, clipping, or random data.
    """
    H, W = image_shape
    x, y, h = (np.asarray(a, dtype=np.float64) for a in (x, y, h))
    if np.all(h == 0.5):
        x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        fx, fy = x - x0, y - y0
        ix = np.column_stack((y0 * W + x0, y0 * W + x0 + 1,
                              (y0 + 1) * W + x0, (y0 + 1) * W + x0 + 1)).astype(np.int32)
        wt = np.column_stack(((1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy))
        return {"source": "plane", "indices": ix, "weights": wt}
    ix, wt = [], []
    for sx, sy, sign in ((1, 1, 1), (-1, 1, -1), (1, -1, -1), (-1, -1, 1)):
        xx = np.clip(x + sx*h + 0.5, 0, W - 0.000001)
        yy = np.clip(y + sy*h + 0.5, 0, H - 0.000001)
        x0, y0 = np.floor(xx).astype(np.int64), np.floor(yy).astype(np.int64)
        fx, fy = xx-x0, yy-y0
        for dx, dy, w in ((0, 0, (1-fx)*(1-fy)), (1, 0, fx*(1-fy)),
                          (0, 1, (1-fx)*fy), (1, 1, fx*fy)):
            ix.append(((y0+dy)*(W+1)+x0+dx).astype(np.int32))
            wt.append(sign*w/(4*h*h))
    return {"source": "integral", "indices": np.column_stack(ix), "weights": np.column_stack(wt)}


def _sample(source, stencil):
    a = source.ravel()
    ix, wt = stencil["indices"], stencil["weights"]
    result = np.empty(len(ix), dtype=np.float32)
    for start in range(0, len(ix), SAMPLE_CHUNK):
        sl = slice(start, start + SAMPLE_CHUNK)
        result[sl] = np.einsum("ij,ij->i", a[ix[sl]], wt[sl], optimize=False)
    return result


def _task_scene(task):
    start = time.perf_counter()
    mod = _load_project()
    from opf_hsi.envi import open_cube, read_band
    scene_id, info, bands = task["scene_id"], task["scene"], task["bands"]
    resumed, pending = {}, {}
    for scale, entry in task["scales"].items():
        complete_path = Path(entry["complete_path"])
        if complete_path.exists():
            old = _json(complete_path)
            valid = old.get("source_signature") == entry["source_signature"]
            p = Path(old["entry"]["values_npy"])
            if valid and p.exists():
                a = np.load(p, mmap_mode="r")
                valid &= tuple(old["entry"]["shape"]) == a.shape and a.dtype == np.float32
                del a
            else:
                valid = False
            if not valid:
                raise RuntimeError(f"Existing scene output has a different source or is incomplete: {complete_path}")
            resumed[scale] = old
        else:
            pending[scale] = entry
    if not pending:
        return {"scene_id": scene_id, "scales": {k: v["entry"] for k, v in resumed.items()},
                "audit": {k: v["audit"] for k, v in resumed.items()},
                "seconds": 0.0, "resumed": True}
    geometry, values, stencils, audit, output_entries = {}, {}, {}, {}, {}
    for scale, entry in pending.items():
        with np.load(entry["geometry_npz"]) as z:
            g = {k: z[k] for k in ("unit", "us", "vs", "h_px", "vals")}
        if len(np.unique(g["unit"])) != len(g["unit"]):
            raise ValueError(f"Unit ids are not unique within {scene_id}/{scale}")
        geometry[scale] = g
        values[scale] = np.empty((len(g["unit"]), len(bands)), dtype=np.float32)
        stencils[scale] = _stencil(g["us"], g["vs"], g["h_px"], (int(info["lines"]), int(info["samples"])))
        audit[scale] = {}
        output_entries[scale] = dict(entry, shape=[len(g["unit"]), len(bands)], dtype="float32")
    cube, inter = open_cube(info)
    factor = float(info.get("reflectance_scale_factor", 1.0)) or 1.0
    finite_by_scale = {k: np.ones(len(g["unit"]), dtype=bool) for k, g in geometry.items()}
    try:
        for j, bi in enumerate(bands):
            reused = {k: task["scales"][k]["original_bands"].index(bi)
                      for k in geometry if bi in task["scales"][k]["original_bands"]}
            need_audit = info["wavelengths"][bi] in AUDIT_BANDS_NM
            if len(reused) < len(geometry) or need_audit:
                plane = read_band(cube, inter, bi).astype(np.float64) / factor
                I = mod.integral(plane) if any(s["source"] == "integral" for s in stencils.values()) else None
            for scale, g in geometry.items():
                if scale in reused:
                    values[scale][:, j] = g["vals"][:, reused[scale]]
                else:
                    st = stencils[scale]
                    values[scale][:, j] = _sample(plane if st["source"] == "plane" else I, st)
                finite_by_scale[scale] &= np.isfinite(values[scale][:, j])
                if need_audit and scale in reused:
                    stride = max(1, len(g["unit"]) // AUDIT_ROWS)
                    rows = np.arange(0, len(g["unit"]), stride)[:AUDIT_ROWS]
                    if len(rows) == 0:
                        continue
                    st = stencils[scale]
                    sub = {"indices": st["indices"][rows], "weights": st["weights"][rows]}
                    recalculated = _sample(plane if st["source"] == "plane" else I, sub)
                    original = g["vals"][rows, reused[scale]]
                    delta = recalculated.astype(np.float64) - original
                    exact = mod.box_sum(mod.integral(plane), g["us"][rows].astype(float),
                                        g["vs"][rows].astype(float), g["h_px"][rows].astype(float)) / (4*g["h_px"][rows].astype(float)**2)
                    check = float(np.max(np.abs(exact - recalculated)))
                    result = {"rows": len(rows), "max_abs_saved_geometry_error": float(np.max(np.abs(delta))),
                              "rmse_saved_geometry_error": float(np.sqrt(np.mean(delta*delta))),
                              "max_abs_stencil_vs_reference": check, "original_values_retained_exactly": True}
                    audit[scale][str(info["wavelengths"][bi])] = result
                    if result["max_abs_saved_geometry_error"] > AUDIT_MAX_ABS or check > 1e-6:
                        raise RuntimeError(f"Radiometric equivalence audit failed: {scene_id}/{scale}: {result}")
    finally:
        cube.close()
    for scale, entry in output_entries.items():
        path = Path(entry["values_npy"])
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + ".partial")
        with temp.open("wb") as handle:
            np.save(handle, values[scale], allow_pickle=False)
        temp.replace(path)
        entry["finite_rows"] = int(finite_by_scale[scale].sum())
        entry.pop("original_bands", None)
        entry.pop("complete_path", None)
        entry.pop("source_signature", None)
        _save_json(pending[scale]["complete_path"], {
            "scene_id": scene_id, "source_signature": pending[scale]["source_signature"],
            "entry": entry, "audit": audit[scale], "seconds": round(time.perf_counter()-start, 3)})
    for scale, record in resumed.items():
        output_entries[scale] = record["entry"]
        audit[scale] = record["audit"]
    result = {"scene_id": scene_id, "scales": output_entries,
              "audit": audit, "seconds": round(time.perf_counter() - start, 3),
              "spectral_arrays_bytes": sum(a.nbytes for a in values.values()),
              "stencil_arrays_bytes": sum(s["indices"].nbytes+s["weights"].nbytes for s in stencils.values()),
              "reflectance_scale_factor": factor}
    return result


def build_manifest(tasks, results, scenes_data, bands, active_scales):
    first = next(iter(scenes_data["scenes"].values()))
    wavelengths = [float(first["wavelengths"][b]) for b in bands]
    manifest = {"schema": "hpf-full-spectrum-observations-v1", "project_root": str(PROJECT_ROOT),
                "source_fusion": str(SOURCE_FUSION), "output_root": str(OUTPUT_ROOT),
                "bands_0based": bands, "wavelengths_nm": wavelengths,
                "band_names": [f"R{w:g}".replace(".", "p") for w in wavelengths],
                "excluded_scenes": tasks[0]["excluded_scenes"], "scales": {},
                "sampling": {"method": "original hpf_v1 fractional footprint area average",
                             "geometry_precision": "saved float32 us/vs/h_px", "original_bands_reused_exactly": True,
                             "new_bands_smoothing": False, "spectral_indices_excluded": True,
                             "audit": "per-scene radiometric audit in scene_records; maximum error limited to one raw quantization step"},
                "workers": WORKERS, "keep_cache": KEEP_CACHE}
    prior_path = OUTPUT_ROOT / "observations" / "manifest.json"
    if prior_path.exists():
        prior = _json(prior_path)
        if prior["bands_0based"] != bands or prior["wavelengths_nm"] != wavelengths:
            raise RuntimeError("Cannot merge observations with different physical wavelengths")
        manifest["scales"] = prior["scales"]
    lookup = {r["scene_id"]: r for r in results}
    for scale in active_scales:
        gd = _geometry_dir(scale)
        meta = _json(gd / "observations_meta.json")
        manifest["scales"][scale] = {"geometry_dir": str(gd), "metadata_path": str(gd/"observations_meta.json"),
            "units_npz": str(gd/"units.npz"), "points_npz": str(gd/"points.npz"),
            "support_m": meta["support_m"], "point_tile_fraction": meta["prepare"].get("point_tile_fraction", 1.0),
            "scenes": [dict(lookup[t["scene_id"]]["scales"][scale], scene_id=t["scene_id"]) for t in tasks]}
    manifest["pending_scales"] = [s for s in SCALES if s not in manifest["scales"]]
    manifest["complete"] = not manifest["pending_scales"]
    return manifest


def main():
    start = time.perf_counter()
    scene_data = _json(SOURCE_FUSION / "01_scenes" / "scenes.json")
    scenes = scene_data["scenes"]
    first = next(iter(scenes.values()))
    bands = [i for i, wl in enumerate(first["wavelengths"]) if float(wl) > 0]
    if len(bands) != 164:
        raise ValueError(f"Expected 164 physical bands; found {len(bands)}")
    qa = _json(SOURCE_FUSION / "03_observations" / "scene_qa.json")
    excluded = set(qa.get("excluded", []))
    active_scales = list(SCALES)
    if "s0.01" in active_scales and not (_geometry_dir("s0.01")/"observations_meta.json").exists():
        if not ALLOW_PENDING_POINT_GEOMETRY:
            raise FileNotFoundError(_geometry_dir("s0.01")/"observations_meta.json")
        active_scales.remove("s0.01")
        print("Full-point geometry pending: exporting fusion support first. Rerun this script after step 00.", flush=True)
    metas = {s: _json(_geometry_dir(s)/"observations_meta.json") for s in active_scales}
    if "s0.01" in metas:
        point_fraction = float(metas["s0.01"]["prepare"].get("point_tile_fraction", 0))
        if point_fraction != 1.0:
            raise ValueError(f"This run requires all-point geometry (fraction 1.0), got {point_fraction}")
    scene_ids = [sid for sid in metas["s0.25"]["scenes"] if sid not in excluded]
    root = OUTPUT_ROOT / "observations"
    root.mkdir(parents=True, exist_ok=True)
    tasks = []
    for sid in scene_ids:
        if scenes[sid]["wavelengths"] != first["wavelengths"]:
            raise ValueError(f"Wavelength mapping differs in {sid}")
        entries = {}
        for scale, meta in metas.items():
            groups = meta.get("band_groups_0based", [[b] for b in meta["bands_0based"]])
            if groups != [[b] for b in meta["bands_0based"]]:
                raise ValueError("Reusing averaged representative bands as physical bands is prohibited")
            p = _geometry_dir(scale)/f"scene_{sid}.npz"
            if not p.exists():
                raise FileNotFoundError(p)
            entries[scale] = {"geometry_npz": str(p), "values_npy": str(root/scale/f"scene_{sid}.npy"),
                              "original_bands": meta["bands_0based"],
                              "source_signature": _signature(scenes[sid], [p], bands),
                              "complete_path": str(root/scale/"scene_records"/f"{sid}.json")}
        tasks.append({"scene_id": sid, "scene": scenes[sid], "bands": bands, "scales": entries,
                      "excluded_scenes": sorted(excluded)})
    _save_json(root/"run_plan.json", {"scenes": len(tasks), "physical_bands": len(bands), "workers": WORKERS,
                                    "scales": active_scales, "geometry_dirs": {k: str(_geometry_dir(k)) for k in active_scales}})
    print(f"Exporting {len(bands)} physical bands for {len(tasks)} scenes with {WORKERS} workers", flush=True)
    results = []
    with cf.ProcessPoolExecutor(max_workers=WORKERS) as executor:
        futures = {executor.submit(_task_scene, t): t["scene_id"] for t in tasks}
        for future in cf.as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"[{len(results):02d}/{len(tasks)}] {result['scene_id']} {result['seconds']:.1f}s"
                  + (" (reused)" if result.get("resumed") else ""), flush=True)
    manifest = build_manifest(tasks, results, scene_data, bands, active_scales)
    manifest_path = root/"manifest.json"
    previous = _json(manifest_path) if manifest_path.exists() else None
    previous_content = {k: v for k, v in (previous or {}).items() if k != "runtime_s"}
    if previous is not None and previous_content == manifest:
        # Downstream checkpoints fingerprint the manifest. A no-op rerun must
        # not turn a changed wall-clock runtime into a changed scientific input.
        manifest = previous
        print("Verified existing observation manifest; scientific inputs unchanged.", flush=True)
    else:
        manifest["runtime_s"] = round(time.perf_counter()-start, 3)
        _save_json(manifest_path, manifest)
    with (OUTPUT_ROOT/"wavelength_mapping.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["output_column_0based", "source_band_0based", "wavelength_nm", "las_dimension"])
        writer.writerows(zip(range(len(bands)), bands, manifest["wavelengths_nm"], manifest["band_names"]))
    print(f"Complete: {root/'manifest.json'} ({manifest['runtime_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
