# HPF

HPF links multi-angle hyperspectral images to a LiDAR point cloud. It fuses clear views into a spectrum for each point or support unit, reconstructs the apparent directional reflectance factor (DRF) at specified viewing directions, and tests those predictions by withholding entire images.

| Workflow | Entry point | What it produces |
| --- | --- | --- |
| Fusion | [Fusion scripts](fusion/scripts) | A registered, spectrally attributed point cloud and the per-view observations used for reconstruction |
| Directional reconstruction | [reconstruct.py](reconstruction/reconstruct.py) | Point-wise Directional Reconstruction (PDR) at the virtual views specified in the configuration |
| Leave-one-view-out validation (LOVO) | [run_lovo.py](lovo/run_lovo.py) | Predictions scored against a withheld view, with metrics by band and scene |

## Downloads

[Download HPF v2.0.0 for Windows x64](https://github.com/shanhai998/hyperspectral-pointcloud-fusion/releases/download/v2.0.0/HPF-v2.0.0-Windows-x64.7z) · [Release notes and source archives](https://github.com/shanhai998/hyperspectral-pointcloud-fusion/releases/tag/v2.0.0)

Extract the entire 7z archive, open the HPF folder and run `HPF.exe`. Keep `HPF_runtime` beside the executable. The desktop application includes its Python runtime. The setup instructions below apply to the Python source.

### Comparison videos

Each 10-second video shows a point cloud coloured by RGB, NDVI or NDWI. Compare multi-view HPF fusion with values assigned to the points from an orthophoto.

| Display | HPF fusion | Orthophoto assignment |
| --- | --- | --- |
| RGB | [HPF RGB](https://github.com/shanhai998/hyperspectral-pointcloud-fusion/releases/download/v2.0.0/hpf_v2_rgb.mp4) | [Orthophoto RGB](https://github.com/shanhai998/hyperspectral-pointcloud-fusion/releases/download/v2.0.0/orthophoto_rgb.mp4) |
| NDVI | [HPF NDVI](https://github.com/shanhai998/hyperspectral-pointcloud-fusion/releases/download/v2.0.0/hpf_v2_ndvi.mp4) | [Orthophoto NDVI](https://github.com/shanhai998/hyperspectral-pointcloud-fusion/releases/download/v2.0.0/orthophoto_ndvi.mp4) |
| NDWI | [HPF NDWI](https://github.com/shanhai998/hyperspectral-pointcloud-fusion/releases/download/v2.0.0/hpf_v2_ndwi.mp4) | [Orthophoto NDWI](https://github.com/shanhai998/hyperspectral-pointcloud-fusion/releases/download/v2.0.0/orthophoto_ndwi.mp4) |

## Set up the Python source

Use Python 3.10 or newer in a virtual environment. From the repository root, install the CPU workflow dependencies.

```sh
python -m pip install -r requirements.txt
```

Copy [the main configuration](config/hpf_v1.yaml) to `config/study.local.yaml`. Relative input paths in the supplied templates start at the repository root. Supply your own data and update these settings before running.

| Setting | Input or decision |
| --- | --- |
| `paths.ref_root` | A directory of ENVI reflectance headers and their matching binary cubes. Keep each header with its data file. |
| `paths.observation_source` | A CSV or Excel pose table. Match `#Label` or `FileName` to each image and supply camera coordinates and view angles. The reader accepts columns such as `Longitude`, `Latitude`, `Altitude`, `Azimuth` and `Zenith`. Set `paths.bref_excel` to `null` if you have no backup table. |
| `paths.pointcloud` | A LAS, LAZ or PLY point cloud. Set the matching coordinate system in `crs` and review the camera dimensions, field of view and orientation in `camera_model`. |
| `solar_geometry` | The GPS time column is optional. For solar geometry, use acquisition times from the table, calibrate the ENVI header clock with your own reference scene or clock offset, or set `fixed_datetime_local` when one representative time is appropriate. Check the time zone. |
| `bands`, `registration`, `fusion`, `reconstruction` | Select bands for your sensor, set any regions to exclude, choose the support size and set the virtual views. Use `registration.import_from` only for the same imagery and point-cloud coordinate frame. |

The template band numbers and appended index channels follow the study sensor. Verify them against your ENVI headers. Set the clock reference and any excluded regions for your site. If the projection falls outside the supplied CRS candidates, add the appropriate transformation to `config/crs_candidates.json`. The `*_test.yaml` examples refer to a smaller point cloud that you supply.

## Run the three workflows

On Windows, run the following from the repository root. The launcher uses the Python on `PATH`. Set `HPF_PYTHON` to an interpreter path to select a different environment.

```powershell
.\run\run_all.bat config\study.local.yaml
```

The launcher runs fusion, reconstruction and LOVO in order. On any platform you can invoke the same stages individually.

```sh
python fusion/scripts/01_prepare_scenes.py --config config/study.local.yaml
python fusion/scripts/02_register_scenes.py --config config/study.local.yaml
python fusion/scripts/03_build_observations.py --config config/study.local.yaml
python reconstruction/scene_qa.py --config config/study.local.yaml --prepare-if-missing
python fusion/scripts/04_fuse_pointcloud.py --config config/study.local.yaml
python reconstruction/reconstruct.py --config config/study.local.yaml
python lovo/run_lovo.py --config config/study.local.yaml
```

Fusion records the radiometric screen in `03_observations/scene_qa.json` and reuses it on later runs. Use a separate output directory or run name when changing the dataset. LOVO removes the target scene from the shared fit and from each point's training views. It evaluates PDR and the same-point training mean on the same eligible observations.

For point-level LOVO, copy [the point configuration](config/hpf_v1_point.yaml) to `config/study.local_point.yaml`. Give it the same input paths and run name as the main configuration. The Windows launcher detects the paired filename and runs the extra point-level step. To run it separately, use `run/run_point_level.bat` with the point configuration, or run `fusion/scripts/03_build_observations.py` and then `lovo/point_level.py` with that configuration.

## Find the results

The default results directory is `output/<checkout-name>/`. The run tag defaults to the point-cloud filename stem. Selecting `bands.mode: all` adds `_allbands` to this tag. `HPF_RESULTS_ROOT` overrides the results directory.

| Under the results directory | Files to inspect with the default PDR and LAZ settings |
| --- | --- |
| `fusion/<run-tag>/04_fusion/` | `hpf_<stem>.laz`, `fusion_summary.json` |
| `reconstruction/<run-tag>/PDR/` | `hdrf_<stem>.laz`, `virtual_views.npz`, `reconstruction_summary.json` |
| `lovo/<run-tag>/PDR/` | `lovo_summary.json`, `lovo_table.csv`, `lovo_per_scene.csv` |

## Reproduce the study's full-spectrum run

The study workflow uses 164 physical reflectance bands and the `1ha` run layout. The standard commands above support other datasets. To use the study scripts, first complete the main and paired point configurations. Keep the prepared `fusion/1ha/` directories, including the point preprocessing cache and the scene screening record. Set `HPF_POINT_CONFIG` to your local point configuration when it differs from `config/hpf_v1_point.yaml`.

1. Run [00_prepare_all_point_geometry.py](run/full_spectrum/00_prepare_all_point_geometry.py), then [01_full_spectrum_observations.py](run/full_spectrum/01_full_spectrum_observations.py). These prepare all-point geometry and sample the physical bands on that geometry.
2. For a fused product, run [02_full_spectrum_fusion.py](run/full_spectrum/02_full_spectrum_fusion.py) for full-spectrum fusion or [01_fuse_pointcloud.py](run/point_selected/01_fuse_pointcloud.py) for the seven-band point cloud.
3. For full-spectrum PDR validation, run [01_run_pdr_full_spectrum.py](run/pdr/01_run_pdr_full_spectrum.py) in an environment with CUDA-enabled PyTorch and a compatible GPU. `HPF_REFERENCE_PYTHON` selects the Python interpreter for the independent CPU check. Predictions and the run record are written under `pdr/1ha/lovo/`.
4. To aggregate the completed study predictions at 0.25, 0.5, 1 and 2 m, run [03_aggregate_pdr_predictions.py](run/pdr/03_aggregate_pdr_predictions.py). This script checks the study cohort and the completed run's fingerprint. For a reproduced run with the same cohort, set `HPF_RUN_FINGERPRINT` from its `run_state.json`.

See [METHODS.md](METHODS.md) for the reflectance quantity, visibility criteria, PDR estimator and validation protocol.
