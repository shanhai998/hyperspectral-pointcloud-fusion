# Fusion, directional reconstruction and validation

PDR means **Point-wise Directional Reconstruction**. It combines fourteen shared geometry terms with robust point-specific angular residuals. The public configurations are `view_mean`, `geometry_response` and `PDR`. The default selector `final` runs PDR.

## 1. Quantity and observation support

We use **apparent directional reflectance factor (DRF)** for the white-panel-referenced signal from the image footprint associated with a LiDAR point at a given viewing direction. Under flight conditions, the signal can include direct sunlight, diffuse skylight and light scattered by nearby foliage and the background. Some file and module names retain `hdrf` for compatibility.

Each LiDAR point remaining after millimetre-coordinate deduplication is associated individually with imagery. The current point branch samples a nominal one-pixel square at its corrected image position, using subpixel area averaging equivalent to bilinear sampling. The point branch assigns spectra to individual points. The optical footprint sets the spectral resolution.

## 2. Preparation, registration and fusion

Scene identifiers connect ENVI reflectance cubes, camera records and acquisition times. Physical bands are separated from additional index channels, reflectance scaling is restored, and the camera clock offset and meridian convergence are applied to place solar and viewing directions in the LiDAR reference frame.

Registration combines LiDAR structural rendering with near-infrared image matching, robust camera resection, joint camera adjustment, two texture-bootstrap updates and a smooth residual displacement field. The field corrects spectral sampling positions. Rigid three-dimensional projection supplies depth visibility and structural descriptors. Registration evaluation distinguishes spatially blocked camera checks, checkerboard local-field checks and neighbouring-image consistency.

Visibility uses image boundaries and depth consistency. Clear observations require a self-surface fraction of at least 0.5, a valid footprint fraction of at least 0.9, and finite values in all fitted physical bands. Observation weights combine scene registration quality and footprint purity. In the original study the radiometric screen excluded scene 057 before validation. The fusion runner reuses an existing screening record. For a new dataset it computes the record from clear observations after registration.

The representative fusion product retains seven physical bands at 450, 550, 650, 670, 786, 850 and 1002 nm, with NDVI derived from 670 and 850 nm. Each point receives a weighted mean of its clear views. If a point has no clear views, fusion uses finite candidate observations and flags the result. A point with no usable candidate has a missing spectrum. Direction-resolved observations are retained separately for PDR.

## 3. Shared geometry and point-specific residuals

PDR first fits a quality-weighted, within-point-centred geometric response, sharing one coefficient vector per band across points. The geometry basis contains eight phase-angle hat functions, five view-zenith hat functions and one squared off-axis term. Phase knots are 0, 2, 5, 10, 20, 35, 60, 100 and 180 degrees. View-zenith knots are 0, 15, 30, 45, 60 and 90 degrees. Each hat family omits its last basis function. The off-axis angle is normalized by 20 degrees before squaring. The relative ridge coefficient is 0.001.

Relative residuals of each point's training observations are clipped to the interval from minus one to three. A Huber location adjustment recentres the point level, using tuning constant 1.5 and a robust scale floor of 0.02. The scale uses the median of the absolute residuals before recentering. All fitted physical bands jointly determine the subsequent observation-level robust noise inflation, with threshold 2.0.

For each target direction, robust simple kriging uses at most the sixteen nearest training viewing directions of the same point. The covariance is Matérn 3/2, with angular scale 20 degrees and nugget 0.3. The diagonal noise term accounts for observation quality and multiband outliers, using 0.6 as the quality reference. The local correction has zero prior mean and is combined multiplicatively with the global response and robust point level. Numerical guards and the global fallback are implemented in `reconstruction/hdrf/model.py`.

PDR uses the same point's training spectra for its local correction. LiDAR supplies geometry, correspondence, visibility, purity and weights. The fourteen regression terms depend on phase angle, viewing zenith angle and image off-axis position.

## 4. Leave-one-view-out validation

The study’s full-spectrum LOVO analysis used 60 retained scenes and 164 physical bands. The configurable workflow applies the same whole-scene holdout to the supplied scenes and bands. In each fold the target scene is removed simultaneously from every point, including shared-model estimation, point means and local residual fitting. Each evaluated point has at least three clear training observations. Parameters are refitted using the remaining scenes, then predictions are paired with the withheld observations.

Point–scene pairs receive equal weight in reported errors. The directional coefficient of determination uses the fold-specific same-point training mean as its reference. NDVI uses a separate mask for valid red and near-infrared denominators.

Horizontal grids of 0.25, 0.5, 1 and 2 metres aggregate the same valid point predictions and observations separately within each withheld scene. Each grid uses the existing point predictions. Grid NDVI is calculated from mean red and near-infrared reflectances. Equal weighting of non-empty grid–scene pairs differs from point weighting, so reduced RMSE need not imply an increased coefficient of determination.

Parameter selection and screening used the same plot in the study. Holding out a scene tests predictions at points observed from other directions. Testing transfer to another site or date requires independent data.
