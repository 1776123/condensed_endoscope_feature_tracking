# endoscope-feature-tracking
Establishing feature correspondence and confidence estimation for multiple monocular endoscope vision views.
# CT-Guided Endoscopic Surface Reconstruction

Developing a computational framework for anatomical feature correspondence, camera localization, and intraoperative surface reconstruction by integrating monocular endoscopic video with preoperative CT geometry.

![CT-guided motion consistency experiment](assets/motion_consistency.png)

*Preliminary CT-guided motion consistency experiment using synchronized endoscopic video, optical tracking measurements, and calibrated CT surface renderings from the ESS-IO dataset.*

## Research Objectives

- Establish robust anatomical feature correspondence across endoscopic observations.
- Incorporate preoperative CT geometry as an anatomical prior for endoscopic localization.
- Investigate geometric and temporal consistency between observed and predicted anatomical features.

## Current Implementation

- RGB structure tensor analysis, corner detection, and directional edge extraction.
- Structural feature tracking and optical flow.
- DICOM volume processing, morphological segmentation, and marching cubes surface reconstruction.
- Mesh refinement and view-dependent anatomical rendering.
- Temporal synchronization and quaternion-based rigid pose interpolation.
- Angle-dependent endoscopic camera calibration and radial distortion correction.
- Cross-modal contour correspondence and depth-based motion prediction.

## Preliminary Results

In an initial single-frame experiment, incorporating the endoscope's optical calibration increased nearest-edge agreement within a 15-pixel tolerance from 32.9% to 42.8%.

A subsequent temporal consistency experiment evaluated CT-based feature motion predictions against observed optical flow. The initial RMS prediction error of 180.41 pixels highlights unresolved challenges in anatomical alignment, surface segmentation, and cross-modal correspondence.

These experiments establish an initial computational framework rather than validated anatomical registration.

## Dataset and Acknowledgements

This research utilizes the [Inside-Out Endoscopic Spine Surgery Dataset (ESS-IO)](https://peetzha.github.io/ess-io/), which provides endoscopic recordings, optical tracking measurements, camera calibration data, and preoperative CT imaging acquired using a high-fidelity surgical training model.

Dataset repository: https://github.com/peetzha/ess-io-dataset

### Citation

Zhang, P., Shen, Y., Giraud, F., Cavalcanti, N. A., Pollefeys, M., Laux, C. J., Fürnstahl, P., & Esfandiari, H. (2026). Markerless inside-out tool tracking for endoscopic spine surgery: a benchmarking study and clinical dataset. *International Journal of Computer Assisted Radiology and Surgery*.

https://doi.org/10.1007/s11548-026-03625-z


