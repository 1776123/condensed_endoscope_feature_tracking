# Endoscopic Feature Extraction and Correspondence

Investigating anatomical feature detection and correspondence in monocular lumbar endoscopy as a foundation for camera localization, 3D surface reconstruction, and image-guided surgery.

## Methods

- Circular field-of-view masking.
- RGB structure tensor analysis, Harris and Shi-Tomasi feature detection.
- Structural SSD matching with forward-backward filtering.
- Pyramidal Lucas-Kanade optical flow.
- SIFT feature detection and descriptor matching.

## Results

The three tracking methods were evaluated using known synthetic image translations of 5, 15, 30, and 40 pixels.

Lucas-Kanade achieved approximately 100% accurate correspondence and the lowest endpoint RMSE, while SIFT produced the greatest number of correspondences.

![Tracking comparison](figures/comparison_all_Left1End_synthetic_20261220_224529/accuracy.png)

These results are limited to synthetic translational motion and do not establish performance under physical camera motion.

## Future Work

Relative camera pose estimation, 3D triangulation, and anatomical surface registration to preoperative CT imaging.

## Dataset

[Inside-Out Endoscopic Spine Surgery Dataset (ESS-IO)](https://peetzha.github.io/ess-io/)

https://doi.org/10.1007/s11548-026-03625-z

## Author

Zaeem Qureshi | Johns Hopkins University\
Katherine Lynch | Johns Hopkins University\
Mathematical Image Analysis — Fall 2026