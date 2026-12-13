# Line A gradient input validation

The image-space descriptor differentiates the negative sum of ten Gaussian edge responses. With fixed visibility and neighbor membership, sum the edge residual vectors weighted by their Gaussian kernels and divide by 81. The right-local projection Jacobian maps that two-component image gradient to the three-component pose gradient. The Hessian norm is a separate curvature descriptor.

| Central-difference step, rad | Stable features out of 578 | Relative L2 error, stable features | Relative L2 error, all features |
|---|---:|---:|---:|
| 10⁻⁶ | 577 | 4.61×10⁻⁹ | 0.00425 |
| 10⁻⁵ | 568 | 4.61×10⁻⁷ | 0.56111 |
| 10⁻⁴ | 472 | 4.45×10⁻⁵ | 0.11924 |

This one-frame Validation pilot documents the effect of real visibility and neighbor changes. Boundary flags and fixed-membership controls are required when interpreting the gradient. The conditional checkpoint, Phase III N2 epoch-21 checkpoint and frozen normalization were independently hash-verified. The next Line A experiment must reproduce the historical control and compare descriptor variants using the existing 84 Train and 24 Validation tracks, identical exact ten-neighbor loss and historical output projection. Learned weight and recovery gains remain unmeasured.

- [Frozen Line A report](../ocamo-phase-ii-2026-12-02/LINE_A_REPORT.md)
- [Phase III checkpoint evidence](../ocamo-phase-iii-geometric-selection/A_II_VXR_DEC04_STOP_ANALYSIS.md)
- [Static algorithm prototype register](SGR_ALGORITHM_PROTOTYPE_REGISTER.md)
- R2 gradient input evidence `SGR_LINE_A_GRADIENT_INPUT_PILOT_cd2dbf5affc9.json` SHA-256 `cd2dbf5affc901fdef928673847a9456aea57bc974ad1f51dd8fd3161c8e2b6d`
- R2 baseline evidence `SGR_LINE_A_GRADIENT_BASELINE_RECOVERY_3be5a7428740.json` SHA-256 `3be5a74287406dd75d4d3ba6ed24077c36c42fb693c16c7265dbd535ab7976e7`
