# Matched F4 parity on Validation trajectory 0

All 200 primary solves match the historical scaled tolerance; all 200 secondary solves report Solved. At the prescribed 0.01° operating point, the maximum absolute primary gamma difference across 40 frames is 9.09e-13 loss/rad², the largest mean squared weight objective difference is 1.27e-12, and the maximum elementwise weight difference is 4.83e-10. On the five matching banks, the largest candidate loss difference is 5.84e-9. Both historical coefficient scales agree on all 40 frames at this tolerance. Zero bias has a larger maximum weight difference, 3.30e-5, with a 1.40e-9 maximum difference in the secondary objective.

Status: RECONSTRUCTED_F4_NUMERICAL_ORACLE for one Validation trajectory. Historical worker identity remains unverified. The remaining 23 Validation trajectories and engineering gates are pending. Historical Test remains locked.

Across the same 40 frames, median Top 10% GT response mass captured by current Loss, gradient and Hessian ranking is 77.78%, 77.76% and 77.88%. The GT response reference is 96.74% and random seed 20261130 captures 9.29%. These figures describe one Validation trajectory and do not freeze a selector.

[R2 continuation](s3://ocamo-research/projects/ocamo/sparse-geometric-response/SGR_CONTINUATION_1739fce03b95.json) · SHA-256 `1739fce03b95dd705b4e5dda3cd4b7fd93be79c9eaecc446a9fe6743315b4edd`
