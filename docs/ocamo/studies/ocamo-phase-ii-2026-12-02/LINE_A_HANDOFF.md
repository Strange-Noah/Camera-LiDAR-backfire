# Line A · Phase II v1.0

The pinned checkout supplies the original M2 predictor, projection and G0 components. The linked archive supplies aligned feature identities, response coefficients and Oracle row 6. Construction uses A directions at 0.01°, 0.1° and 0.5°. Held-out B probes are excluded from checkpoint selection.

| Stage | Candidate coverage | Verification |
|---|---|---|
| A0 | Multi-start G0 descent, HiGHS margin LP, sparse response-frontier QP by frame and prefix | Synthetic solutions pass. Full-scale LP/QP time and memory remain unmeasured |
| A1 | Original G0, response distillation, hard and soft margin, and per-window constrained distillation | Projection, gradient, response equivalence, margin and feasibility tests pass |
| A2 | Signed image moments and derivatives, full projective rotation Hessian, visibility and neighbor stability, fixed descriptor Ridge and permutation diagnostic | Hessian and input rejection tests pass. Matched fixed and dynamic Ridge controls use the original causal tracker anchor. Visibility shifts are reported. Real diagnostic execution remains pending |
| A3 | Factorial and module plan, matched network dimension control, repeated seeds, deterministic epoch restoration | Synthetic restart and immutable-identity tests pass. Real training and Validation selection remain unrun |
| A4/A5 | Seven temporal schedules, history at unchanged rotation with 5-frame, 10-frame or EMA aggregation, gated A5 CLI | Schedule coverage and causal prior-state tests pass. Real A4 and A5 traces remain unrun |
| Evaluation | Held-out responses, common finite bank, causal seven-query tracker, scene-paired bootstrap | Synthetic zero-response and bootstrap tests pass. End-to-end evaluation remains unrun |

The CLI streams feature arrays one track at a time. The real workload may reread the archive each epoch. Measure throughput and peak RAM during the pilot. A0 records numerical iterations and construction/held-out geometry. The common empirical bank is re-evaluated for A0-G outputs, Validation checkpoint tie-breaks, and final evaluation. Historical bank candidates are converted from GT-centered to native correction coordinates before scoring. Current selection uses signed fraction, lower-tail margin, curvature strength and direction spread. A3 also records the historical G0 patience-5 stopping point. New loss scale calibration is optional and is not applied. C records per-window violations.

On an explicitly approved cloud runtime, the candidate entry points are:

    python -m phase_ii.line_a.cloud A1 --output "$OUTPUT/a1-synthetic.json"
    python -m phase_ii.line_a.cloud A0 --execute --pilot --checkout "$FROZEN_CHECKOUT" --output "$OUTPUT/a0-pilot.json"
    python -m phase_ii.line_a.cloud A3 --execute --pilot --loss R --descriptor Xnew --checkout "$FROZEN_CHECKOUT" --output "$OUTPUT/a3-pilot.json"

The A0 pilot covers one frame for M/C. The A3 pilot uses one Train track, one Validation track and one epoch. Formal jobs use 30 matched epochs. A5 requires an accepted Validation-only A4 receipt. The final evaluation command requires a frozen Validation selection receipt for Test. It checks the baseline commit, checkpoint and population hashes, history mode, edge radius and v1 checkpoint member. The Test population never enters training selection.

Fourteen Line A tests passed with Python 3.13, NumPy 2.3.3, SciPy 1.16.3 and PyTorch 2.13.0. A retained real Train frame passed frozen response, LP and QP checks. **Full-track REAL-SMOKE and DEPLOYMENT remain NOT-RUN.** The candidate is unpublished. M temperature, C μ and formal model/schedule choices still depend on the declared development evaluation.

[One-frame acceptance](records/REAL_FRAME_SMOKE.json) · [70-iteration boundary receipt](records/REAL_FRAME_SMOKE_70_ITERATIONS.json) · [Conditional v1 report](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/ocamo/studies/conditional-ocamo-training-2026-11-27/REPORT.md) · [Post-training diagnosis](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/ocamo/studies/conditional-ocamo-post-training-diagnosis-2026-11-27/REPORT.md) · [Numerical Oracle](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/ocamo/studies/conditional-ocamo-constraint-oracle-2026-11-26/REPORT.md)
