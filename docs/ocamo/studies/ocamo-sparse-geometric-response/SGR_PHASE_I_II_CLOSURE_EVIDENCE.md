# SGR Phase I–II closure evidence

## Historical reuse register

| Evidence | State | Reuse and remaining acceptance |
|---|---|---|
| OCaMo Ceiling and Line A Conditional Weighting | PARTIAL | The pinned Phase IV source supplies the original projection and restored observation path. The historical report and descriptor-cost crosswalk require separate acceptance. |
| Line B numerical optimization | PARTIAL | Reuse archived SGDSchaul and Phase IV BOBYQA and Analytical Trust. Confirm the equal-evaluation, sufficient-budget, and original OCaMo protocol coverage separately. |
| F4 Numerical Oracle, primary operating point | ACCEPTED | Reconstructed two-stage Oracle admitted on the frozen 24-track population at δ = 0.01°. The gate preserves auxiliary discrepancies. |
| E1 archive-response branch | ACCEPTED | Reuse archived results. Lawful-pose and global E1 conditions remain separate. |
| E2 lawful selection | ACCEPTED | Reuse the original 24-track, four-pose score and random-control analysis. |
| T2 raw truncation and extension | ACCEPTED | All 24 Validation tracks have static and extension receipts. Qualification under the new 2.5% retention condition, exact threshold sweeps and teacher noninferiority remains open. |
| E3-T core, E3-T strict and Full Oracle online jobs | ACCEPTED | Each queue has 24/24 independent receipts. The pooled hardware-matched estimand uses only matched CPU strata. |
| Legal selector timing | PARTIAL | All 24 timing jobs and 30,720 cells are readable. There are 12,158 verified rank matches, 18,560 cells whose legacy records lack identity fields, and 2 rank mismatches. Identity gaps and complete causal end-to-end timing remain open. |
| T7 and Gate–Weight controls GW0–GW7 | MISSING | The lawful Gate geometry transfer and Oracle-weight, re-optimized-weight and uniform controls remain open. |
| E4 sparse execution | PARTIAL | Reuse the Kaggle pilot. A single local Validation frame passed P0–P2 numerical parity. Fixed-hardware population, temporal, optimizer and P3–P4 evidence remain open. |
| Phase III architecture and budget | MISSING | Candidate topology, capacity, description and training objective remain unfrozen. PRETEST_FREEZE is absent. |

## Frozen numerical semantics

The archived original objective transforms and projects points for each candidate and queries ten exact nearest edge pixels for visible points. The optimizer minimizes the negative weighted sum of Gaussian responses, with denominator `162 = 2 × 9²` in the exponent. Invisible points contribute zero. Aggregation has no divisor based on point count, visible count or weight mass. Raw T2 preserves each selected F4 weight and zeros the others. Weight normalization and restricted re-solving are separately identified controls.

For m points, F4 scales even and odd responses by `m c_scale` and `m a_scale` to form C and A. Each scale is the maximum row mean absolute response with a floor of 10⁻⁸. The primary HiGHS LP maximizes γ subject to `Cw ≥ γ`, `|Aw| ≤ bias_factor × γ`, `0 ≤ w ≤ 4`, and `mean(w) = 1`. Here `bias_factor` denotes exactly `radians(δ) × c_scale / a_scale` in the code. The Clarabel secondary QP minimizes mean squared weights over the same constraints with `γ ≥ γ_LP − 2×10⁻⁶` in scaled units. The primary uses 10⁻⁹ feasibility tolerances. The secondary records solver status, residuals and gap. The reconstructed code requires Solved or AlmostSolved and primal residual at most 2×10⁻⁷ for a candidate weight vector. The formal gate additionally checks bank and archived-output evidence.

T2 ranks the product of archived weight and the Euclidean norm of the stacked scaled odd/even responses. The online loader uses the archived 0.01°, 0.1° and 0.5° central probe pairs at 13 directions each. Existing archived T2 recovery evidence uses the five-fresh-output confirmation rule. This review reports the requested 1° threshold and keeps the 0.5° historical results as their original evidence.

## Oracle concentration and paired recovery

Across 960 frames, raw T2 Top 1% recovers mean 40.64% of weighted response mass. Top 5% recovers mean 98.44%, with median 100%, lower decile 93.66%, and minimum 76.28%. The mean relative net-response error at 5% is 2.03%. Top 10% captures the recorded weighted response on all 960 frames to the displayed precision. These figures are macro means and empirical percentiles. Exact p95/p99/p99.9 feature thresholds require cumulative per-feature scores rather than coarse retention bins.

There are 1,296 matched-condition online comparisons, of which 1,116 share the same recorded CPU model. Within the 21 matched Intel Xeon BOBYQA pairs at 23.165933 ms in kernel-ready timing, Full Oracle recovers 15/21 at 1° and T2 5% recovers 21/21. The trajectory mean confirmation time including censored failures is 10.08 s versus 6.24 s. The four-scene equal-weight paired effect is +28.3 percentage points, with a descriptive clustered bootstrap interval of +20.0 to +36.7 points. At the 2% frame budget the same 21 pairs recover 2/21 and 4/21. The comparison covers privileged recovery on Validation under the archived time budget. Equal-evaluation and legal deployment claims require their own acceptance.

## Selector timing and sparse Loss pilot

The full timing audit shows why the CPU model matters. At the Original pose, 0.5° selector p50/p95 is 26.70/34.85 ms over 880 Intel rows and 16.70/19.92 ms over 80 AMD rows. Dual-probe p50/p95 is 41.40/55.90 ms on Intel and 25.98/31.67 ms on AMD. Current Loss, nearest edge and Gradient norm have Intel p50 values of 11.20, 11.38 and 14.56 ms. Separate the estimate of selection cost from whole-pipeline geometry and deadline acceptance.

On one real 4,013-point Validation frame, a single-thread host-local profiling pilot compared dense zero weights (P0), compaction after projection (P1), and compaction before rotation/projection (P2) on the same 80 candidate angles and shared exact tree. It checked retained visibility identity, per-feature Gaussian contributions and scalar Loss at six retention rates using FP64 rtol 10⁻⁸ and atol 10⁻¹⁰. At 10%, median total times were 0.682, 0.469 and 0.430 ms respectively. Median exact query times were 0.588, 0.391 and 0.381 ms. The tree was built once, separately from the query timer. This instrumented host-local pilot neither decomposes the historical Kaggle timing residual nor establishes deployment p95.

The original Kaggle E4 negative result remains valid. A 90% point cut produced 23.58–31.09% lower single Loss median costs across the pilot cells. Fixed-slot BOBYQA's estimated 16.065-evaluation break-even requires 27.082 ms versus the 23.165933 ms slot. Whole-pipeline runtime, including mandatory descriptor and prediction costs, remains the acceptance quantity.

## Phase III decision status

**Evidence collection continues. Formal model training and Historical Test remain gated.** Retain raw F4 T2 5% and 10% as privileged comparison points, original OCaMo as a deployment reference, and cheaper physical selectors for causal T7. The worst 5% frames, hardware-dependent selector costs and missing legal Gate geometry make a frozen ratio, model topology, or budget premature. In particular, recover the frozen T7/GW geometry matrix, verify P2 on reference hardware and under the full optimizer, and test the primary 23.165933 and 50 ms budget points before architecture acceptance.

## R2 evidence

All objects reside under `s3://ocamo-research/projects/ocamo/sparse-geometric-response/`. Verify SHA-256 from the closure index before following nested evidence.

- `SGR_F4_FORMAL_GATE_2b3ee92f01e4.json`
- `SGR_CLOSURE_ORACLE_REUSE_7b46dc219361.json`
- `SGR_CLOSURE_MATCHED_REDUCTION_9cf6ba4e40ec.json`
- `SGR_CLOSURE_TIMING_AUDIT_e0f192c02072.json`
- `SGR_SPARSE_PROFILER_PILOT_591b94bafe44.json`
