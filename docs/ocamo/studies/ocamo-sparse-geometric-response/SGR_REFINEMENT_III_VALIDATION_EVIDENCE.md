# SGR Refinement III Validation evidence

Four frozen Validation scenes provide the static observation, 32 frames and 20 candidate poses per frame. The online Extreme Sparsity and incremental-field cohorts are in progress. Historical Test remains locked.

## Weighted OCaMo acceleration map

The exact objective is the negative weighted sum of ten Gaussian edge responses. It evaluates candidate-specific visibility. Let N be raw points, S the selected support size, V the actual visible query count, E the image edge count and K the optimizer evaluations. Build the edge tree once per frame. Per candidate, rotate and project N or S points, apply visibility, query V points for ten edges, aggregate 10V kernels, then update the optimizer. Tree searches depend on spatial layout and effective visibility as well as index size. Building a feature selector, weight model or field is a separate cost. The tested field path shifts repeated query work into grid construction, then adds a current-frame exact verification cost.

| Raw T2 retained | Visible queries versus full | Median weighted response retained | Exact p50 ms | Three-state p50 ms | Fused p50 ms |
|---|---:|---:|---:|---:|---:|
| 2.5% | 18.7% | 68.3% | 0.540 | 0.522 | 0.522 |
| 1.25% | 9.2% | 40.2% | 0.344 | 0.324 | 0.329 |
| 1% | 7.3% | 33.7% | 0.303 | 0.282 | 0.288 |
| 0.625% | 4.5% | 23.0% | 0.236 | 0.219 | 0.226 |

Every tested three-state and fused candidate matched the exact visible point set and FP64 Loss. The three-state proof classifies a conservative ball centered at the initial pose, using the bound `2 norm(point) sin(radius/2)` against each frustum plane plus a roundoff margin. The tested candidate radius bounds the certified region. At 0.625%, all retained points escaped the always-invisible class on these frames. Its 0.017 ms median per-evaluation gain precedes the 0.128 ms median envelope construction. At 12 evaluations, the result leaves little margin for integration cost. Selection ordering, variable online search bounds and fixed-reference deadline acceptance remain open.

## Recovery and temporal response

The first accepted online extreme-sparsity trajectory confirmed 1° recovery using 1.25% at both slots, in 9.92 s at 23.165933 ms and 9.45 s at 50 ms. The 0.625% case confirmed once at 50 ms, then exceeded 1° on ten subsequent fresh outputs and finished at 3.79°. The 1% case did not confirm on that trajectory. This is a privileged pilot. Existing 5% and 10% results retain their own independently accepted cohort, and the full-refinement comparison remains open.

The older response field at age one retained the exact winner in its top four on 4/4 tracks. At ages four and eight it retained 2/4, versus 1/4 after median-edge translation alignment. Cold construction ranged from 71.4 to 87.5 ms on the prepared-input runs. The first incremental-field receipt shows that correcting up to 1,024 lazy grid nodes still missed the winner at age four, including exact re-scoring of the shortlist. Age-one candidate-screening plus verification cost was 9.1–12.3 ms across old, seeded and lazy variants on that track, compared with approximately 35.0 ms for k=3 plus verification. Those costs exclude the shared projection stage and the cold field build. Long-run build amortization and the probability of an unsafe shortlist remain separate acceptance gates.

## Line A gradient handoff

Re-verified the 84/24 split and one genuine Train Oracle row with 4,571 aligned features and weight sum 4,571. The new causal descriptor takes only current points, current pose, camera intrinsics and the current edge tree. It passed weight-independence, visibility and stable-neighbor finite-difference tests. G0/G2 paired training and measured gradient learning benefit are pending.

## Recovery

- [Online queue and rebound acceptance](SGR_KAGGLE_RECOVERY_AND_ACCEPTANCE.md)
- [Prior Line A input checks](LINE_A_GRADIENT_INPUT_VALIDATION.md)

Authenticate under `s3://ocamo-research/projects/ocamo/sparse-geometric-response/`.

| Evidence | R2 JSON suffix | SHA-256 |
|---|---|---|
| Static refinement | `SGR_REFINEMENT_STATIC_REDUCTION_3ecff30048b0.json` | `3ecff30048b067e73ee246876c77f86a8512ccc48e70f8ca66b31bc687585ae3` |
| First online ES | `SGR_REFINEMENT_ES_REDUCTION_deb475fd6381.json` | `deb475fd6381e5939164f623714a1c18b0c3ead2aed7ad710268bce041a9252f` |
| First incremental field | `SGR_REFINEMENT_TEMPORAL_REDUCTION_bf1a6eed73ff.json` | `bf1a6eed73ffa2ba85713ee826ca100ef5677f2bec123b61e1414594ec71e780` |
| Gradient descriptor | `SGR_REFINEMENT_G_CAUSAL_DESCRIPTOR_SOURCE_6170941d1dc5.json` | `6170941d1dc51dc7552521716daf7ab12d966037372fca460d8da3cd907c0602` |
