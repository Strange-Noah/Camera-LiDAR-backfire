# Conditional OCaMo second weighting audit

The frozen implementation passed the targeted association, loss and projection checks. The numerical Oracle was a strong feasible solution on both development trajectories. Sixteen projected steps from Uniform or M2-G did not recover Oracle-quality geometry. The frozen objective permits feature weight to move into effectively inactive responses. Response supervision addresses weight non-uniqueness directly, while the restoring-margin loss provides a stronger explicit defense against flattening on these two trajectories.

## Implementation evidence

- Reused the frozen descriptor preprocessing, M2-G checkpoint, construction radii, normalization, coefficients and chronological split. Inspected the loader's perturbation and feature-ID checks, training-only preprocessing, missingness handling, scoped precision and AdamW checkpoint selection. The previous independent selection and nine best/latest checkpoints are preserved.
- On two deterministically ordered development trajectories from distinct scenes, all 80 Uniform and Oracle frame response vectors reconstructed within the fixed test tolerance of 2 × 10⁻¹² plus NumPy's default relative tolerance. Packets used unique per-observation feature IDs and a single matched perturbation. Repeated physical samples across perturbations retain separate descriptors. Scene membership defines the split.
- Independently checked the projected score gradient in float64, the directional margin identity and positive and negative perturbation signs. The active-set backward pass gives zero gradient on the stable all-clamped example [4, 0, 0, 0]. Direct projection can leave that plateau when offered the feasible direction [−1, 1, 0, 0]. This demonstrates a mechanism, without estimating its prevalence during training.
- M2-G frame-context ablation changed within-frame raw scores with SD 0.3684 and projected weights with RMS 0.1179. A constant score shift passed the float64 invariance check. Thus the observed context effect survives projection.
- Cumulative normalized coefficients use the sum of signed per-feature responses over the chronological prefix divided by its total feature count before evaluating nonlinear terms. The archive associates the same points across the construction and held-out radii. No implementation defect warranting a historical correction was identified in these checks.

## Feasible counterexamples and bounded direct search

The 36 searches span two complete 40-observation CAM_BACK development tracks, six losses and three initializations. Each uses at most 16 projected steps with backtracking. Geometry below uses jointly held-out probes on the full prefix, with per-feature curvature in loss/rad². The exact iterations, ending step sizes, matched frame-level outcomes and all nine controls per track are in [line-a.json](line-a.json).

| Track | Uniform frozen loss → after direct search | Held-out wrong descent after search | Mean weakest curvature after search | Oracle frozen loss and wrong descent |
|---|---:|---:|---:|---:|
| 16be583c | +0.13040 → −0.00801 | 43.75% | −17.78 | −0.20733, 0% |
| 30a1a4cc | −0.01674 → −0.02972 | 28.13% | +169.63 | −0.18348, 0% |

Pure construction-null allocation reached frozen loss zero on both tracks. This beat first-track Uniform while providing no restoring strength on construction probes. Held-out wrong descent remained 19.53% and 18.75%, illustrating the difference between a null construction response and a null response throughout the rotation domain. Weak-response allocation retained 60.94% and 61.72% held-out wrong descent. Mixing Oracle and null weights halfway approximately halved the Oracle's weakest held-out curvature while preserving its zero wrong-descent rate on these two tracks. Bias concentration scored much worse than Oracle under the frozen loss. Axis concentration had positive mean weakest sampled curvature (+1,775.61 and +1,383.86), with 14.84% and 16.41% wrong signed probes despite that curvature.

Redistributing eight L1 units of weight within construction-null features preserved Oracle construction loss exactly on both trajectories, as well as the summary geometry here. The scalar target is non-unique even before considering the predictor. These counterexamples demonstrate feasible weaknesses while leaving global optimality open.

## Fitting and information

Each complete 1-, 5- and 40-frame slice used the same 25-step diagnostic fitting budget per combination. All 18 curves, top-1% sensitivity errors and cap/zero fractions are in [capacity-identifiability.json](capacity-identifiability.json).

| 40-frame design | MAE when fitting weights | Normalized response error when fitting responses |
|---|---:|---:|
| Original M2 | 0.29673 | 0.07612 |
| Higher-capacity pointwise diagnostic | 0.28861 | 0.07176 |
| Privileged feature-ID parameters | 0.08358 | 0.00583 |

M2 weight fitting yielded 0.21839 in the same response error, with high-sensitive-feature MAE 2.12214. Fitting responses reduced that response error despite increasing ordinary weight MAE to 0.64540. The feature-ID control reached 0.59770 high-sensitive MAE with weight supervision. The wider predictor changes topology as well as capacity. These bounded fits separate an attainable response in weight space from the performance of the tested physical predictors. They leave optimization, representation and input limits open.

The scene-disjoint ridge diagnostic used 2,048 sampled feature occurrences each from four training and four validation scenes. It used matched training and validation permutations and zero Test observations. Weight MAE was 0.30200 with genuine descriptors, 0.34745 with the training mean, 0.35940 after frame permutation and 0.31219 after within-visibility/range permutation. Detectable-versus-weak classification moved from 13.38% for the mean predictor to 52.83% with genuine descriptors and 51.37% with the grouped permutation under the frozen training threshold. Magnitude RMSE was essentially unchanged (62.61 versus 62.65). Signed bias RMSE was 4.0690 versus 4.0686. Signed curvature RMSE was 88.5239 versus 88.5242 and coefficient-direction cosine was 0.0099 versus 0.0021. The 240 high-sensitivity occurrences retained large signed errors. Aggregate signed-response RMSE shifted by about 0.003 with genuine descriptors and by a similar amount with the grouped permutation.

The descriptors carry pre-update visibility, image coordinates, unsigned edge distances, absolute edge-axis orientation and LiDAR neighborhood geometry. They omit an explicit pre-update rotational pixel Jacobian, signed image-plane matching direction and their coupling in a shared image coordinate basis. The diagnostics support coarse response or weighting distinctions. They do not establish that the raw sensors lack signed geometric information.

## Candidate loss decision

Oracle response supervision compares normalized odd and even responses and gives exactly the same target loss to construction-equivalent weights. It penalized the tested null allocation (0.07722 and 0.06457) and attenuation (0.01930 and 0.01614) while the Oracle scored zero. A finite probe bank can still alias different off-bank responses. This objective also inherits the teacher's local target and coverage limitations.

The margin identity is m = c − 2|a|/r = 2 min(D⁺,D⁻)/r². The negative-only margin leaves flat directions cheap, mean rewards admit directional concentration, and the lower tail makes weak directions matter more. The strength-floor version assigns a positive penalty to a flat construction response. The two feasible normalized floors were 0.02137 and 0.04000, each at most 25% of its own development Oracle's observed minimum mean margin across evaluated frames and prefixes. That calculation establishes feasibility on these tracks. It does not set a population-wide floor. The finite-bias penalty remains at all radii. Strict strength terms apply only above twice its tolerance.

From Uniform, tail+floor reached 35.94% and 22.66% held-out wrong descent, versus 43.75% and 28.13% under direct optimization of the frozen loss. On the second track its exact weakest curvature was +131.38 versus +169.63 under the frozen loss. The diagnostics support a trade-off between signed reliability and curvature strength. They do not establish that the tested loss eliminates flattening or improves an online tracker.

**Recommendation.** Use the frozen δ=0.01° Oracle response loss as the primary target in a future predeclared comparison with the existing M2 architecture, frozen splits, and a matched frozen-loss control. Use tail+floor as a development-only geometric comparator until a common feasible scale is demonstrated. Select using held-out signed margins, weakest-direction strength and online SO(3) behavior alongside aggregate response loss. Run no second formal training round under this audit.

Reproduction uses the frozen training model, normalizers and data view with the original 8,840-packet archive. Run `python -B audit.py` followed by `python -B capacity.py` from this directory after restoring those inputs. This audit ran locally on existing CPU data and incurred no additional cloud compute charges.

- [Published original OCaMo baseline](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/85f489a840a65bacbbe139b9781fc062faac58e0/docs/ocamo/FULL_METHOD_RESULTS.md)
- [Official OCaMo source](https://github.com/moravecj/OCaMo/blob/1ac55de3c0eabb02f155cd44f7481117536c9526/python/inference/ocamo_drift_tracking.py)
