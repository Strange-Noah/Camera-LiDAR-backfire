# E3-T — First independent Validation readback

Scope: 40 physical frames and five frozen shared Banks per trajectory. This is development evidence. Historical Test remains locked. No selector or retention threshold was frozen from these two trajectories.

## Validation trajectory 000

Raw archive weights retained on the selected features. Response recall is the median across frames of the retained additive response mass divided by the full additive mass. The weighted and unweighted measures use `w_i‖q_i‖` and `‖q_i‖`, respectively. Held-out correctness pools 5,120 signed probes under the fixed physical tolerance. Local margin is the median of the 40 framewise minima on construction probes, in per-full-feature units. Bank hits count best candidates with SO(3) error at most 0.5°.

| Selector | Features | Weighted recall | Unweighted recall | Held-out correct | Median minimum margin | Bank hits | Median bank error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | 1% | 15.28% | 19.55% | 69.88% | −23,021 | 4/5 | 0.250° |
| T1 | 5% | 63.42% | 67.75% | 82.07% | −18,675 | 5/5 | 0.050° |
| T1 | 10% | 97.55% | 96.74% | 92.79% | −1,536 | 5/5 | 0.010° |
| T1 | 20% | 100.00% | 100.00% | 95.04% | −559 | 5/5 | 0.005° |
| T1 | 50% | 100.00% | 100.00% | 95.04% | −559 | 5/5 | 0.005° |
| T2 | 1% | 29.74% | 15.01% | 75.23% | −24,233 | 5/5 | 0.148° |
| T2 | 5% | 93.82% | 47.12% | 91.84% | −2,707 | 5/5 | 0.010° |
| T2 | 10% | 100.00% | 79.18% | 95.04% | −559 | 5/5 | 0.005° |
| T2 | 20% | 100.00% | 100.00% | 95.04% | −559 | 5/5 | 0.005° |
| T2 | 50% | 100.00% | 100.00% | 95.04% | −559 | 5/5 | 0.005° |

The full Oracle achieves 95.04% held-out correctness. At 1%, T2 retains more Oracle-weighted response and hits one more shared Bank while its median minimum local margin is more negative. These metrics measure separate properties. Values rounded to 100.00% describe a median and do not assert equality of every frame or aggregate response vector.

## Direct comparison with the re-solved native F4 Oracle

Trajectory 001 is the first independently available exact-subset comparison for T1. The raw truncated and re-solved variants use the same feature identities and five shared Banks. Trajectory 000 has no matched native F4 receipt. For T2, an existing re-solved model is reused only on frames where the ordered feature-set hash exactly matches T1.

| Retention | T1 raw Bank hits | Native F4 Bank hits | Median SO(3) error, raw | Median SO(3) error, F4 |
| ---: | ---: | ---: | ---: | ---: |
| 1% | 1/5 | 0 feasible / 5 | 1.65817° | undefined |
| 5% | 5/5 | 5/5 | 0.010° | 0.005° |
| 10% | 5/5 | 5/5 | 0.005° | 0.005° |
| 20% | 5/5 | 5/5 | 0.005° | 0.005° |
| 50% | 5/5 | 5/5 | 0.005° | 0.000° |

At 1% there is no accepted same-subset native F4 weight vector on these five Bank frames. Best candidates from the relaxed LP/QP variants are separate controls. For T2, the exact subset comparison is available on 2/5 Bank frames at 10% (29 and 39) and on 4/5 frames at 20% and 50% (0, 19, 29 and 39). Raw T2 and re-solved F4 hit all of those matched Banks in each case. At 1% and 5%, none of the feature sets match. New solves on the unmatched T2 subsets, population-level paired statistics, and online deployment performance remain pending.

## Numerical conventions

Positive scalar multiplication preserves exact signs and candidate ordering. Under fixed physical tolerance, it can change the number of unresolved probes. The scale-equivalent diagnostic multiplies the raw signed-response tolerance by the positive weight factor. Capped-simplex projection gets a fixed physical check because projection can change weight ratios. Archived first-trajectory measures are preserved.

Weight-domain reports record the sum residual and bound violations independently for the full target mass N and subset target mass M. Satisfying one sum constraint does not certify the other or the F4 bias and geometry constraints.

[Machine-readable data](E3_T_VALIDATION_FIRST_RESULTS.json) includes exact fractions, errors, and identities of the verified raw R2 objects. Direct matched Bank data are indexed in the R2 continuation.


## Construction response under accumulation

[Construction prefix results](E3_T_CUMULATIVE_CONSTRUCTION.json) retain the first two trajectories, the full Oracle, T1/T2, five retention ratios and four truncation weight treatments. The reducer recovers the original summed loss response before averaging over observations 1, 5, 10, 20 and 40. This preserves the original cross-frame mass convention. The signed construction trajectories do not establish cumulative held-out accuracy, best cumulative Bank candidates or online recovery.
