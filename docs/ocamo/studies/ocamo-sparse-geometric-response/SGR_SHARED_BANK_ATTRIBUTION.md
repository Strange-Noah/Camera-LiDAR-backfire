# SGR Validation shared-Bank attribution

These paired comparisons use the same 120 finite shared Banks with the original 0.5° near region. The strict comparison uses the original common physical Loss tolerance. A near/far gap is the minimum far Loss minus the minimum near Loss. Controls preserve the full-population Oracle and all frozen selector and retention conditions.

| Condition | Chosen near | Strict near | Full far → strict near | Full near → strict far | Near/far ambiguous | Weighted local response mass retained | Held-out correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Oracle | 109 | 109 | 0 | 0 | 0 | 100% | 97.12% |
| T2 5% | 118 | 118 | 9 | 0 | 0 | 100.00% (rounded median) | 96.21% |
| T2 10% | 115 | 115 | 6 | 0 | 0 | 100.00% (rounded median) | 97.12% |
| T2 20% | 113 | 113 | 4 | 0 | 0 | 100.00% (rounded median) | 97.12% |
| T2 50% | 112 | 112 | 3 | 0 | 0 | 100.00% (rounded median) | 97.12% |
| T4 1% | 117 | 117 | 9 | 1 | 0 | 28.66% | 81.83% |
| T5 1% | 120 | 120 | 11 | 0 | 0 | 15.67% | 87.72% |

T2 10% to 20% changes the strict result on Validation ordinal/frame 008/39 and 016/29. The 20% to 50% change occurs on 004/39. The 50% to full changes occur on 008/19, 010/29 and 019/19. Each additional retained block moves these cases from strictly near to strictly far. Across the 120 Banks, each of 10%, 20% and 50% has 11 gaps materially different from the full objective under the diagnostic roundoff threshold. Median gap changes are near zero. The changes are concentrated in the tail, consistent with the similar local response summaries. Near/far ties do not account for these flips.

T4 and T5 alter all 120 gaps above the diagnostic roundoff threshold. Their median gap changes versus full are −96.89 and −143.46 in the archived Loss units. Their improvements in finite-Bank hit count therefore coexist with lower median near/far margin and weaker local restoration. Neither 1% condition has a positive lower-bound certificate from the deletion bound. This bound is sufficient, so the absence of certification does not negate the observed finite-Bank wins.

The full-versus-truncated difference is attributable to the aggregate deleted weighted loss on identical candidate sets. The static records alone cannot isolate exactly zero construction-response features from weak but nonzero features. A separate paired reevaluation uses the existing feature-by-candidate Loss, freezes both anchor pairs, and breaks the deleted contrast into exactly zero construction-response and nonzero-response weighted terms. Zero construction response refers to the frozen GT-local probes. Such a feature can remain visible or change Loss at a remote rotation. T4 uses privileged Oracle weights. T5 also conditions on Loss at the reference pose. This Validation result does not establish deployability or justify choosing new primary metrics.

The earlier first-trajectory T2 1% exact-subset rerun has 39/40 accepted weight vectors and one LP status 4 unresolved outcome. It is kept distinct from certified T1 infeasibility. All Validation comparisons remain development evidence and Historical Test stays locked.

## Independent extension and cumulative checks

Across the 120 SGR independent extensions, strict near preference at 0.5° drops from 118 to 116 for T2 5%, and from 115 to 114 for T2 10%. On a common physical Bank within each of the 24 trajectories, the 40-frame cumulative winners are within 0.5° in 24/24 trajectories for the full Oracle and both T2 ratios. At that prefix, pooled held-out correctness is 3,066/3,072 for T2 5% and 3,071/3,072 for both T2 10% and the full Oracle. Cumulative finite-Bank agreement does not establish online or strict resource-budget equivalence.

[Population aggregation](SGR_PREFIX_EXTENSION_OVERVIEW.json) preserves denominator and receipt identities.

## T4/T5 on the archived Phase IV extension

- T4 1% has 5/5 strict near outcomes on the five original Validation 000 extension Banks. The weighted deleted zero-response contribution ranges from 0 to 0 on its matched near/far anchors.
- T5 1% has 5/5 strict near outcomes on the five original Validation 000 extension Banks. The weighted deleted zero-response contribution ranges from 0 to 0 on its matched near/far anchors.

Detailed R2 audit at `s3://ocamo-research/projects/ocamo/sparse-geometric-response/SGR_DELETION_PHASE_IV_EXTENSION_READBACK_2d73cf253e3a.json`, SHA-256 `2d73cf253e3a70e7725a46c45076199074c79a194a722f21dc73a0fed8c76b36`. The full Validation feature-level decomposition continues through its verified queue.
