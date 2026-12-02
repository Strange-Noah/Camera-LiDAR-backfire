# Phase II · Line B final CPU3M closure

The independent replay Test has 2,592 accepted cells (108 tracks, 18 scenes, six arms, four resource ratios). The offline Curve A/B/C/G re-score has 108 accepted tracks and 96 reported arm × resource × prefix groups. The frozen 50% B12 study has 972 new and 540 reused unique accepted cells. All timed comparisons in this report use CPU3M with one pinned thread per replay. CPU5C retained its own repair evidence and timing scope. The sealed Line A Test did not feed B selection.

## Mechanisms at the 50% physical slot

Stable recovery required five consecutive fresh outputs at or below 0.5° SO(3). Resource use alone increased the Oracle-Loss Schaul recovery count from 38 to 84 of 108. Replacing current-frame Schaul with current-frame BOBYQA increased it to 107 and shortened the restricted mean by 7.51 s. Adding Grid returned 105, with a scene-paired recovery delta of −1.85 percentage points (95% CI −5.56 to +1.85). The Validation-selected Grid combination remains in the locked Test reports. The current-frame local method had the strongest recovery count in this 50% comparison.

Using the cumulative target in BOBYQA lowered final median error from 0.00517° to 0.00223°, while stable recoveries fell from 107 to 86 and restricted mean recovery increased from 3.98 s to 6.67 s. Objective frame evaluations rose from 190,194 to 895,925. CPU work rose from 14.8% to 88.5% of aggregate available slot seconds. The online cost and the later geometric outcome matter independently.

| Prefix 40 arm | Curve A median | Curve B median | Curve C median | Curve G median |
|---|---:|---:|---:|---:|
| Current Schaul fixed | 2.326105 | 2.896e-16 | 2.326105 | 843.213293 |
| Current Schaul adaptive | 0.007433 | 2.896e-16 | 0.007433 | 0.063873 |
| Current BOBYQA | 0.004949 | 2.896e-16 | 0.005169 | 0.038109 |
| Current BOBYQA + Grid | 0.005014 | 2.896e-16 | 0.005632 | 0.041952 |
| Prefix BOBYQA | 0.002203 | 2.896e-16 | 0.002234 | 0.003300 |
| Prefix Schaul adaptive | 0.965685 | 2.896e-16 | 0.965685 | 388.259043 |

Curve A is the SO(3) distance from the emitted estimate to the best finite-bank rotation. Curve B is the distance from that best rotation to ground truth. Curve C is the distance from the emitted estimate to ground truth. Curve G is the emitted estimate's freshly scored cumulative loss minus the best bank loss. A–C use degrees. The lower late prefix BOBYQA loss gap is consistent with better sustained-geometry solutions under the offline finite reference. It coexists with online recovery delay. At the median the privileged finite-bank solution and ground truth coincide to numerical precision. The finite reference includes offline Oracle probes and inherits their sampling limits.

## B12 at 50% physical slots

| Test condition | Stable / 108 | Restricted mean s | Median worker CPU s |
|---|---:|---:|---:|
| Fixed original-style Oracle control | 38 | 16.794 | 0.247 |
| Fixed original-style + RAEE | 38 | 16.796 | 0.361 |
| Resource-adaptive Schaul | 84 | 11.494 | 5.840 |
| B2 combination | 105 | 4.387 | 2.913 |
| B2 combination + RAEE | 104 | 5.255 | 5.685 |
| Bound control | 106 | 5.205 | 3.002 |
| Integrated adaptive bound policy | 101 | 6.011 | 3.044 |

RAEE added preparation cost to the fixed control without gaining recoveries. Forced RAEE with the B2 combination incurred 83,010 exact fallbacks and nearly doubled median worker CPU. The integrated policy reverted to original evaluation and retained no positive joint acceleration on this hardware at the approved share. Preserve the negative result and the exact fallback implementation.

In paired Test comparisons, forced RAEE adds 0.869 s to restricted recovery time versus B2 alone (95% scene-bootstrap CI 0.177–1.608 s). Integrated adaptive evaluation adds 0.806 s versus the bound-only control (95% CI 0.273–1.351 s).

The provider independently confirmed the Pod EXITED at 16:28 Beijing, 2 December 2026. The actual instance total was USD 1.9167303. Original volume recovery starts at `efficiency-v11/ocamo-phase-ii-recovery-b-1796138561/`. The protected input identifiers remain on that volume.

[Matched B2 Test and curves](B2_TEST_REPORT.md) · [Curve A/B/C/G aggregates](B2_TEST_ABCG.json) · [B12 results](B12_50_PERCENT_RESULTS.json) · [Final controller coverage](B_FINAL_QUEUE_STATUS.json) · [Original phase recovery](../RECOVERY.md)

[All per-track Curve A/B/C/G records](b2-abcg-by-track.jsonl.gz) · [All B12 replay traces](b12-by-track.jsonl.gz) · [Scene-paired B12 effects](B12_PAIRED_STATISTICS.json) · [Original receipt hashes](B_RAW_RECEIPT.json).

[50% Curve A/B/C/G figure](B2_TEST_ABCG_50.png) · [50% B12 figure](B12_TEST_50.png).
