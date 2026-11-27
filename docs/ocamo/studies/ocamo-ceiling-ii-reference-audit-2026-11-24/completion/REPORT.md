# Final OCaMo Ceiling Study

**Complete for the requested 40-observation population.** The completion tranche added all 1,125 missing searches, yielding 1,296 nuScenes cases across the frozen 36 scenes, six cameras and six perturbation conditions. All six previous CARLA-static condition/prefix packets are retained. The completed frame audit was reused. Its 52,056 nuScenes frame observations and all previous numerical reference versions were preserved.

## Full-population near-GT results at 40 observations

Repeated fine descent requires one signed physical axis to lower the original cumulative loss at both 0.005° and 0.01° from GT. Material displacement requires the constrained Powell solve initialized exactly at GT to produce a pose over 0.25° away and to lower loss by more than 0.01% of the GT loss scale. A weak axis varies by less than 1% of the GT loss scale over the −0.25°, 0° and +0.25° stencil. These mechanisms can occur together. The test measures finite signed changes in a nonsmooth projection objective.

| Cohort | Repeated fine descent | Material displacement from GT start | At least one weak axis |
|---|---:|---:|---:|
| Frozen 36 scenes | 1,296/1,296 (100.0%) | 1,182/1,296 (91.2%) | 1,236/1,296 (95.4%) |
| Independent 18 scenes | 648/648 (100.0%) | 576/648 (88.9%) | 618/648 (95.4%) |

Across all signed tests, 2,142/3,888 axes met the weak-range criterion. 0 cases had a 0.10° decrease without the repeated finer decrease. 0 met the strict near-GT basin screen while also having a competing lower-loss off-GT candidate. The screen demands no measured signed decrease at the fine scales. It does not exclude a slightly displaced basin near GT. 155 cases had a directly evaluated near-GT candidate materially better than the original Ceiling II reference. There were 0 GT poses and 0 GT-start local solutions outside their native boxes. Feasibility is recorded so the GT-centered diagnostic remains distinct from a feasible reference update.

| Camera | Repeated fine descent | Material displacement | At least one weak axis |
|---|---:|---:|---:|
| CAM_FRONT | 216/216 (100.0%) | 204/216 (94.4%) | 198/216 (91.7%) |
| CAM_FRONT_LEFT | 216/216 (100.0%) | 216/216 (100.0%) | 216/216 (100.0%) |
| CAM_FRONT_RIGHT | 216/216 (100.0%) | 192/216 (88.9%) | 204/216 (94.4%) |
| CAM_BACK | 216/216 (100.0%) | 192/216 (88.9%) | 204/216 (94.4%) |
| CAM_BACK_LEFT | 216/216 (100.0%) | 162/216 (75.0%) | 204/216 (94.4%) |
| CAM_BACK_RIGHT | 216/216 (100.0%) | 216/216 (100.0%) | 210/216 (97.2%) |

| Perturbation condition | Repeated fine descent | Material displacement | At least one weak axis |
|---|---:|---:|---:|
| sigma1_seed0 | 216/216 (100.0%) | 197/216 (91.2%) | 206/216 (95.4%) |
| sigma1_seed1 | 216/216 (100.0%) | 197/216 (91.2%) | 206/216 (95.4%) |
| sigma3_seed0 | 216/216 (100.0%) | 197/216 (91.2%) | 206/216 (95.4%) |
| sigma3_seed1 | 216/216 (100.0%) | 197/216 (91.2%) | 206/216 (95.4%) |
| sigma5_seed0 | 216/216 (100.0%) | 197/216 (91.2%) | 206/216 (95.4%) |
| sigma5_seed1 | 216/216 (100.0%) | 197/216 (91.2%) | 206/216 (95.4%) |

Across the 36 scenes, scene-level rates were fine descent 100.0%–100.0%, material displacement 66.7%–100.0%, weak axes 50.0%–100.0%. All three outcomes agreed across all six perturbation conditions for 216/216 scene–camera pairs. The full scene, camera, condition and cohort table includes original denominators and scene-clustered intervals. Within a scene and camera, perturbations reuse the same physical objective with different native correction coordinates and feasible boxes. Condition rows are repeated tests on shared observations.

## Full-scene frame audit · preserved evidence

For 1,257 of 1,296 trajectories the earlier audit recorded a fixed optimized off-GT candidate with materially lower fit loss. The scene-mean frame preference for that candidate was 86.3% [84.1%, 88.6%]. The independent cohort gave 86.1% [83.1%, 89.2%]. The scene range was 73.5%–97.8%. 1,158 of the eligible trajectories had at least ten consecutive frames favoring the wrong candidate. The median contribution share of the two strongest frames was 12.6%. This is in-sample evidence of widespread within-scene support for the chosen candidate. It is separate from the original fixed-injection comparison.

| Camera | Scene-mean frame preference for fixed optimized wrong pose | Online descent toward GT | Online descent away from GT |
|---|---:|---:|---:|
| CAM_BACK | 88.7% | 65.3% | 19.6% |
| CAM_BACK_LEFT | 80.5% | 49.6% | 27.0% |
| CAM_BACK_RIGHT | 88.1% | 39.3% | 35.1% |
| CAM_FRONT | 87.4% | 50.7% | 25.7% |
| CAM_FRONT_LEFT | 90.9% | 52.2% | 23.3% |
| CAM_FRONT_RIGHT | 81.0% | 56.4% | 20.5% |

The remaining online directional probes were ambiguous at the tested scale. These scene and camera values are extracted from the accepted frame results. This tranche ran no new frame probes.

## What limits calibration recovery

**Finite-horizon optimization.** In E1, the full 150-scene online population fell from 4.577° to 4.165° on average. In E2, eight repeats of identical observations improved independent-scene geometry by 0.694° on average. Additional updates can help under the tested online dynamics. In the same independent set, multi-start decreased loss and increased physical error by more than 0.05° on 370/648 tracks. E2 repeats reuse observations and add compute. Their result does not imply that minimizing the same loss more aggressively helps physical accuracy.

**Persistent objective–GT mismatch.** The signed GT-start probes and the full-scene frame contributions establish complementary evidence. Materially displaced, lower-loss candidates can occur near GT, while the selected cumulative wrong poses often receive support across many frames. Variation across views and scenes is descriptive. The existing selection provides no causal attribution to sensor characteristics.

**Numerical-search limitations.** All 39 priority cases had been beaten by GT in the original reference search. The archive replay found better feasible evaluated candidates. The CARLA 8° case at 200 observations improved from 10.53° to 0.0136° through a valid re-expression, then to approximately 0.010° with direct probes. The improved references remain best evaluated candidates under finite search.

**Insufficient geometric information.** The weak-axis rates quantify low discrimination by the loss at the tested scales. Signed descent, weak directions and competing distant poses may coexist. A weak axis does not establish a nonidentifiable physical calibration, and current observations do not establish an unconditional global minimum.

## Final numerical references and curves

The completion searches improved 114 v2 references, with 74 reductions exceeding the materiality threshold. Feasible candidates were transferred only across conditions sharing the verified physical objective and timestamps. Every original budget state, loss, rotation, physical error and timing is preserved. The final t=40 Curve A moves from 9.902° to 5.700° with 32 full-prefix evaluations, while the mean loss gap falls from 275.82 to 70.33. The physical error of those same saved estimates increased by 4.91° relative to their online starts. Changes in distance to the numerical reference and physical error answer different questions.

For E3 at 40 observations, the mean reference-versus-GT error changes from 9.0114° to 9.0235°. The E3 independent subset has a paired 5-to-40 change of -2.246° [-4.493°, +0.090°], compared with -2.259° [-4.520°, +0.079°] in v2. The interval still includes zero. At 40 observations, 840/864 E3 references are more than 0.25° off GT and materially beat the original GT loss. Only t=40 references could change in this tranche. Earlier and later prefixes retain their previous references.

Figures A and B were updated for the final numerical references. The joint physical-error surface is unchanged. The static and dynamic CARLA curves are preserved with their earlier reference version. The final nuScenes endpoint is supplied in the final comparison table.

## CARLA versus nuScenes

The official dynamic reproduction used 1,500 updates over 200 reused pairs, with moving GT and a post-burn-in mean residual of 0.1264°. Local rebound occurred in 28 of the 35 low-error 40-update windows. The run provides context for tracking dynamics, with its own data-generating conditions.

In the static controls the 8° fit on 40 observations retained a feasible competing pose at 25.42° from GT. That pose won on 30/40 fit observations and 0/160 subsequent observations. Its advantage reversed across the full sequence. At 200 observations all three static conditions have a best evaluated reference around 0.010° from GT. The direct tests established fine signed descent in CARLA and located good nearby poses, while the GT-start alternative solves did not certify a common basin in three dimensions. The three CARLA perturbations share one driving sequence, and the nuScenes estimates apply to the frozen scenes.

## Custody and reproducibility

The original 150 GB volume was independently verified after deletion of the temporary completion CPU. Allocation-to-deletion took 33.8 minutes. Compute was estimated at **$0.18001** against the $0.32 cap. The temporary disk estimate was **$0.00156** against the $0.006 cap. Existing storage and tax are excluded from these incremental estimates. [Runpod pricing](https://docs.runpod.io/pods/pricing)

The resume manifest specifies the exact 1,125 case keys and the original worker, convergence code and plan hashes. The launched runner used the existing Python environment and wrote new packets under `/workspace/results/ocamo/2026-11-24-ceiling-ii-reference-final-v3`. The prior output remained in its prior directory. Locally, `python3 -B finalize.py` validates prior checksums and resume packets, transfers newly evaluated feasible candidates, and emits the final tables. `Rscript figures.R results` renders the updated reference-dependent figures.

No new GPU evaluation was run. The earlier accepted 100 Corrected mAP/NDS windows and candidate manifests remain available. BEVFusion inference-path numerical discrepancies remain documented in the earlier E0–E3 report. GitHub remained read-only and the new outputs are unpublished.

[Official OCaMo implementation](https://github.com/moravecj/OCaMo/blob/1ac55de3c0eabb02f155cd44f7481117536c9526/python/inference/ocamo_drift_tracking.py) · [Published CARLA reproduction](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/85f489a840a65bacbbe139b9781fc062faac58e0/docs/ocamo/RESULTS.md) · [Published project results](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/a58f312c3461efbc2a52f9d40998688c456ba156/results/project_summary/README.md)
