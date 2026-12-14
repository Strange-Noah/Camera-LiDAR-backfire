# SGR unified exploration · Validation readback

## Scope

All four previous queues and the two-epoch study returned COMPLETE. All 56 trajectory receipts, from four overlapping queues, were reconciled with the four R2 lane acceptance records and SHA-256 checked reductions. The gradient watcher timed out reading an object. The worker completed in 6396.74 seconds. Recovery verified the remaining checkpoints, 19 total, 216 trajectory passes and 8640 frame records, including the reused G0 epoch. The expired-run grant was removed. No Historical Test input was used.

## Online controls

The target is five fresh estimates in succession within 1°. Maintenance requires no subsequent fresh violation. Q3 proposes on 1.25% with three neighbors and checks on 2.5% with ten. Exact uses 2.5%. These are privileged support controls. Pooling the final errors below describes the development population and cannot demonstrate hardware-independent speed.

|Slot ms|Method|Weight|Confirmed|Maintained|Final °|
|---:|---|---|---:|---:|---:|
|23.1659|Exact|Uniform|23|20|0.65982|
|23.1659|Exact|OW|24|23|0.04122|
|23.1659|Q3|OW|20|15|1.96906|
|23.1659|Q3|OU|21|18|0.79263|
|50|Exact|Uniform|24|22|0.20352|
|50|Exact|OW|24|23|0.50978|
|50|Q3|OW|23|22|0.32044|
|50|Q3|OU|22|19|0.42127|

OW uses original Oracle weights. OU assigns unity. For each comparison bootstrap scenes, then tracks within each sampled scene, 10000 draws with seed 1213. The first two upper bounds are reference minus candidate. Error is candidate minus reference. CPU counts refer to recorded model strings only. The final columns describe paired differences restricted to matching strings. Slot labels in the first table are rounded for display.

|Slot ms|Candidate vs reference|Same CPU n|Upper recovery loss|Upper maintenance loss|Upper error increase °|CPU matched recovery loss|CPU matched error Δ°|
|---:|---|---:|---:|---:|---:|---:|---:|
|23.165933|exact OU vs exact OW|18|0.12500|0.29167|1.55038|0.05556|0.82204|
|23.165933|Q3 OW vs exact OW|15|0.33333|0.50000|4.34086|0.06667|1.28920|
|23.165933|Q3 OU vs exact OU|19|0.20833|0.20833|0.69750|0.10526|0.13277|
|50.0|exact OU vs exact OW|18|0.00000|0.16667|0.00507|0.00000|-0.40543|
|50.0|Q3 OW vs exact OW|15|0.12500|0.16667|0.49445|0.06667|-0.31834|
|50.0|Q3 OU vs exact OU|19|0.20833|0.29167|0.85153|0.00000|-0.08024|

Only 50 ms exact Uniform meets both population thresholds (0.05 recovery loss, 0.1° error increase). Maintenance is a separate outcome. The comparison does not establish equivalence to the full Oracle, to an independent dataset or to an end-to-end deployment. The 50 ms exact OW mean is sensitive to trajectory 008 (11.451°). Q3 fails the pair of thresholds at both slots for both weights.

## Nine learned Gates

Four tracks, two supports and two slots per model, with the tree ready. Zero of 144 runs confirmed. There were 5753 fresh outputs in 5760 frames. Descriptor, forward, sort and compact medians ranged over 3.13–3.20, 0.26, 7.17–7.40 and 0.70–0.75 ms across the four conditions. Missing outputs cannot explain the failure. A fresh estimate need not represent an accepted improvement.

|Slot ms|Frames|Wall over slot|Recorded deadline misses|Wall mean / P50 / P95 / P99 / max ms|
|---:|---:|---:|---:|---|
|23.165933|2880|2439|7|24.17 / 23.88 / 26.24 / 27.75 / 83.54|
|50|2880|1881|0|44.52 / 50.54 / 53.01 / 54.13 / 57.27|

## Fixed 12-call pilot

Four tracks, 40 frames each. PF2 visibility averaged 13.06%. PF3 kept 20% by sensitivity, including every visible feature. A (intersection) and B (refill) each matched between PF2 and PF3 on all 320 support-frame pairs. Mean intersection recall was 98.37%. No incremental gain from sensitivity ranking is established. C is a finite probe exchange heuristic and D its full-pool counterpart. The low-support PF3 C result on the first trajectory failed to repeat in the other three. No impossibility proof follows.

|Arm|Support %|Confirmed|Maintained|Final mean °|
|---|---:|---:|---:|---:|
|F1BCE_A0|2.5|0|0|15.31771|
|F1BCE_A0|5|0|0|7.20633|
|F1BCE_B0|2.5|1|0|10.42646|
|F1BCE_B0|5|2|1|4.27926|
|F1BCE_C0|2.5|0|0|16.21178|
|F1BCE_C0|5|0|0|6.56661|
|F1BCE_D0.1|2.5|0|0|12.55324|
|F1BCE_D0.1|5|0|0|10.34862|
|F1BCE_D0.25|2.5|0|0|16.06965|
|F1BCE_D0.25|5|0|0|8.04729|
|F1BCE_D0.5|2.5|0|0|12.38813|
|F1BCE_D0.5|5|0|0|8.86161|
|F1BCE_D0.9|2.5|0|0|12.10329|
|F1BCE_D0.9|5|0|0|8.93598|
|F1BCE_E0.25|2.5|0|0|18.16097|
|F1BCE_E0.25|5|0|0|9.61312|
|F1BCE_F0|2.5|0|0|8.46619|
|F1BCE_F0|5|0|0|15.58332|
|F1BCE_G0.25|2.5|0|0|15.54986|
|F1BCE_G0.25|5|0|0|8.76475|
|F1MLP_A0|2.5|0|0|10.06414|
|F1MLP_A0|5|0|0|22.07168|
|F1MLP_B0|2.5|0|0|11.62937|
|F1MLP_B0|5|0|0|18.39020|
|F1MLP_C0|2.5|0|0|11.84486|
|F1MLP_C0|5|0|0|19.16145|
|F1MLP_D0.1|2.5|0|0|12.34684|
|F1MLP_D0.1|5|0|0|18.98973|
|F1MLP_D0.25|2.5|0|0|10.84854|
|F1MLP_D0.25|5|0|0|19.08428|
|F1MLP_D0.5|2.5|0|0|9.44240|
|F1MLP_D0.5|5|0|0|16.63679|
|F1MLP_D0.9|2.5|0|0|13.74381|
|F1MLP_D0.9|5|0|0|18.26382|
|F1MLP_E0.25|2.5|0|0|9.75267|
|F1MLP_E0.25|5|0|0|21.34001|
|F1MLP_F0|2.5|0|0|11.11631|
|F1MLP_F0|5|0|0|20.19120|
|F1MLP_G0.25|2.5|0|0|11.21438|
|F1MLP_G0.25|5|0|0|21.36995|
|F1rank_A0|2.5|0|0|6.69153|
|F1rank_A0|5|0|0|19.04764|
|F1rank_B0|2.5|0|0|6.69153|
|F1rank_B0|5|0|0|17.71956|
|F1rank_C0|2.5|0|0|6.69153|
|F1rank_C0|5|0|0|16.33197|
|F1rank_D0.1|2.5|0|0|6.69153|
|F1rank_D0.1|5|0|0|18.95974|
|F1rank_D0.25|2.5|0|0|6.69153|
|F1rank_D0.25|5|0|0|19.06919|
|F1rank_D0.5|2.5|0|0|6.69153|
|F1rank_D0.5|5|0|0|19.43901|
|F1rank_D0.9|2.5|0|0|6.69153|
|F1rank_D0.9|5|0|0|16.22031|
|F1rank_E0.25|2.5|0|0|6.69153|
|F1rank_E0.25|5|0|0|18.71967|
|F1rank_F0|2.5|0|0|6.69153|
|F1rank_F0|5|0|0|21.10733|
|F1rank_G0.25|2.5|0|0|6.69153|
|F1rank_G0.25|5|0|0|17.76401|
|F2BCE_A0|2.5|0|0|11.50518|
|F2BCE_A0|5|0|0|11.76459|
|F2BCE_B0|2.5|0|0|11.50518|
|F2BCE_B0|5|2|0|5.06091|
|F2BCE_C0|2.5|0|0|11.50518|
|F2BCE_C0|5|0|0|11.24594|
|F2BCE_D0.1|2.5|0|0|11.50518|
|F2BCE_D0.1|5|0|0|11.28536|
|F2BCE_D0.25|2.5|0|0|11.50518|
|F2BCE_D0.25|5|0|0|13.55842|
|F2BCE_D0.5|2.5|0|0|11.50518|
|F2BCE_D0.5|5|1|0|14.63051|
|F2BCE_D0.9|2.5|0|0|11.50518|
|F2BCE_D0.9|5|0|0|16.25211|
|F2BCE_E0.25|2.5|0|0|11.50518|
|F2BCE_E0.25|5|1|0|11.30966|
|F2BCE_F0|2.5|0|0|11.50518|
|F2BCE_F0|5|0|0|17.19176|
|F2BCE_G0.25|2.5|0|0|11.50518|
|F2BCE_G0.25|5|0|0|8.19842|
|F2MLP_A0|2.5|0|0|6.31798|
|F2MLP_A0|5|0|0|8.54454|
|F2MLP_B0|2.5|0|0|11.16823|
|F2MLP_B0|5|1|1|6.52821|
|F2MLP_C0|2.5|0|0|6.20345|
|F2MLP_C0|5|1|0|6.09030|
|F2MLP_D0.1|2.5|0|0|6.31973|
|F2MLP_D0.1|5|0|0|9.35632|
|F2MLP_D0.25|2.5|0|0|6.32731|
|F2MLP_D0.25|5|1|0|10.76938|
|F2MLP_D0.5|2.5|0|0|6.32219|
|F2MLP_D0.5|5|0|0|6.93999|
|F2MLP_D0.9|2.5|0|0|6.62007|
|F2MLP_D0.9|5|1|0|7.19277|
|F2MLP_E0.25|2.5|0|0|6.26984|
|F2MLP_E0.25|5|0|0|10.87455|
|F2MLP_F0|2.5|0|0|11.02717|
|F2MLP_F0|5|0|0|7.50346|
|F2MLP_G0.25|2.5|0|0|6.33535|
|F2MLP_G0.25|5|0|0|7.57491|
|F2MLP_spatial|2.5|0|0|6.25559|
|F2MLP_spatial|5|0|0|6.38265|
|F2rank_A0|2.5|0|0|13.50810|
|F2rank_A0|5|0|0|16.72386|
|F2rank_B0|2.5|1|0|8.24070|
|F2rank_B0|5|3|0|9.76495|
|F2rank_C0|2.5|0|0|11.17674|
|F2rank_C0|5|0|0|10.99289|
|F2rank_D0.1|2.5|0|0|11.95023|
|F2rank_D0.1|5|0|0|12.05535|
|F2rank_D0.25|2.5|0|0|10.69037|
|F2rank_D0.25|5|0|0|15.29062|
|F2rank_D0.5|2.5|0|0|14.64036|
|F2rank_D0.5|5|0|0|15.66285|
|F2rank_D0.9|2.5|0|0|11.75627|
|F2rank_D0.9|5|0|0|14.49628|
|F2rank_E0.25|2.5|0|0|10.44327|
|F2rank_E0.25|5|0|0|17.01986|
|F2rank_F0|2.5|0|0|11.81532|
|F2rank_F0|5|0|0|11.66340|
|F2rank_G0.25|2.5|0|0|12.20166|
|F2rank_G0.25|5|0|0|15.22170|
|F3BCE_A0|2.5|0|0|8.84471|
|F3BCE_A0|5|0|0|19.59897|
|F3BCE_B0|2.5|1|0|8.84703|
|F3BCE_B0|5|0|0|16.95092|
|F3BCE_C0|2.5|0|0|9.76153|
|F3BCE_C0|5|1|0|14.12399|
|F3BCE_D0.1|2.5|0|0|11.07969|
|F3BCE_D0.1|5|0|0|21.96096|
|F3BCE_D0.25|2.5|0|0|10.60496|
|F3BCE_D0.25|5|0|0|28.27473|
|F3BCE_D0.5|2.5|0|0|8.60569|
|F3BCE_D0.5|5|0|0|22.94702|
|F3BCE_D0.9|2.5|0|0|7.98640|
|F3BCE_D0.9|5|0|0|24.18298|
|F3BCE_E0.25|2.5|0|0|6.77998|
|F3BCE_E0.25|5|0|0|21.75708|
|F3BCE_F0|2.5|0|0|10.76335|
|F3BCE_F0|5|0|0|15.50686|
|F3BCE_G0.25|2.5|0|0|7.63396|
|F3BCE_G0.25|5|0|0|20.02586|
|F3MLP_A0|2.5|0|0|17.85947|
|F3MLP_A0|5|0|0|13.35403|
|F3MLP_B0|2.5|0|0|15.32861|
|F3MLP_B0|5|0|0|15.74447|
|F3MLP_C0|2.5|0|0|13.07554|
|F3MLP_C0|5|0|0|11.36241|
|F3MLP_D0.1|2.5|0|0|15.82917|
|F3MLP_D0.1|5|0|0|15.89641|
|F3MLP_D0.25|2.5|0|0|19.29713|
|F3MLP_D0.25|5|0|0|16.19441|
|F3MLP_D0.5|2.5|0|0|14.03708|
|F3MLP_D0.5|5|0|0|14.72496|
|F3MLP_D0.9|2.5|0|0|16.79490|
|F3MLP_D0.9|5|0|0|15.20564|
|F3MLP_E0.25|2.5|0|0|16.79367|
|F3MLP_E0.25|5|0|0|19.32054|
|F3MLP_F0|2.5|0|0|17.06213|
|F3MLP_F0|5|0|0|11.40445|
|F3MLP_G0.25|2.5|0|0|14.82383|
|F3MLP_G0.25|5|0|0|11.56237|
|F3rank_A0|2.5|1|0|10.44810|
|F3rank_A0|5|0|0|8.45236|
|F3rank_B0|2.5|3|2|1.54071|
|F3rank_B0|5|0|0|8.45236|
|F3rank_C0|2.5|1|0|6.74058|
|F3rank_C0|5|0|0|8.45236|
|F3rank_D0.1|2.5|0|0|7.07704|
|F3rank_D0.1|5|0|0|8.45236|
|F3rank_D0.25|2.5|0|0|8.65462|
|F3rank_D0.25|5|0|0|8.45236|
|F3rank_D0.5|2.5|0|0|7.71416|
|F3rank_D0.5|5|0|0|8.45236|
|F3rank_D0.9|2.5|1|0|4.39287|
|F3rank_D0.9|5|0|0|8.45236|
|F3rank_E0.25|2.5|1|0|8.38184|
|F3rank_E0.25|5|0|0|8.45236|
|F3rank_F0|2.5|0|0|10.30174|
|F3rank_F0|5|0|0|8.45236|
|F3rank_G0.25|2.5|1|0|6.57788|
|F3rank_G0.25|5|0|0|8.45236|
|MM|2.5|2|2|0.72955|
|MM|5|2|2|1.00130|
|PF0D|2.5|4|1|0.74668|
|PF0D|5|4|3|0.02060|
|PF2A|2.5|4|4|0.07938|
|PF2A|5|4|4|0.04201|
|PF2B|2.5|4|4|0.14453|
|PF2B|5|4|4|0.04450|
|PF2C|2.5|4|3|1.48595|
|PF2C|5|4|4|0.02304|
|PF3A|2.5|4|4|0.07938|
|PF3A|5|4|4|0.04201|
|PF3B|2.5|4|4|0.14453|
|PF3B|5|4|4|0.04450|
|PF3C|2.5|4|1|2.20231|
|PF3C|5|4|4|0.02113|
|PF7A|2.5|0|0|4.03448|
|PF7A|5|4|3|1.14090|
|PF7B|2.5|1|1|2.71312|
|PF7B|5|0|0|2.30321|
|PF7C|2.5|0|0|7.24236|
|PF7C|5|1|1|9.98899|
|T2_A0|2.5|4|4|0.11151|
|T2_A0|5|4|4|0.04129|
|T2_B0|2.5|4|4|0.08471|
|T2_B0|5|4|4|0.01547|
|T2_C0|2.5|4|4|0.10238|
|T2_C0|5|4|4|0.06523|
|T2_D0.1|2.5|4|4|0.08269|
|T2_D0.1|5|4|4|0.02479|
|T2_D0.25|2.5|4|4|0.10966|
|T2_D0.25|5|4|4|0.04204|
|T2_D0.5|2.5|4|4|0.13235|
|T2_D0.5|5|4|4|0.03892|
|T2_D0.9|2.5|4|4|0.12298|
|T2_D0.9|5|4|4|0.08385|
|T2_E0.25|2.5|4|4|0.12497|
|T2_E0.25|5|4|4|0.03280|
|T2_F0|2.5|0|0|8.69890|
|T2_F0|5|2|0|9.18120|
|T2_G0.25|2.5|4|4|0.12424|
|T2_G0.25|5|4|4|0.03003|

T2 A is Uniform, B normalized Oracle, C positive score, D bounded z-score, E rank, F softmax and G reversed. See [pilot definitions](SGR_UNIFIED_ARCHITECTURE_VALIDATION.md). None of the learned support mappings maintained a recovery without privileged B. MM confirmed and maintained on 2/4 at each support. The paired full-query and certificate solver means were 10.037 vs 9.492 ms (2.5%) and 15.517 vs 14.135 ms (5%). Feature hits were 18.83% and 24.68%. Maximum absolute discrepancy against separately queried loss was below 1.26e-12. These are ordered timings within the local solver only.

## ALG-G

|Epoch|Model|R|Weight MAE|Relative response error|Saturation|
|---:|---|---:|---:|---:|---:|
|1|G0|0.05685806|0.794505|0.9999984|unrecorded|
|1|GM|0.05685806|0.832856|0.9999985|0.3198510431839774|
|1|GC|0.07675216|0.295782|1.0577333|0.08255642070823038|
|1|GH|0.07623334|0.236074|1.0723755|0.01730769648408265|
|2|G0|0.05685790|0.797242|0.9999967|0.31782085456264514|
|2|GM|0.05685809|0.832841|0.9999986|0.31988123067033786|
|2|GC|0.08048078|0.289840|1.0957922|0.03084135288595462|
|2|GH|0.06852794|0.287093|1.0371811|0.041633671261176154|

GM masks explicit derivative channels and associated moments. GC keeps compact channels. GH adds curvature and neighborhood information. Masking existing inputs does not measure construction speed. Removing explicit channels barely changed R. Lower weight MAE in GC and GH did not imply lower response error. Two matched epochs do not prove an architectural ceiling.

## Decision

Conditional Go. Retain the exact controls. The 20 remaining tracks for surviving fixed-call arms are split across disjoint queues. Rolling set selection, local solver and state probes run separately on four representative tracks. Two failed attempts were isolated before any trajectory output, with both grants removed. Their only correction restored missing Spearman and Kendall imports. Historical Test remains locked. The minimum legal slot and Phase III architecture are unresolved.

## R2 recovery

Use project-authorized private reads. Verify SHA-256 before decoding, then follow the receipt references. Resolve newer queue receipts before any submission.

`s3://ocamo-research/projects/ocamo/sparse-geometric-response/SGR_U_ACCEPTANCE_DEC14_efa6d336e65b.json`

`efa6d336e65bd3ad7ce53a7401538ac45d1034e6c5db84547e11fef68df20e39`
