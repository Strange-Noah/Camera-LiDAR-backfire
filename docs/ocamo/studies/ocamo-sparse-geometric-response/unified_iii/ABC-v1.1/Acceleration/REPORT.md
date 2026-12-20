# ABC-v1.1 · CPU concurrency recovery and Train GPU pilot

20 Dec 2026 · Asia/Shanghai · Historical Test locked · Formal Validation remains CPU-only

**Decision — retain the frozen CPU execution.** On one training trajectory, the combined device variant processed the six-method mix 1.71× faster without a deadline. Its feature checks failed and its closed-loop decisions changed even at equal call counts. There is no validated replacement for the production workers. No pilot frame enters Validation, training or model selection.

## Formal queue

The previous admission rule subtracted all three historical HTTP 429 incidents indefinitely. [elastic.py](elastic.py) replaces only the host admission function. It runs under the original single-controller lock with the same task claims, frozen protocol, CPU workers, verification and release. The handoff replaced a sleeping host poller. No submitted worker was interrupted.

The cap returns to one on a reconciled throttle. Recovery requires an hour of cooling and at least two clean completions after the throttle. Two slots reopened at 17:31. One clean completion for a job started after this change permits three slots, four such completions permit four. While the device pilot was pending the limit stayed at most three. Platform admission and the original stage barriers still apply. A single active batch at the end of a phase can be expected. The submitting host must be available for further dispatch. Each running worker persists on its own.

Controlled batches 0086 and 0087 were simultaneously RUNNING. The original 0086 completed all six blocks. At 17:47 the [controller snapshot](snapshot.json) covered 120/120 original starts and 90/936 controlled blocks. Four further blocks of 0087 were independently re-read by SHA-256 and passed verify11, including method coverage, event keys and causal traces. They remain separate until batch acceptance. Measured worker times were 185.0, 187.0, 204.1 and 192.4 seconds per 1,000 timed frames. No repeated formal calculation was submitted.

[CPU history](cpu_history.csv) covers the first 15 complete six-block controlled batches. On 2.20 GHz Xeon workers, the 84 blocks have mean 186.60 s, P50 186.07 s and P95 203.01 s. One AMD EPYC 7B12 batch has six blocks with P50 148.81 s and P95 153.60 s. Method comparisons do not pool these hosts or use the pilot host.

[Forecast](forecast.csv) and [script](forecast.py) isolate the 35 untouched phases after the tail of 0087. Each phase contains 24 trajectories, split into four disjoint six-block batches. There are 140 future jobs, or about 45.78 worker-hours including worker startup on the Xeon reference. The forecast resamples observed Xeon push-to-acceptance durations and includes serialized submission overhead of approximately 22 s per dispatch. Each phase waits for its slowest job. Median elapsed hours after 0087 are 51.32 for one slot, 26.22 for two, 25.34 for three and 13.76 for four. The planned three-to-four ramp gives 14.10 h. The resampling spread only measures variability within these observations. Unmeasured concurrent collection contention, provider delays, quota changes, new throttling and final analysis are outside it. The estimates describe clock work only.

## GPU experiment and acceptance

The first private launch exited at CUDA availability verification before sensor recovery. We removed inherited CPU image and machine metadata and requested a T4 explicitly. Both launches reached terminal status and their temporary grant datasets were removed. The successful session reported two T4 devices. All device work used cuda:0, one CPU thread and one CPU affinity slot on its own 2.00 GHz Xeon. PyTorch 2.11.0+cu130, CUDA 13.0, OpenCV 4.14.0, NumPy 2.1.3. Peak allocated PyTorch device memory was 122.8 MiB. Worker elapsed 265.69 s, including 48.39 s through input readiness for 91 assets comprising 1,487,096,920 bytes. The free GPU meter after closure reported 0.08 h used, 29.92 h remaining. Paid compute was never enabled.

[Registered inputs and receipts](pilot_refs.json) identify the exact source, models, job, host controls, private raw outputs and readbacks. The task used Train-inner 072, a separate warmup and the first registered seed. It preserved the six rules O, C2-A0, C2-A2, B1, B2 and C-N. It used a single rolling trajectory from the same starting state per condition, with shuffled implementation order and no Test access. In fixed mode the full input path remains active without wall-clock truncation. Search is capped at 12 requests, native O uses its own seven when accepted and C-N uses its normal equation. Timed mode applies 174.775165 ms to non-native methods, leaving native O natural. The timing includes per-frame decode, transformation, feature construction, host transfers, tree, inference as applicable, optimization and result handling. Archive I/O is outside the clock. Host-visible tensors return synchronously.

G0 runs CPU on the accelerator host. G1 replaces scanline corner extraction with a vectorized CPU/GPU implementation. G2 additionally moves part of image map construction to the device. G3 adds model operations. G2 is isolated only in the microbenchmark. The main six-method average weights each method equally, with 40 frames per method per row. It does not model the entire 25-condition production mix.

|Mode|Path|Mean ms|P50 ms|P95 ms|Logical requests|Published / 240|Changed decisions vs G0|Pose discrepancy > 1e-8 rad|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|Fixed|G0|163.60|156.99|216.13|2011|163|0|0|
|Fixed|G1|103.18|97.02|155.40|2011|163|118|162|
|Fixed|G3|95.91|95.94|120.29|2011|163|114|162|
|Timed|G0|161.15|153.96|214.91|1997|162|0|0|
|Timed|G1|102.01|95.64|158.11|2011|163|159|162|
|Timed|G3|94.61|95.59|117.31|2011|163|151|162|

The decision comparison includes output kind, reason, winning trial and selected index. Reasons can change without any movement. C-N had 40 late CPU frames in timed mode. G1 and G3 each had 40 degenerate frames with no output. Meeting the clock alone did not repair this result. Fixed G3 and G0 each made 96 movements, but the largest paired pose discrepancy was 0.37255 rad. Counts alone would miss this failure.

The first C2-A0 zero-pose query already used 679 points on G0 versus 688 on G1. Loss changed from −2925.33293347 to −2954.28985217. All 12 paired G1 micro checks failed the joint ID, support and sampling-index check while image edges matched. G2 and G3 also failed all 12 checks. Conditional score and weight errors are unavailable on failed identities. G1 is the earliest changed component. This evidence cannot distinguish the exact floating-point or tie-handling operation responsible. The observed timings reflect different downstream workloads. They do not establish a speedup at equal scientific output.

The four-frame micro timings place scanline extraction at 73.83 vs 13.69 ms and image map construction at 106.21 vs 65.22 ms (medians). The combined G2 and G3 packs took 128.86 and 128.45 ms at the median. This gives little evidence for a separate inference migration. In an isolated G4 check at zero rotation, GPU tiled Euclidean lookup reproduced the CPU distances and recomputed loss on all four inputs. Median GPU query time including transfer was 745.60 ms versus 2.78 ms for the CPU kernel including aggregation. G4 excludes the final host aggregation and still costs substantially more. No G4 production substitution was made.

## Recovery

[Micro checks](micro.csv) · [per-method rollouts](rollouts.csv) · [six-method averages](mix.csv) · [analysis](analyze_device.py) · [worker](pilot.py) · [device operations](gpu_ops.py) · [archive](INDEX.json).

Use the authorized OCaMo R2 profile and the exact key and SHA-256 from the index. Verify length and bytes before reading each object. Follow release → readback → files for the 16 pilot objects. The launch specification contains the executed source and input references. For offline replay of the analysis only, supply the release reference as a JSON file to analyze_device.py from the approved controller root with the registered ABC source on the Python path. The per-frame CSV is also in the private archive. For live CPU recovery consult the newest independently verified ABC-v1.1 CONTINUATION in R2, check exact session identities and the host lock before resuming elastic.py. Restore elastic_start from pilot_refs and pilot_released from its verified release reference if recovering on another controller. Never launch a second controller alongside the first one.

The [original registration](../README.md) remains authoritative for scientific conditions. The pilot is closed. Validation and final ABC delivery remain open.
