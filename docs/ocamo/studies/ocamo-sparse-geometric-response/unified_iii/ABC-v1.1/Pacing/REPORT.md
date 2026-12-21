# ABC-v1.1 · Fewer Kaggle submissions and staggered CPU execution

21 December 2026, 22:25 Shanghai time. Host scheduling change only. Historical Test remains sealed. Private CPU execution continues.

## Where the delay occurs

[Submission history](admissions.csv) covers controlled-0072 through controlled-0202. We compared each push return or failure time to the previous successful push return. Concurrent project workers are reconstructed from earlier worker start and end receipts. The log retains sanitized 429 and “too many” markers from the official CLI push call, not the HTTP response body, exact quota policy or Retry-After header. The private grant had already become ready. Provider discovery and R2 reconciliation were required before retrying an ambiguous submission.

Of 131 attempts, 83 were admitted and 48 returned 429. Of these 48, 47 had no other active project worker at the recorded failure time. Four concurrent jobs had previously succeeded. Recent failures therefore cannot be explained by reaching four active CPU jobs. The CLI quota response lists accelerators and gives no CPU submission interval. [Kaggle documents dynamic rate limiting](https://www.kaggle.com/docs/api). The measurements suggest a submission-rate bottleneck. They cannot identify the provider's precise limiter, shared traffic, fixed quota or future concurrency guarantee.

|Last 100 controlled pushes by interval|Admitted|429|
|---|---:|---:|
|Below 25 min|8|45|
|25 to under 28 min|3|1|
|At least 28 min|43|0|

The prior controller combined two effects. A six-block job ran about 20 minutes. A failed next launch triggered identity checks, bounded backoff and a one-slot recovery window. Frequent retries reset that window. The last 24 successful batch intervals averaged 1,775 seconds including recovery and host interruptions. The same cadence for 74 batches implied about 36.5 hours from the start of the active batch.

## Change

[Host entry](paced.py) retains the existing controller lock, phase order, state, retry limits, ambiguity checks, grant cleanup and recovery. The existing active six-block job 0202 remains assigned. The new admission rule waits 1,800 seconds from the last successful push return before preparing the next submission. It submits at most one job per admission and keeps at most two independent sessions. An unresolved claim prevents new claims. Reconciled throttling retains the original cooling conditions. Under a one-slot restriction the next complete phase may instead use a single session of up to 24 blocks. Each block remains separately restored, executed, persisted and independently read back. No worker code, timing, randomization, result key or scientific admission rule changes. The formal Worker commit remains 872d19fc64ff5298ef3e4ddce13e03cadb598fec.

The remainder of the active phase has only six unclaimed blocks. In a fresh 24-block phase the first session takes 16 and the next takes eight. At the observed median block time, those workloads occupy roughly 50 and 25 minutes of clock work. Starting them about 30 minutes apart overlaps work without creating a four-job submission burst. The next phase is never pulled forward to fill a gap. One four-hour session limit, the ten-minute stop buffer, 5.5-hour grant lifetime and 22 GiB working-set limit remain unchanged. The observed maximum block compute time is 224.82 seconds. Even the fallback 24 blocks satisfy the inherited sizing bound of 11,000 seconds using 1.5 times the observed maximum plus 60 seconds per block. Maximum prior RSS was 0.678 GiB. Workspace is released per block.

At handoff, 120/120 original and 492/936 controlled blocks were accepted. Six were running. The [offline replay](test_pacing.py) exercised all 438 remaining unclaimed keys in 37 planned successful submissions instead of 73. It tested an ambiguous claim, the submission interval, resumption from the saved boundary, reversed completion order and unique coverage. This is a dispatch simulation. Actual overlap under the new policy requires subsequent platform admission.

## Estimated time

[Measured batches](worker_times.csv) · [Simulation](forecast_pacing.py) · [Results](scenarios.csv)

The 492 accepted blocks have compute P50/P95 of 186.87/203.40 seconds. The forecast resamples 79 six-block Xeon 2.20 GHz runs and excludes the three AMD sessions from the reference timing estimate. It scales elapsed worker time, includes observed startup, models 22 seconds for submission and caps the baseline post-run collection delay at 150 seconds. It preserves the phase barrier. It assumes future pushes are accepted, worker availability and a responsive control host. Its simulation quantiles exclude future throttling, long host sleep and other operational outages.

|Blocks per session per full phase|Successful submissions across 18 phases|Estimated median hours|
|---|---:|---:|
|6 + 6 + 6 + 6, paced|72|36.28|
|24, serial|18|24.20|
|12 + 12|36|21.51|
|16 + 8|36|18.20|
|17 + 7|36|18.20|

The 16 + 8 plan has similar median time to 17 + 7 with less simulated upper-tail delay. It uses about 23.6 worker-hours across 18 phases. Under normal admission, allow the current phase to drain and the first full phase to start around 23:19. Expected clock completion is approximately 17:30 Shanghai time on 22 December, with additional time for final aggregation and review. Under sustained single-session fallback the corresponding estimate is around 23:30. These are scenarios, not contracted completion times.

## Recovery

Follow the [private archive index](INDEX.json) and the latest verified ABC-v1.1 CONTINUATION under the project prefix. Compare every active claim with the provider and its immutable R2 registration. Keep the corresponding host receipts, push times, elastic_start and pilot_released markers. The host must stay available for new submissions. Only when the existing lock is free and all identities are reconciled, restore the registered ABC host environment and run abc11/Pacing/paced.py with the original source directory on the Python path. No additional polling agent is needed. [Previous CPU and device evidence](../Acceleration/REPORT.md) remains separate.
