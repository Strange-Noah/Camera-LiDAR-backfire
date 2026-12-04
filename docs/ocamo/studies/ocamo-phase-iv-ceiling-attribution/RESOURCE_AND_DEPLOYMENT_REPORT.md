# Phase IV CPU Validation component measurements

The fixed first Validation trajectory supplied five frames at one-based ordinals 1, 10, 20, 30 and 40. Each uses the accepted Phase III exact Xnew and held-out response caches. The pilot checked the N2 epoch-21 checkpoint SHA-256 and feature-order equality before forming the original per-feature Loss matrix. The second process independently read each matrix and verified its hash, reusing all five receipts. Historical Test remained unopened.

| Measurement | P50 | P95 |
|---|---:|---:|
| Candidate feature Loss, 630 calls | 1.421 ms | 2.576 ms |
| N2 forward and hard projection, 5 frames | 34.109 ms | 37.457 ms |
| Compressed 126-row matrix | 572,752 B | 619,199 B |
| Matrix serialization | 59.2 ms | 68.3 ms |
| Pilot component frame | 1.664 s | 1.839 s |

The five frames have 3,960–4,502 features. Peak RSS was 1.57 GiB. All four Free and exact-equality constraint settings returned positive finite-bank lower witnesses on these five frames. In these five frames the X0 and Xnew exact groups are singletons. Xphysics yields fewer groups than features in every frame. These are engineering observations with a 126-rotation stencil, no independent expanded bank, and no across-scene inference. The 23.165933 ms timing budget was smaller than every sampled N2 forward and projection. Dynamic descriptor, publication and optimizer costs are additional. A strict end-to-end online replay is required to measure fresh output and recovery.

## Planning evidence

Historic Phase III accepted CPU3M full banks had 120 Stage V frames with candidate count P50/P95 2,540/2,985 and wall time 14.73/19.69 seconds. Stage X had 120 frames with 1,810/1,962 candidates and 9.40/11.92 seconds. The earlier full-bank wall paces imply roughly 1.4–3.0 single-worker hours for 540 banks before Phase IV matrix I/O, extra optimizer outputs, or shared-module reuse. The pilot's small-stencil timings do not provide a full 540-bank throughput estimate. The restricted descriptor LP/QP timing covers exact equality and a small bank. Approximate-group, extension-bank and cumulative-history costs remain unmeasured.

CPU3M with 2 vCPU, 16 GiB and zero GPU used the existing EU-RO-1 volume. Provider price was USD 0.11/h for compute, with the temporary disk reserve added separately. Each capped engineering attempt reserved at most USD 0.02726 including stop slack. The successful worker wrote results to the original volume and the provider independently confirmed the final instance exited. No formal lease was started.

[Raw numeric receipt](VALIDATION_PILOT.json) · [Interim provider and billing reconciliation](BILLING_AND_PROVIDER_READBACK.json) · [Engineering acceptance and recovery location](ENGINEERING_ACCEPTANCE.json)

The [fixed-slot causal Validation comparison](ONLINE_VALIDATION_ANALYSIS.md) measured both the end-to-end archive replay and optimizer-only clock. It provides a separate component planning estimate. All currently visible Pods were independently read back as EXITED after engineering work.
