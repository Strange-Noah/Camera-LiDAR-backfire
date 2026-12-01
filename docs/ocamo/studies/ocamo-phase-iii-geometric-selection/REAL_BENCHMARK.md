# Real CPU benchmark

CPU3M, 2 vCPU, 16 GB. Individual measurements are from one numerical thread. Three frozen Train trajectories and nine fixed frames were used for throughput only. All A-II architectures were measured without changing the eventual scientific selection. The maximum observed benchmark RSS was 2.73 GiB.

| Operation | Samples | P50 (ms) | P95 (ms) |
|---|---:|---:|---:|
| core_discrete | 9 | 3.816 | 4.757 |
| core_m_lp | 9 | 20.556 | 163.961 |
| effective_m_lp | 9 | 18.540 | 20.433 |
| effective_qp | 9 | 62.025 | 87.699 |
| full_track_descriptor_read | 3 | 14831.705 | 15164.859 |
| physical_candidate | 27 | 1.155 | 1.572 |
| shared_three_columns | 27 | 0.005 | 0.008 |
| whole_frame_N0 | 9 | 5.437 | 6.135 |
| whole_frame_N1-large | 9 | 87.842 | 94.526 |
| whole_frame_N1-medium | 9 | 27.293 | 29.313 |
| whole_frame_N2 | 9 | 101.188 | 110.346 |
| whole_frame_N3 | 9 | 14.393 | 15.822 |

The arithmetic P95 projections before I/O are 81 single-thread seconds for 480 core LP/discrete frame units and 311 seconds for six constrained LP/QP variants per pilot frame. These are component measurements and do not include shared landscapes, archival loads, retries or publication. Even before I/O the effective-constraint branch is about 3.8× the core LP/discrete compute estimate, so its separate queue prevents an artificial critical path.

Arithmetic P95 forward/backward work for one 30-epoch A-II condition is N0 0.17 h, N1-large 2.65 h, N1-medium 0.82 h, N2 3.09 h, N3 0.44 h. These exclude reading/descriptors, formal validation, solver time for N3, and actual chapter dependencies. A naive cold read for each track update would alone be about 10.4 h. Actual matched formal throughput needs the accepted cache path and complete gates.

[Machine-readable benchmark](results/formal-run-admission/real-benchmark.json) · [formal admission and resource envelope](FORMAL_ADMISSION.md).
