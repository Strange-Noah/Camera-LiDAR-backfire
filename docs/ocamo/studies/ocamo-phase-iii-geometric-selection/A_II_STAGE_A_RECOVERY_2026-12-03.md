# Stage A · Completed training recovery

All four architectures completed their 30 frozen training and local Validation rounds. The 120 saved checkpoint hashes and the coverage of 84 Train updates and 24 Validation tracks per checkpoint were verified on the original volume. Each Validation trace contains 40 frames. This receipt closes the training stage only. The architecture freeze still requires the 120 shared Validation banks. Historical Test remains sealed.

| Architecture | Epoch-30 held-out correct | Mean hard minimum | Mean absolute signed Loss change | Zero effective-mass frames / 960 |
|---|---:|---:|---:|---:|
| N0 | 61.1483% | -3.912345 | 0.015755 | 0 |
| N1-medium | 60.4207% | -4.219204 | 0.016595 | 0 |
| N2 | 59.5199% | -4.137641 | 0.016119 | 0 |
| N3 | 59.1626% | -5.105479 | 0.016163 | 0 |

N2 had 917 zero-mass frames at epoch 2, 942 at epoch 3 and 808 at epoch 12. Every epoch from 13 to 30 had zero exactly-zero-mass frames. This is evidence of regained effective mass, while the landscape gate determines scientific acceptance.

The Stage A recovery instance was independently read back as exited after durable verification. The pending Stage A search worker has a syntax check. Real cached-input parity and landscape throughput are pending on an authorized separate CPU allocation.

[Lifecycle and epoch-30 receipts](results/real-execution/stage-a-training-lifecycle.json) · [All 120 checkpoint identities](results/real-execution/stage-a-all-checkpoint-identities.json) · [Shared bank worker](deploy/stage_a_shared_search.py)
