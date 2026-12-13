# SGR Kaggle recovery and acceptance

The completed online algorithm queue contains four signed-by-content R2 task receipts covering four Validation trajectories, twelve conditions per trajectory and forty observations per condition. Artifact identity, content SHA-256, condition coverage and the Historical Test lock passed independent readback. The underlying runs used Intel Xeon 2.20 GHz prepared inputs. The official CLI returned COMPLETE for the online notebook. It returned 404 for older prototype and joint-design notebook lookups, whose persisted R2 completion receipts provide the recoverable evidence. Exact remaining account-wide CPU quota was unavailable.

The recovery criterion is five consecutive fresh estimates within 1°. Rebound counts a subsequent fresh estimate above 1°. A physical next-arrival miss and an expired compute slot are retained separately.

| Uniform BOBYQA | 23.165933 ms recovery | 50 ms recovery | Mean final SO(3) error at 23.165933 / 50 ms |
|---|---:|---:|---:|
| Exact 10-NN | 2/4 | 2/4 | 4.27° / 2.90° |
| k=3, top-four exact verification | 2/4 | 2/4 | 5.51° / 3.77° |
| k=5, top-four exact verification | 1/4 | 3/4 | 4.92° / 2.26° |

T2 Top 5% recovered on all four tracks for all three query strategies and both slots, with no later rebound. This is a privileged reference. The k=5 Uniform 50 ms pilot included a trajectory that confirmed at 3.54 s and later finished at 2.08°. Both stages must remain visible in the evaluation.

Replay-ready results guide refinement. System-level claims await fixed-reference end-to-end cost control and the complete Validation design.

## R2 recovery root

Use authenticated reads under `s3://ocamo-research/projects/ocamo/sparse-geometric-response/`.

- Online queue `SGR_ALGORITHM_ONLINE_VALIDATION_QUEUE_58520b6dc7b4.json` SHA-256 `58520b6dc7b4170d8c5ccc26e77209f556b393f5b7765ef4f721dd5a3e0671ac`
- Accepted derived rows `SGR_KAGGLE_RECOVERY_AND_ACCEPTANCE_7b7c1dad6fc3.json` SHA-256 `7b7c1dad6fc3adae0b5e4d200c1e8d5e4784d5f359084e20e4aa27cfc25cd390`
