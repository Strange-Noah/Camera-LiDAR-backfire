# ABC-v1.1 · Functional readback

The [execution revision](https://github.com/Strange-Noah/Camera-LiDAR-backfire/commit/e277c3b498fad601e2c35f6b1f3780a23022999d) restores the Python kernel metadata omitted in the initial failed submission. The failed notebook exited before worker execution and produced no experimental outputs. Its temporary grant was removed. The next private CPU session completed successfully. The independent controller checked the result hash, removed its grant and launched a separate 27-track identity batch. Four track-level identity receipts were available at this snapshot. These partial receipts do not count as accepted results for the full batch.

| Train-fit functional check | Observed |
|---|---:|
| Source frames | 2 |
| C2-A0 requests per frame | 12 |
| Maximum coordinate difference | 0 |
| Maximum objective difference | 0 |
| Winner index, zero-based | 9 on both frames |
| Shared base states | 10 |
| Valid point instances | 7,455 |
| Base generation elapsed | 1.300015 s |
| Worker task elapsed | 2.845744 s |
| Peak resident memory | 606,592 KiB |

Environment recorded by the worker included Intel Xeon CPU at 2.20 GHz, Python 3.13.18, NumPy 2.1.3, SciPy 1.16.3, OpenCV 4.14.0, PyTorch 2.11.0+cpu and Py-BOBYQA 1.5.0. This sample does not measure end-to-end latency or the effect of any policy.

[Registration and recovery](README.md) · [Expected coverage](coverage_expected.json) · [Read-only reconciliation](readback11.py) · [Offline tables and figures](deliver11.py)

Private snapshot `s3://ocamo-research/projects/ocamo/sparse-geometric-response/ABC-v1.1/HANDOFF_85756b91818f.json` has SHA-256 `85756b91818fa5c27aa3b434d71ce55dd389b7dae6a76c72be772a060b1bb641`. The two offline scripts were archived and independently read back. Run the delivery script only on an approved private analysis host after the full summary passes validation. It does not submit experiments. For live status use the latest independently verified CONTINUATION in the same prefix. Historical Test is locked. A, B and C still require scientific acceptance.
