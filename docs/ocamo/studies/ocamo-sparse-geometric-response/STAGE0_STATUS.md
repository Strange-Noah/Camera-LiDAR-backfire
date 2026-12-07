# SGR Stage 0 recovery and parity

Status: **STAGE_0_PARTIAL / HISTORICAL_TEST_LOCKED**.

The bounded pilot used the first trajectory of the frozen Validation population and all five accepted Phase IV Validation banks for that trajectory, at frames 0, 9, 19, 29, and 39. The independent R2 readback verifies feature identity alignment, cached Numerical Oracle bank rescoring, native Uniform loss against the original objective, direct physical subset rescoring, positive rescaling of the fixed-frame argmin, background mass identity, the net-response triangle bound, and feasibility and lower-bound scans on bounded LP/QP witnesses.

Observed Kaggle CPU cost on these five frames: 1.341 s median frame wall time, 0.025 s median combined local LP/QP, and 0.925 s median bounded geometric solve. Input restore was 560,512,048 bytes in 76.20 s. These data measure a five-frame engineering pilot. They exclude formal selector development, complete two-stage Numerical Oracle reconstruction, full online replay and full E4 end-to-end benchmark.

The saved Numerical Oracle weight vector and loss agreement were verified. Exact first-stage and secondary-objective reconstruction still requires the original F4 solver identity, configuration and certificate or a verified historical archive containing them. Independent extension, online and disjoint-split engineering gates remain pending. No Historical Test worker was launched.

[Protocol](PROTOCOL.md) · [Validation selector rules](VALIDATION_SELECTION.md) · [Independent pilot readback](s3://ocamo-research/projects/ocamo/sparse-geometric-response/STAGE0_PILOT_READBACK_3f53b9f2527d.json). SHA-256 of the pilot readback: `3f53b9f2527da4ae1410d69d52c060381080a71bf427763543faeba0986540b4`.
