# F4 recovery and parallel SGR development

Status: **development in progress; Historical Test locked**.

The fixed historical directions match SHA-256 `aaffc05d655b2a477706de3bb35527fac80e200cccc1c5ca107a3b1f4e494e86`. The publication version of frozen.json hashes to `802036cb10080f8398a4046db8f52d211835bb7596f03ca39dfebc04c9c1687d`. The earlier frozen input recovered from the migration archive matches the separately registered digest beginning `cb50c6e5e1be`. The recovered F4 local-status and inventory files also match their registered input hashes. The local copies of ACCEPTANCE and HANDOFF refer to the study, with different hashes from the older frozen inputs.

The migration index identified a predecessor executable that uses SciPy HiGHS and block slack variables. The frozen final configuration specifies a different numerical constraint and a Clarabel 0.11.1 second stage minimizing mean squared weights. We have not identified the final historical worker source. The public configuration and original packet-level certificates support a separate candidate reconstruction. The candidate uses independently scaled odd and even coefficients, caps weights in [0,4], enforces mean weight one, and retains gamma as a variable in the secondary stage with the floor at the primary optimum less 2e-6 times curvature scale. That last implementation choice requires comparison against archived secondary values and weights.

Forty matched Validation frame archives supplied 200 historical numerical certificates. At frame zero and delta 0.01°, the archived primary gamma is 1861.2177170975372 and the archived selected gamma is 1861.195466669262. The candidate batch is independently tracked. The history scope remains one Validation trajectory. See the [historical certificate receipt](s3://ocamo-research/projects/ocamo/sparse-geometric-response/F4_VALIDATION_TRACK0_HISTORICAL_CERTIFICATES_42fac1bd39e2.json).

## Independent subset trial

The independent Development batch reused five accepted shared banks from one Validation trajectory. Top 10% selection by current-pose Loss gave 2/5 bank successes for Subset Uniform at 0.5°, 5/5 for response-reconstruction QP, and 5/5 for the background-preserving QP control. These values measure the finite bank and the prescribed matched archive, with no new learned model. The QP is a separate numerical control.

On the same CPU, the full seven-candidate evaluation median was 18.51 ms. Top 10% evaluation alone took 11.63 ms, and 46.14 ms when charging the current-Loss selector and subset setup. These timings exclude descriptor generation, neural inference and the online clock. The trial provides no positive net timing result for this selector.

[Machine-readable pilot summary](SUBSET_DEVELOPMENT_SUMMARY.json) · [R2 independent readback](s3://ocamo-research/projects/ocamo/sparse-geometric-response/F4_DEVELOPMENT_READBACK_8279c8311852.json) · [R2 recovery and batch control](s3://ocamo-research/projects/ocamo/sparse-geometric-response/F4_RECOVERY_AND_DEVELOPMENT_CONTINUATION_8419edfe06ee.json)
