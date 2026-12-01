# OCaMo Ceiling · Phase III

The study separates geometric teacher optimization (A-I) from the observable joint feature-selection problem (A-II). This archive records source, synthetic numerical acceptance, and readiness limits. Formal real experiments have not run.

- [Frozen protocol](PROTOCOL.md) · [machine configuration](CONFIG.json) · [population manifest](POPULATION_MANIFEST.json).
- [A-I report](LINE_A_I_REPORT.md) · [finite landscape benchmark](LANDSCAPE_BENCHMARK.md) · [A-II report](LINE_A_II_REPORT.md) · [scientific summary](SCIENTIFIC_SUMMARY.md).
- [Implementation](phase_iii/) · [tests](tests/) · [synthetic ground truth and curves](results/) · [acceptance](ACCEPTANCE.json).
- [Resource admission](RESOURCE_PLAN.md) · [recovery](RECOVERY.md) · [handoff](HANDOFF.md) · [public file digests](MANIFEST.json).

For the scope measured here, install [synthetic requirements](requirements-synthetic.txt) and run:

```sh
python -B -m pytest -q -p no:cacheprovider tests
python -B -m phase_iii.synthetic /tmp/ocamo-phase-iii-ground-truth.jsonl.gz
python -B -m phase_iii.synthetic_models /tmp/ocamo-phase-iii-model-cases.jsonl.gz
```

The synthetic macOS dependency versions document this test run. They are not the cloud parity receipt. The approved Linux Phase II source and environment are the starting point for cloud integration. Phase II A Test is isolated from Line B and is excluded from Phase III model selection.

### Actual-data admission

Follow the [real execution and recovery](REAL_EXECUTION.md), including the additional [source and admission evidence](results/real-admission/). The introduction above refers to the original preparation checkpoint.
