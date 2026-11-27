# OCaMo optimization research foundation

The foundation keeps the original SGDSchaul update and right camera-local rotation convention. It exposes Original and frozen numerical Oracle frame objectives and an input boundary for future Conditional weights. It leaves improved optimizers for future work.

- `objective.py` reuses the accepted OCaMo projection and Original kernel. The weighted path uses the same ten-neighbor Gaussian with a 9 px denominator scale and fixed per-feature aggregation. No per-frame feature-count normalization is introduced. Archive term reuse requires exact candidate coordinates and identical feature IDs. Prefixes average frame losses over observed timestamps.
- `online.py` calls the unchanged `PaperTracker.update` with a seven-evaluation budget. Alternative optimizers implement the same observed-objective interface. Evaluation records distinguish current and cumulative objectives, numerical calls, logical frame calls, physical kernel evaluations and cached reads. It records the accepted state, best evaluated state per scope, and wall and process time.
- `evaluation.py` selects an empirical reference by cumulative loss among supplied candidate rotations. It records A (distance to reference), B (reference error), C (candidate error), G (signed loss gap), and GT-assisted provenance. A and B are distances on SO(3) and are not additive components. GT and any candidate provenance involving GT remain offline. Online code receives neither GT nor future observations.
- For future studies, feed the existing Ceiling II Powell candidate records and archived online candidates into the offline reference path. The foundation does not run Powell automatically or add a new optimizer. A higher-quality numerical bank can improve the empirical reference.

## Smoke evidence

The synthetic 12-frame smoke and a frozen 40-observation archived nuScenes trajectory passed. Original reproduced the unwrapped accepted tracker step-for-step for those frame inputs. Uniform-weight kernel differences were at most 4.55 × 10⁻¹³. Oracle association matched the archived weighted GT value on all 40 frames at absolute tolerance 2 × 10⁻⁸ in an offline-only parity test. The frozen trace had 30 updates under each objective in this bounded check. The archive replay used 1,220 logical frame calls, 349 physical kernel calls and 871 cached reads including final offline checks. Attempts to use a future prefix, duplicate an observation, or reorder feature IDs were rejected. The smoke does not measure cohort-level optimizer quality.

Run the dependency-light smoke with Python 3.10+, NumPy and SciPy from the repository root:

```sh
python -B -m ocamo.optimization.smoke
```

For the optional one-trajectory archive parity check, use the existing Global Gate prepared JSON and the original nuScenes oracle packet root:

```sh
python -B -m ocamo.optimization.smoke \
  --prepared "$PREPARED_GATE_JSON" --archive-root "$ORACLE_NUSCENES_ROOT" --oracle-row 6
```

The numerical Oracle is the frozen privileged reference at δ=0.01°. The smoke reads clean rotation only in its offline archive validation before yielding observation inputs to the optimizer. The reproducibility packet is required only for this second command. No new sweep, training, inference or paid computation ran.

- [Published full-method baseline](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/85f489a840a65bacbbe139b9781fc062faac58e0/docs/ocamo/FULL_METHOD.md)
