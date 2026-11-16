# Support Selection ablation

Status: completed on the two predefined nuScenes scenes.

The current objective recomputes positive-depth, in-image corner identities at every candidate rotation, including the optimizer's finite differences. All three arms use the existing range/intensity/gap corners, grayscale Canny, camera-local three-axis rotation and negative Gaussian sum (9 px, 10 nearest edges). Preselection is off for this diagnostic. The edge crop stays fixed.

| Arm | Corner identities |
|---|---|
| Current runtime | Recomputed from each candidate projection. |
| Fixed runtime | Chosen from the corrupted nominal pose only. For every normalized inward frustum plane, the signed distance must exceed the largest possible displacement of the point under a rotation of sqrt(3) degrees. The bound is 2 sin(radius/2) times the point norm. This guarantees visibility over the grid and may discard usable boundary points. |
| Clean oracle | Selected once at the clean transform. During candidate evaluation, even points projected just outside the image keep their identities and contribute distances to the same in-image edge tree. The run fails explicitly if any selected point goes behind the camera. This arm diagnoses support sensitivity and supplies no performance bound. |

Use the frozen previous evaluation scenes `01e4fcbe6e49483293ce45727152b36e` and `034dee1695304630b0692da8c1f153fc`, keyframe indices 0, 19, 39. For seeds 0 and 1, take both signs of the existing SHA-256-derived camera-local Gaussian perturbation (sigma 0.5° per axis). This gives 24 paired conditions. The same 125-point Cartesian grid uses −1°, −0.5°, 0°, 0.5°, +1° per axis. The exact inverse is evaluated separately from the grid.

Read endpoint preference, best-grid SO(3) residual and endpoint loss changes within each arm. Inspect per-corner means, retained counts and fractions, nominal/clean overlap, fixed/nominal retention, and median retained range. The count-normalized comparison is diagnostic and does not change the objective. A favorable score with more points alone cannot establish better alignment. The fixed runtime and oracle arms each compare identical corner IDs across candidates. The dynamic arm's count changes are part of its measured behavior.

The synthetic check confirms that the dynamic arm matches the frozen Gaussian objective at the clean endpoint and the conservative mask preserves IDs across the grid. Existing directional results used a different, minimal adapter. Those results cannot establish a runtime/oracle gap for the full-method objective.

After the authorized CPU has access to the original data and environment:

```sh
P=/workspace/staging/ocamo/venv-cpu/bin/python
D=/workspace/datasets/nuscenes-validation
"$P" -B ocamo/full_method/support_ablation.py --dataroot "$D" --output "$OUT/support"
```

Use a fresh output directory. The next stage consumes the resulting support.json. The online preselection comparison uses current runtime support in both arms unless separate online evidence shows a clear benefit from fixed support. Use the paired online outcomes alongside endpoint preference and retention to make that decision.

The same driver also replays each of the two genuine 40-frame sequences for all
three strategies and both signs/seeds with the existing optimizer. Fixed support
is fixed across candidates within an observation and reconstructed at each new
observation. Fixed-arm probes beyond the certified range or without usable support
end that trajectory with an explicit incomplete outcome. Report those outcomes
in the denominator and leave the optimizer update rule intact.


## Executed results

| Support | Correct endpoint preferred | Preferred after dividing by retained count | Mean best-grid SO(3) residual | Mean retained corners at zero / correct | Online improved / degraded / incomplete |
|---|---:|---:|---:|---:|---:|
| Dynamic runtime | 18/24 | 17/24 | 1.144° | 483.17 / 484.50 | 7 / 1 / 0 |
| Fixed runtime | 17/24 | 17/24 | 1.298° | 442.08 / 442.08 | 2 / 2 / 4 |
| Clean oracle | 18/24 | 18/24 | 1.107° | 484.50 / 484.50 | 4 / 4 / 0 |

For negative / positive perturbations respectively, correct-endpoint wins
were 9/12 and 9/12 for dynamic support, 6/12 and 11/12 for fixed runtime support,
and 8/12 and 10/12 for the oracle.

Nominal-to-clean dynamic support Jaccard overlap averaged 98.69%. Dynamic and
oracle endpoint decisions disagreed on two conditions. The conservative mask
retained 91.59% of nominal visible corners and raised mean retained median range
from 15.98 m to 16.64 m. Four fixed-runtime online trajectories in the second
scene exceeded the certified range during a probe, so their final errors are
unavailable. That is a feasibility limit of the tested fixed support design.

There is no substantial runtime-to-oracle advantage on these paired Gaussian
endpoint and grid measurements. The count-normalized comparison leaves only
a one-condition oracle advantage, and fixed runtime support does not improve
the comparison. Mean grid optima remain more than a degree from clean in all
arms, which points to loss-landscape problems on these observations. This small
test cannot determine their cause. Retain dynamic runtime support for both
preselection comparison arms.

[Paired objective and count metrics](followup/support-pairs.csv) ·
[Online trajectory outcomes](followup/support-online.csv).

Full candidate losses and per-frame online records are retained at
`/workspace/results/ocamo/2026-11-13-support-preselection/support/support.json`.
