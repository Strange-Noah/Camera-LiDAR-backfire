# SGR — Near/far margin decomposition

All 120 shared Banks and the five recovered Phase IV Validation 000 extensions were reconciled against existing feature-level Loss. The identity is Δ_trunc − Δ_full = −D + h_near − h_far. D is the deleted weighted Loss difference (far minus near) at the full-optimal anchors. Both h terms are decreases under the same truncated objective. The split D_zero and D_nonzero uses exact zero response on all frozen GT-centered construction probes.

| Condition | Shared Banks | Strict far → near | D_zero favors near above tolerance, among flips | Median absolute D_nonzero among flips | Median h_near − h_far among flips | Separate h terms verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T2:0.05 | 120 | 9 | 7 | 114.079 | -39.5217 | 114 |
| T2:0.1 | 120 | 6 | 6 | 1.07501e-16 | -123.201 | 120 |
| T2:0.2 | 120 | 4 | 4 | 5.68006e-83 | -175.331 | 120 |
| T2:0.5 | 120 | 3 | 3 | 0 | -28.3065 | 120 |
| T2:1 | 120 | 0 | 0 | — | — | 120 |
| T4:0.01 | 120 | 9 | 8 | 283.242 | -272.467 | 19 |
| T5:0.01 | 120 | 11 | 8 | 340.337 | -336.721 | 30 |

The largest absolute identity residual across reported rows is 1.6371e-11 archived Loss units. When both anchors move, the additional readback measures both decreases directly from four existing candidate rows. No new physical evaluation is used.

The raw absolute margins reflect retained weight mass as well as geometry. The scale-invariant gap divides the signed margin by the sum of the absolute near and far optimal Losses, when nonzero. This is a diagnostic and leaves the frozen winner, margin and tie rules intact. The five matched archived expansions for T4/T5 remain a one-trajectory result.

- R2 `s3://ocamo-research/projects/ocamo/sparse-geometric-response/SGR_MARGIN_IDENTITY_2960a90a54eb.json`
- SHA-256 `2960a90a54eb9900bf0786b1d69bedf724c923f0b134ea7886fedf9c13c42d28`
