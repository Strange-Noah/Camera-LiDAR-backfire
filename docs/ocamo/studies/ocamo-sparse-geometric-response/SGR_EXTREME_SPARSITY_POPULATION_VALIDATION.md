# SGR IV · Population Validation and selection–weight decoupling

Historical Test locked. Development evidence only. This snapshot combines 24 Validation tracks, six per scene, four scenes and 960 frame observations per full condition. Reused historical artifacts were independently read and SHA-256 checked. New SW traces cover 732 trajectory–condition cells. Recovery requires five consecutive fresh estimates within 1°. Maintenance counts confirmed trajectories with no later fresh error above 1° over the whole population. Post-confirmation support includes zero where appropriate. Twelve is a per-frame cap. Times in seconds, errors in degrees.

## Recovery and retention

The T2 support is privileged. OW uses raw Oracle weights. OU assigns one to every retained feature. The full OU reference uses all features under BOBYQA. MU is a scale diagnostic on four representative trajectories. These are optimizer comparisons with prepared inputs. Prep boundaries and CPUs differ across source queues. No uniform-hardware speedup claim is made.

| Arm | % | Budget | n | Confirm | Maintain | Post fresh min / median | Final | Trace mean | Restricted time | Mean calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
|OW|100|12 calls|24|22|20|19 / 31.5|1.5730|1.7967|5.697|480.00|
|OW|100|23.165933 ms|24|18|11|1 / 30.0|1.6596|1.9973|9.548|350.46|
|OW|100|50 ms|24|24|21|12 / 32.0|0.0137|0.6123|4.573|625.54|
|OW|10|12 calls|24|24|22|10 / 29.5|0.1752|0.8862|5.430|480.00|
|OW|10|23.165933 ms|24|20|17|12 / 29.0|0.9699|1.6947|8.612|359.96|
|OW|10|50 ms|24|24|22|17 / 33.5|0.2459|0.5530|3.822|687.92|
|OW|5|12 calls|24|23|22|16 / 31|0.1019|1.0109|5.279|480.00|
|OW|5|23.165933 ms|24|24|23|6 / 28.5|0.1255|0.9789|6.128|444.50|
|OW|5|50 ms|24|24|23|22 / 32.0|0.0133|0.7071|4.083|821.04|
|OW|2.5|12 calls|24|24|23|4 / 28.0|0.3117|1.2138|6.681|480.00|
|OW|2.5|23.165933 ms|24|24|22|6 / 28.5|0.2632|1.1556|6.403|523.75|
|OW|2.5|50 ms|24|24|23|12 / 31.0|0.3757|0.9395|4.709|888.29|
|OW|1.25|12 calls|24|18|12|15 / 26.5|2.0699|2.4469|9.675|480.00|
|OW|1.25|23.165933 ms|24|20|13|13 / 28.0|1.9614|2.0519|8.012|540.29|
|OW|1.25|50 ms|24|24|13|14 / 31.0|1.4725|1.3039|5.328|898.79|
|OW|1|12 calls|24|17|9|9 / 27|3.3522|3.0522|10.559|480.00|
|OW|1|23.165933 ms|24|17|9|4 / 28|3.9751|3.4009|10.872|547.08|
|OW|1|50 ms|24|20|9|15 / 25.0|2.7446|2.7790|8.695|909.17|
|OW|0.625|12 calls|24|14|4|7 / 25.0|4.5434|4.2129|12.043|480.00|
|OW|0.625|23.165933 ms|24|11|3|0 / 20|5.6832|5.3699|14.631|562.38|
|OW|0.625|50 ms|24|15|2|12 / 27|4.3857|4.1593|11.442|946.12|
|OU|100|12 calls|24|5|0|20 / 29|11.4636|10.5630|16.551|480.00|
|OU|100|23.165933 ms|24|3|0|22 / 23|9.8198|9.1121|17.791|330.83|
|OU|100|50 ms|24|5|0|21 / 33|10.6829|10.0638|16.238|580.25|
|OU|10|12 calls|24|10|3|14 / 27.5|4.1478|3.9462|14.117|480.00|
|OU|10|23.165933 ms|24|9|3|1 / 23|3.6907|4.0430|15.238|362.75|
|OU|10|50 ms|24|13|3|2 / 32|3.4466|3.6663|12.333|640.46|
|OU|5|12 calls|24|21|13|4 / 30|1.3518|1.9103|7.344|480.00|
|OU|5|23.165933 ms|24|21|13|11 / 29|1.6752|2.0157|7.954|439.38|
|OU|5|50 ms|24|22|12|11 / 29.5|1.1507|1.7123|6.423|772.92|
|OU|2.5|12 calls|24|22|20|6 / 29.5|0.6885|1.3103|6.850|480.00|
|OU|2.5|23.165933 ms|24|23|20|7 / 29|0.6598|1.4529|7.130|509.83|
|OU|2.5|50 ms|24|24|22|16 / 31.5|0.2035|0.7924|4.605|864.58|
|OU|1.25|12 calls|24|16|12|11 / 29.0|2.1942|2.9597|10.384|480.00|
|OU|1.25|23.165933 ms|24|20|14|0 / 26.5|1.8442|2.4883|9.084|544.00|
|OU|1.25|50 ms|24|23|14|6 / 30|1.3696|1.5467|6.369|909.92|
|OU|1|12 calls|24|16|6|6 / 25.5|3.3194|3.4878|11.319|480.00|
|OU|1|23.165933 ms|24|14|10|6 / 24.5|3.1289|3.6588|12.134|552.83|
|OU|1|50 ms|24|22|13|12 / 28.5|2.4179|2.6131|7.419|919.50|
|OU|0.625|12 calls|24|16|3|7 / 24.0|5.7323|4.4444|11.471|480.00|
|OU|0.625|23.165933 ms|24|11|3|17 / 26|7.2171|5.0512|13.473|567.42|
|OU|0.625|50 ms|24|14|3|5 / 26.0|5.8027|5.1983|12.177|958.42|
|MU|10|12 calls|4|3|3|30 / 30|2.6445|2.6265|7.837|480.00|
|MU|10|23.165933 ms|4|3|2|26 / 29|2.2122|2.3204|8.836|376.25|
|MU|10|50 ms|4|3|2|31 / 33|2.0461|2.5739|7.110|667.75|
|MU|5|12 calls|4|4|4|19 / 33.5|0.0308|1.0486|4.472|480.00|
|MU|5|23.165933 ms|4|4|4|28 / 33.0|0.0347|0.5158|3.458|481.50|
|MU|5|50 ms|4|4|4|30 / 33.5|0.0206|0.4142|3.107|841.00|
|MU|2.5|12 calls|4|4|4|19 / 24.5|0.0750|1.4409|6.854|480.00|
|MU|2.5|23.165933 ms|4|4|4|22 / 26.5|0.0994|1.2394|5.977|542.75|
|MU|2.5|50 ms|4|4|4|25 / 30.0|0.0505|0.9615|4.634|921.25|
|MU|1.25|12 calls|4|3|2|5 / 6|4.8068|4.4209|14.086|480.00|
|MU|1.25|23.165933 ms|4|2|1|23 / 27.5|5.5903|4.6255|12.571|570.50|
|MU|1.25|50 ms|4|3|2|20 / 26|6.0299|4.7502|10.110|975.75|
|MU|1|12 calls|4|2|1|5 / 14.5|5.7927|5.4995|15.845|480.00|
|MU|1|23.165933 ms|4|3|1|2 / 28|4.2111|4.3479|11.838|589.00|
|MU|1|50 ms|4|3|2|26 / 29|4.3178|3.6104|8.599|982.25|
|MU|0.625|12 calls|4|2|0|19 / 25.0|7.5915|5.2231|13.220|480.00|
|MU|0.625|23.165933 ms|4|3|1|14 / 16|5.5515|4.5767|11.841|596.00|
|MU|0.625|50 ms|4|0|0|NA|7.2277|7.7176|19.387|1018.75|


## Frozen comparisons

OW references Full OW. OU references OW at identical nominal retention. Paired hierarchical bootstrap with 10,000 replicates and seed 1213 resamples scenes then trajectories within the same sampled scene. Equal scene weighting coincides with the raw mean here. Recovery loss equals reference minus candidate, final error increase equals candidate minus reference. Both one-sided 95% upper bounds must pass (0.05 and 0.1°). Bounds are population statistics. A pass does not establish robustness to hardware changes, long-term stability or a legal deployment. Same CPU counts match recorded model names only.

|Arm|%|Budget|Recovery loss UCB|Error UCB|Bounds|Same CPU pairs|
|---|---:|---|---:|---:|---|---:|
|OU|0.625|23.165933 ms|0.29167|4.50349|INSUFFICIENT|23/24|
|OU|0.625|50.0 ms|0.25000|3.50347|INSUFFICIENT|23/24|
|OU|0.625|12 calls|0.20833|4.02684|INSUFFICIENT|23/24|
|OU|1|23.165933 ms|0.37500|0.74289|INSUFFICIENT|23/24|
|OU|1|50.0 ms|0.00000|1.64650|INSUFFICIENT|23/24|
|OU|1|12 calls|0.29167|2.26117|INSUFFICIENT|23/24|
|OU|1.25|23.165933 ms|0.29167|2.02232|INSUFFICIENT|23/24|
|OU|1.25|50.0 ms|0.12500|0.76573|INSUFFICIENT|23/24|
|OU|1.25|12 calls|0.33333|1.24615|INSUFFICIENT|23/24|
|OU|2.5|23.165933 ms|0.12500|0.97912|INSUFFICIENT|21/24|
|OU|2.5|50.0 ms|0.00000|0.00761|PASS|21/24|
|OU|2.5|12 calls|0.25000|1.10090|INSUFFICIENT|21/24|
|OU|5|23.165933 ms|0.29167|3.23521|INSUFFICIENT|22/24|
|OU|5|50.0 ms|0.20833|2.16624|INSUFFICIENT|21/24|
|OU|5|12 calls|0.29167|2.36690|INSUFFICIENT|21/24|
|OU|10|23.165933 ms|0.70833|3.75018|INSUFFICIENT|22/24|
|OU|10|50.0 ms|0.70833|4.57665|INSUFFICIENT|21/24|
|OU|10|12 calls|0.83333|6.43630|INSUFFICIENT|21/24|
|OW|0.625|23.165933 ms|0.54167|6.86137|INSUFFICIENT|21/24|
|OW|0.625|50.0 ms|0.54167|6.41330|INSUFFICIENT|22/24|
|OW|0.625|12 calls|0.58333|6.07197|INSUFFICIENT|22/24|
|OW|1|23.165933 ms|0.33333|4.29451|INSUFFICIENT|21/24|
|OW|1|50.0 ms|0.37500|5.22641|INSUFFICIENT|22/24|
|OW|1|12 calls|0.41667|3.94172|INSUFFICIENT|22/24|
|OW|1.25|23.165933 ms|0.12500|2.52911|INSUFFICIENT|21/24|
|OW|1.25|50.0 ms|0.00000|2.54528|INSUFFICIENT|22/24|
|OW|1.25|12 calls|0.37500|3.15156|INSUFFICIENT|22/24|
|OW|2.5|23.165933 ms|-0.08333|-0.71350|PASS|19/24|
|OW|2.5|50.0 ms|0.00000|1.38262|INSUFFICIENT|24/24|
|OW|2.5|12 calls|0.00000|0.02820|PASS|24/24|
|OW|5|23.165933 ms|-0.08333|-0.73178|PASS|22/24|
|OW|5|50.0 ms|0.00000|0.00581|PASS|24/24|
|OW|5|12 calls|0.12500|0.16581|INSUFFICIENT|24/24|
|OW|10|23.165933 ms|0.08333|-0.28007|INSUFFICIENT|20/24|
|OW|10|50.0 ms|0.00000|0.85697|INSUFFICIENT|24/24|
|OW|10|12 calls|0.00000|0.00168|PASS|24/24|

OU 2.5% at 50 ms is the only OU condition passing the two bounds. All 24 confirm, 22 maintain. After confirmation the minimum fresh follow-up is 16 outputs. Its mean final error advantage over OW concentrates in a single scene. The four scene differences are +0.0064°, −0.6992°, +0.0019°, +0.0021°. Three pairs differ in recorded CPU. A separate matched implementation check is pending. The 2.5% OW comparison against Full OW fails at 50 ms, so the OU comparison cannot establish equivalence to Full OW. The 1.25% OW result at 50 ms confirms on 24 yet maintains on only 13. No minimum legal support size has been established.

## Four-scene joint query pilot

Q1 uses 2.5% for coarse search, Q2 and Q3 use 1.25%, Q5 applies bounded early exit. Verification uses the exact 2.5% objective. Each arm has four trajectories. A rejection count cannot establish a time saving.

|Arm|ms|Confirm|Maintain|Final|Coarse calls|Verify calls|Early exits|
|---|---:|---:|---:|---:|---:|---:|---:|
|OUQ1_k3_exact4|23.165933|3|3|1.4913|383.75|169|0|
|OUQ1_k3_exact4|50.000000|4|4|0.0548|630.75|184.75|0|
|OUQ1_k5_exact4|23.165933|3|3|4.9969|380.25|168.75|0|
|OUQ1_k5_exact4|50.000000|4|4|0.0548|618.5|181.75|0|
|OUQ2_k10_exact4|23.165933|2|2|4.3194|397.5|174.5|0|
|OUQ2_k10_exact4|50.000000|4|4|0.1422|631.25|192|0|
|OUQ3_k3_exact4|23.165933|4|4|0.1133|406|167.25|0|
|OUQ3_k3_exact4|50.000000|4|4|0.0843|665.5|193.75|0|
|OUQ5_k3_exact4|23.165933|3|3|2.1731|390.5|169|0.75|
|OUQ5_k3_exact4|50.000000|4|4|0.0550|632|185|0|
|OWQ1_k3_exact4|23.165933|4|4|0.1316|389|165.5|0|
|OWQ1_k3_exact4|50.000000|4|4|0.0802|613.5|181.5|0|
|OWQ1_k5_exact4|23.165933|3|3|3.1344|385.75|167.25|0|
|OWQ1_k5_exact4|50.000000|4|4|0.0635|615.5|182.5|0|
|OWQ2_k10_exact4|23.165933|3|3|0.6648|398.25|168.75|0|
|OWQ2_k10_exact4|50.000000|4|4|0.1074|626.75|186.25|0|
|OWQ3_k3_exact4|23.165933|3|3|5.1114|405.5|171.5|0|
|OWQ3_k3_exact4|50.000000|3|3|0.5517|641.75|194|0|
|OWQ5_k3_exact4|23.165933|3|3|3.1284|387.5|169.75|0.25|
|OWQ5_k3_exact4|50.000000|4|4|0.0634|617|184.75|0|

The four-trajectory OU Q3 pilot maintains all four at both budgets. This does not demonstrate improvement over exact 2.5% on those same tracks. Historic 006 is ARTIFACT_ACCEPTED / PROVIDER_TERMINAL_STATE_UNVERIFIED. All other latest queried notebook slugs in the recovered set returned COMPLETE. Numeric Kaggle quota was unavailable.

## Evidence

Use authorized private access under `s3://ocamo-research/projects/ocamo/sparse-geometric-response/`. Verify SHA-256 before following each reference. The paired record includes the reduction program, paired values, scene identifiers by ordinal, 95% intervals and CPU strata. The raw receipt index includes source keys and hashes. Missing instrumentation is null.

- `SGR_IV_SESSION_RECOVERY_AND_QUEUE_STATUS_ba74c89df9c6.json` · `ba74c89df9c6f4866625ab3555b06d15fe0f377c71a861e203adee5eeda75b1d`
- `SGR_IV_MATCHED_CORE_78abc239337f.json` · `78abc239337fb54129a3170d13514ff0c885d6efa61e9dab4eafff6248b827f5`
- `SGR_IV_ES_SW_PAIRED_62030ba95ad2.json` · `62030ba95ad240f0898771026d65655afe0f679d3305a791020213015a8414a2`

[Prior criteria](SGR_REFINEMENT_IV_VALIDATION_PROGRESS.md) · [Pilot](SGR_IV_REPRESENTATIVE_SUPPORT.md)