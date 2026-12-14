# SGR IV · Completed session recovery

Historical Test locked. Phase III conditional. No new training or evaluation launched during recovery.

## Recovery ledger

Kaggle returned COMPLETE for learning, pollution, low-order and matched-ow. The last accepted matched subset covers 11 of 24 tracks. No learned Gate online receipt was found. The former SW track 006 remains artifact accepted with its historical provider version unverified. There are four Validation scenes. All values below concern development data.

## One matched epoch

The joint CPU run took 3215.47 seconds. One update per 40-frame training trajectory gave 84 updates, followed by 24 held-out Validation tracks (960 frames). Seed 20261127, AdamW 0.001, weight decay 0.01. Direct models started from scratch with shared initialization and zero weights for G2's three additional channels. The hard W0 projection and full F4 row were retained. Xnew already contains the relevant pose gradient in XJ. G2 tests duplicate input, so it cannot isolate novel information. Relative response near one alone does not establish a mechanism of collapse.

|Model|Parameters|Mean R loss|Weight MAE|Relative response error|
|---|---:|---:|---:|---:|
|G0|563201|0.05685806|0.79450515|0.99999838|
|G2|563585|0.05685775|0.80615995|0.99999605|

## Learned Gate scores

F1 uses nearest residual, depth, edge gap and invalidity. F2 adds image gradient, F3 adds pose gradient. Linear BCE and MLP use positive-class reweighting. Rank uses top-k versus next-k paired softplus. Equal support sizes make precision equal to recall. Relative and aligned errors reference the same-size uniform T2 response. These are cached feature evaluations. They do not measure legal online recovery. F1 requires the 11th neighbor to compute its gap.

|Model|%|Recall|MassRecall|Absolute error|Relative error|Cosine|Aligned error|
|---|---:|---:|---:|---:|---:|---:|---:|
|F1BCE|2.5|0.01078|0.01080|0.71507|1.00706|0.00026|0.94604|
|F1BCE|5|0.19136|0.14428|0.88981|0.98287|0.16746|0.92345|
|F1MLP|2.5|0.16999|0.16385|0.71966|1.21208|0.11016|0.90673|
|F1MLP|5|0.43300|0.46235|0.81297|1.10493|0.28957|0.83786|
|F1rank|2.5|0.27781|0.26861|0.71158|1.25709|0.19043|0.87991|
|F1rank|5|0.51223|0.47452|0.84667|0.92941|0.33648|0.84061|
|F2BCE|2.5|0.18388|0.17582|0.69974|1.05099|0.14857|0.91157|
|F2BCE|5|0.14042|0.15033|0.88379|1.04895|0.14574|0.89574|
|F2MLP|2.5|0.29059|0.28470|0.68956|1.05413|0.22432|0.88437|
|F2MLP|5|0.51422|0.52213|0.82462|0.97465|0.32961|0.83511|
|F2rank|2.5|0.05812|0.05971|0.71006|0.99084|0.09870|0.92795|
|F2rank|5|0.07309|0.06442|0.90547|1.05369|0.09761|0.91961|
|F3BCE|2.5|0.20545|0.20271|0.70739|1.02620|0.19799|0.89910|
|F3BCE|5|0.33048|0.34080|0.86544|1.09337|0.21165|0.87624|
|F3MLP|2.5|0.27080|0.26166|0.70204|1.17597|0.20741|0.88308|
|F3MLP|5|0.47314|0.51626|0.82031|1.07595|0.30167|0.83704|
|F3rank|2.5|0.25340|0.25303|0.71206|1.01647|0.23675|0.88352|
|F3rank|5|0.40782|0.40628|0.83228|1.09887|0.21810|0.86899|

## Oracle support pollution

Four trajectories, one per scene. A1 highest, A2 random, A3 lowest retained importance. B1 global random, B2 visible random, B3 outside-support Current Loss hard negatives. The table gives mean realized purity after rounding, trajectories confirmed, maintained, and mean final degrees. The 100% reference uses the prior OU runs. A single precision cutoff is unsupported. At 5% support and 50% target purity A2B1 retains recovery on all four, A2B3 on one.

|%|Strategy|Target|Actual|Confirmed|Maintained|Final °|Mean calls|
|---|---|---:|---:|---:|---:|---:|---:|
|2.5|A1B1|0.25|0.2502|1|0|5.2073|480.00|
|2.5|A1B1|0.5|0.5002|2|1|5.3807|480.00|
|2.5|A1B1|0.75|0.7498|4|4|0.0846|480.00|
|2.5|A1B1|0.9|0.9003|3|3|2.0038|480.00|
|2.5|A2B1|0.25|0.2502|2|1|4.7345|480.00|
|2.5|A2B1|0.5|0.5002|3|2|4.0612|480.00|
|2.5|A2B1|0.75|0.7498|4|4|0.1471|480.00|
|2.5|A2B1|0.9|0.9003|4|4|0.1049|480.00|
|2.5|A3B1|0.5|0.5002|4|1|2.7857|480.00|
|2.5|A1B2|0.25|0.2502|1|0|9.9139|480.00|
|2.5|A1B2|0.5|0.5002|3|1|5.8814|480.00|
|2.5|A1B2|0.75|0.7498|3|3|4.4414|480.00|
|2.5|A1B2|0.9|0.9003|4|4|0.1210|480.00|
|2.5|A1B3|0.25|0.2502|1|1|5.9378|480.00|
|2.5|A1B3|0.5|0.5002|1|1|4.3229|480.00|
|2.5|A1B3|0.75|0.7498|4|4|0.1128|480.00|
|2.5|A1B3|0.9|0.9003|4|4|0.0649|480.00|
|2.5|A2B3|0.25|0.2502|1|1|6.4495|480.00|
|2.5|A2B3|0.5|0.5002|1|1|3.6175|480.00|
|2.5|A2B3|0.75|0.7498|4|4|0.1054|480.00|
|2.5|A2B3|0.9|0.9003|4|4|0.1418|480.00|
|5|A1B1|0.25|0.2500|3|0|7.1371|480.00|
|5|A1B1|0.5|0.4998|4|3|0.0929|480.00|
|5|A1B1|0.75|0.7500|4|4|0.0476|480.00|
|5|A1B1|0.9|0.8999|4|4|0.0408|480.00|
|5|A2B1|0.25|0.2500|3|0|5.4072|480.00|
|5|A2B1|0.5|0.4998|4|4|0.1390|480.00|
|5|A2B1|0.75|0.7500|4|4|0.0627|480.00|
|5|A2B1|0.9|0.8999|4|4|0.0473|480.00|
|5|A3B1|0.5|0.4998|4|3|0.4933|480.00|
|5|A1B2|0.25|0.2500|0|0|18.4279|480.00|
|5|A1B2|0.5|0.4998|3|1|4.0065|480.00|
|5|A1B2|0.75|0.7500|3|3|1.9029|480.00|
|5|A1B2|0.9|0.8999|4|4|0.0447|480.00|
|5|A1B3|0.25|0.2500|1|0|3.1715|480.00|
|5|A1B3|0.5|0.4998|1|1|3.6938|480.00|
|5|A1B3|0.75|0.7500|4|4|0.0367|480.00|
|5|A1B3|0.9|0.8999|4|4|0.0395|480.00|
|5|A2B3|0.25|0.2500|2|1|2.5310|480.00|
|5|A2B3|0.5|0.4998|1|1|3.3747|480.00|
|5|A2B3|0.75|0.7500|4|4|0.0642|480.00|
|5|A2B3|0.9|0.8999|4|4|0.0340|480.00|

## Low-order direct scores

Four tracks, 160 initial poses, 2.5% support online. One descriptor KD-tree call. Milliseconds for input-ready construction are the median across four per-track medians including sorting and compaction. Sensor preparation and building the tree are excluded. All use exact 10-NN for the selected Loss. Only the 10-NN pose score confirmed once and subsequently relapsed. No learned Gate was used.

|Score|k|Slot ms|Build ms|Confirmed|Maintained|Final °|Mean calls|
|---|---:|---:|---:|---:|---:|---:|---:|
|loss|10|23.165933|11.839|0|0|6.7040|324.00|
|loss|10|50.000000|11.790|0|0|6.6226|702.00|
|image|1|23.165933|11.173|0|0|9.3835|337.25|
|image|1|50.000000|11.031|0|0|11.0412|708.00|
|image|3|23.165933|11.223|0|0|9.9389|337.50|
|image|3|50.000000|11.494|0|0|8.5948|693.25|
|image|5|23.165933|11.488|0|0|5.8959|328.75|
|image|5|50.000000|11.445|0|0|13.1769|692.75|
|image|10|23.165933|12.294|0|0|8.8491|317.75|
|image|10|50.000000|11.974|0|0|6.0483|679.50|
|pose|3|23.165933|11.456|0|0|5.6495|331.25|
|pose|3|50.000000|11.552|0|0|6.5562|690.75|
|pose|10|23.165933|12.237|1|0|5.1043|312.50|
|pose|10|50.000000|12.163|0|0|4.3868|685.25|
|region|3|23.165933|11.983|0|0|15.4689|324.00|
|region|3|50.000000|12.215|0|0|12.9604|690.00|

## Same implementation sensitivity check

Each OW support digest and ordered feature identity was checked against OU. Only 11 tracks have both versions. The remaining 13 are missing. The table reports descriptive geometry and separates CPU matches. No population test is repeated here. An arm-specific outlier can dominate the mean.

|ms|Track|CPU match|OW final °|OU final °|OW maintained|OU maintained|
|---:|---:|---|---:|---:|---:|---:|
|23.165933|000|False|0.0274|0.0269|1|1|
|23.165933|001|True|0.0402|0.0215|1|1|
|23.165933|012|True|0.0264|0.0298|1|1|
|23.165933|018|False|0.0909|0.0500|1|1|
|23.165933|002|True|0.0721|0.0902|1|1|
|23.165933|003|False|0.0083|0.0097|1|1|
|23.165933|004|True|0.0260|0.0141|1|1|
|23.165933|005|False|0.0454|0.1122|1|1|
|23.165933|006|True|0.0431|0.0748|1|1|
|23.165933|007|True|0.0231|0.0829|1|1|
|23.165933|008|True|0.1998|8.7970|0|0|
|50.000000|000|False|0.0274|0.0289|1|1|
|50.000000|001|True|0.0250|0.0323|1|1|
|50.000000|012|True|0.0244|0.0231|1|1|
|50.000000|018|False|0.1442|0.1166|1|1|
|50.000000|002|True|0.0196|0.0151|1|1|
|50.000000|003|False|0.0091|0.0111|1|1|
|50.000000|004|True|0.0060|0.0258|1|1|
|50.000000|005|False|0.0716|0.0564|1|1|
|50.000000|006|True|0.0721|0.0139|1|1|
|50.000000|007|True|0.0331|0.0304|1|1|
|50.000000|008|True|11.4510|4.1973|0|0|

[Population and frozen bounds](SGR_EXTREME_SPARSITY_POPULATION_VALIDATION.md) · [Paired differences](SGR_IV_PAIRED_TRAJECTORIES.csv)
## Recovery index

Authorized project R2 read access required. Read the JSON index and verify each referenced object against its recorded SHA-256 before use.

`s3://ocamo-research/projects/ocamo/sparse-geometric-response/SGR_IV_SESSION_RECOVERY_INDEX_443898e6bd50.json`

SHA-256 `443898e6bd503f8dd582d996ec9cf31435e28b48793d208eda2d972e8f13b3ee`
