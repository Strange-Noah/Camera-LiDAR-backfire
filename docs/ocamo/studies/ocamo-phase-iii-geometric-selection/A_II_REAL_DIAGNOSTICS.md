# Phase III · real-data nonlinear diagnostics and sufficient fitting

MLP used two width-128 ReLU hidden layers, fixed AdamW and 20 epochs, fixed batch size 1024 and the same hashed samples as the Ridge diagnostic. Normalization was fit on Train. Diagnostics used nine descriptors and six stated permutation controls.

| Input / control | Odd RMSE | Even RMSE | Cosine | Sign accuracy | Top 1% RMSE |
|---|---:|---:|---:|---:|---:|
| X0-direct | 1.42204 | 6.72818 | 0.00668104 | 0.530834 | 47.1934 |
| X0-frame | 1.41375 | 6.73266 | -0.000188567 | 0.502127 | 47.1799 |
| X0-frame-stratum | 1.42356 | 6.72755 | 0.00245912 | 0.499543 | 47.1839 |
| XJ+XV-direct | 1.41807 | 6.72965 | 0.00837803 | 0.528574 | 47.2138 |
| XJ-direct | 1.41782 | 6.72283 | 0.00941968 | 0.543353 | 47.1897 |
| XS+XJ-direct | 1.41726 | 6.72327 | 0.00978709 | 0.546874 | 47.1919 |
| XS+XV-direct | 1.41195 | 6.72458 | 0.00887692 | 0.535823 | 47.2002 |
| XS-direct | 1.41328 | 6.71962 | 0.0089274 | 0.542994 | 47.1833 |
| XV-direct | 1.41066 | 6.72165 | -0.00167584 | 0.471703 | 47.188 |
| Xnew-direct | 1.43267 | 6.73518 | 0.00634815 | 0.52535 | 47.2238 |
| Xnew-frame | 1.41445 | 6.73162 | -0.00117033 | 0.490245 | 47.1798 |
| Xnew-frame-stratum | 1.42784 | 6.73134 | 0.00386877 | 0.50607 | 47.1993 |
| Xphysics-direct | 1.4196 | 6.72974 | 0.00876007 | 0.529015 | 47.2155 |
| Xphysics-frame | 1.41219 | 6.72057 | -0.00248788 | 0.474728 | 47.1836 |
| Xphysics-frame-stratum | 1.41584 | 6.72386 | 0.00562141 | 0.51271 | 47.1976 |

Xphysics and Xnew have near-zero response-vector cosines (0.00876 and 0.00635). The physical descriptors slightly reduce odd/even error against Xnew with the matched budget. The permuted controls and the matching Ridge diagnostics constrain the interpretation. Keep Xnew for Stage A and reserve Xphysics for its requested matched descriptor follow-up.

## Complete-frame fitting

| Case | Frames | Parameters | First loss | Final loss | Final mean hard minimum | Median update seconds |
|---|---:|---:|---:|---:|---:|---:|
| 00-N0 | 1 | 16673 | 0.0305648 | 0.000163233 | -0.245946 | 0.00653 |
| 00-N1-large | 1 | 312961 | 0.030687 | 0.000494906 | -0.408156 | 0.13635 |
| 00-N1-medium | 1 | 90945 | 0.0306873 | 0.00107091 | -0.419131 | 0.04186 |
| 00-N2 | 1 | 563201 | 0.0321665 | 0.000380641 | -0.341092 | 0.14946 |
| 00-N3 | 1 | 51534 | 27.8963 | 3.74625 | — | 0.01573 |
| 00-free | 1 | 4929 | 0.0306939 | 0.011527 | -0.244851 | 0.00076 |
| 01-N0 | 1 | 16673 | 0.044014 | 0.000265011 | -0.236768 | 0.00585 |
| 01-N1-large | 1 | 312961 | 0.04398 | 0.00227404 | -1.33086 | 0.12403 |
| 01-N1-medium | 1 | 90945 | 0.0439954 | 0.00194563 | -1.37848 | 0.03833 |
| 01-N2 | 1 | 563201 | 0.0465732 | 0.000350535 | -0.349165 | 0.14522 |
| 01-N3 | 1 | 51534 | 27.3642 | 6.89255 | — | 0.02029 |
| 01-free | 1 | 5306 | 0.0439842 | 0.0161781 | -0.107197 | 0.00085 |
| 02-N0 | 1 | 16673 | 0.0521307 | 0.00496941 | -1.02434 | 0.00685 |
| 02-N1-large | 1 | 312961 | 0.0522021 | 0.00545326 | -1.28823 | 0.10221 |
| 02-N1-medium | 1 | 90945 | 0.0522065 | 0.0100121 | -1.5045 | 0.03504 |
| 02-N2 | 1 | 563201 | 0.0529348 | 0.00790237 | -1.44324 | 0.16294 |
| 02-N3 | 1 | 51534 | 6.58941 | 1.19685 | — | 0.01856 |
| 02-free | 1 | 4556 | 0.0522009 | 0.0222914 | -0.396505 | 0.00136 |
| 03-N0 | 5 | 16673 | 0.0531283 | 0.0016713 | -0.458287 | 0.03775 |
| 03-N1-large | 5 | 312961 | 0.0534345 | 0.00670639 | -1.79553 | 0.46653 |
| 03-N1-medium | 5 | 90945 | 0.053396 | 0.00414629 | -0.971548 | 0.18969 |
| 03-N2 | 5 | 563201 | 0.0518693 | 0.00320487 | -0.772522 | 0.50116 |
| 03-N3 | 5 | 51534 | 333.244 | 13.8715 | — | 0.07375 |
| 03-free | 5 | 22136 | 0.0534294 | 0.0179556 | -0.794236 | 0.00440 |
| 04-N0 | 40 | 16673 | 0.113359 | 0.0132352 | -1.76097 | 0.25646 |
| 04-N1-large | 40 | 312961 | 0.114149 | 0.0400632 | 0 | 3.74441 |
| 04-N1-medium | 40 | 90945 | 0.114313 | 0.0146346 | -1.80465 | 1.37379 |
| 04-N2 | 40 | 563201 | 0.0990508 | 0.0190024 | -1.87418 | 3.62813 |
| 04-N3 | 40 | 51534 | 2615.54 | 1597.79 | — | 0.51144 |
| 04-free | 40 | 185143 | 0.114261 | 0.0204012 | -0.731727 | 0.01929 |

All 30 cases completed 500 updates. N0 has the lowest 40-frame direct response error among the learned weight models. N1-medium outperforms N1-large on five and 40 frames at lower compute cost, so Stage A carries N1-medium as the capacity representative. N2 is retained as the collection-interaction control. The N1-large 40-frame final mean hard minimum is zero; the fitting receipt contains no gradient or saturation series, so projection collapse has not been established. Formal training logs gradients, projected mass residuals and saturation.

N3 predicts responses under its own loss, so its objective values cannot be ranked against R. Its full-track predicted-response LP yields a mean actual hard minimum of −2.105 on the true response. The Stage S archive links checkpoints and traces. The accepted exact M certificate remains in the original core archive, since the Stage S embedded exact-control field was empty. M certificates characterize the constrained local objective. Teacher quality follows the separate Validation landscape freeze.

[MLP results](results/real-execution/MLP_RESULTS.json) · [All Stage S traces and checkpoint SHA-256](results/real-execution/stage-s-recovered.jsonl.gz) · [Teacher freeze](A_I_FINAL_FREEZE.md) · [Formal Stage A source](deploy/formal_stage_a.py)
