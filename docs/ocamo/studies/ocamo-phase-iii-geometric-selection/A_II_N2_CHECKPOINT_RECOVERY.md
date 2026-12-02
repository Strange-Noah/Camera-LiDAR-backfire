# Phase III · Recovery from the collapsed N2 checkpoint

All four conditions start from the SHA-256 verified N2 epoch-2 parameters. Each of the three single-frame cases and the five-frame case restarts a fresh AdamW optimizer with learning rate 0.001 and weight decay 0.01. All arms use the formal checkpoint normalization, Xnew, original Oracle response target, fixed frame order and 100 updates. The smooth temperature is 1 and Wv uses the observable floor β=0.5. The frozen formal experiments run independently.

At η=1/L, 8/8 exact-zero score-gradient frame instances have nonzero weight-space projected-gradient mappings. All 8 of these recorded strict R decrease. The same file includes η=0.1/L. Here L=2‖P‖₂²/d is the R gradient Lipschitz constant and the mapping uses the W0 projection in float64.

| Condition | Update | Reactivated true features | True weight mass share | True score gradient L2 | R | True hard min | Held-out hard min | Held-out abs. strength | Held-out correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W0-hard | 0 | 0.000% | 0.000% | 0 | 0.0447331 | 0 | 0 | 0 | 0.000% |
| W0-hard | 100 | 0.000% | 0.000% | 0 | 0.0447331 | 0 | 0 | 0 | 0.000% |
| W0-smooth | 0 | 100.000% | 0.345% | 0.000468744 | 0.0445533 | -0.0250951 | -0.0484107 | 0.000317329 | 53.516% |
| W0-smooth | 100 | 100.000% | 21.799% | 5.42291e-05 | 0.00649991 | -1.18229 | -2.54116 | 0.0378028 | 80.586% |
| Wv-hard | 0 | 80.762% | 18.598% | 0.0115029 | 0.0506535 | -1.69976 | -3.2647 | 0.015693 | 51.914% |
| Wv-hard | 100 | 46.521% | 19.636% | 3.29897e-05 | 0.00529562 | -0.68245 | -1.54619 | 0.0379552 | 85.508% |
| Wv-smooth | 0 | 100.000% | 18.661% | 0.0105272 | 0.0507014 | -1.69624 | -3.25559 | 0.0156093 | 52.500% |
| Wv-smooth | 100 | 100.000% | 21.169% | 8.51519e-05 | 0.00446414 | -0.919211 | -2.00288 | 0.0388289 | 82.461% |

Update 0 evaluates the new projection on the unchanged checkpoint scores. Reactivation is the fraction of true-effective features that had W0-hard checkpoint weight at or below 1e-9 and whose current weight exceeds 1e-9. Each case is equally weighted after averaging its frames. The raw traces preserve absolute masses and all per-frame measurements.

W0-hard retains zero effective mass and zero parameter gradient across all 400 case updates. Every other condition reintroduces score gradients at the unchanged starting checkpoint and remains trainable through 100 updates. Wv-hard has the highest held-out correctness and the least-negative held-out hard minimum among the three active recovery conditions. Wv-smooth attains the lowest R. A 100% activation count under smooth projection can represent tiny weights: W0-smooth at update 0 carries only 0.345% true-effective weight mass. After 100 steps the three active conditions carry 19.64–21.80% true-effective mass and all three retain negative held-out hard minima. Reactivation and accurate imitation therefore coexist with remaining wrong-direction probes.

The original Oracle weight vector falls below the observable floor in 6/8 frame instances. Both Wv conditions retain the same response target. This weight-vector feasibility check leaves open whether a different feasible vector can match that response.

The three single-frame cases and one five-frame case are fixed Train mechanism controls. Their held-out probes reuse the same frames with different probes. The results characterize recovery from this checkpoint and leave formal Stage V selection to its frozen evaluation.

[Summary and paired contrasts](results/real-execution/n2-checkpoint-recovery/summary.json) · [All update curves](results/real-execution/n2-checkpoint-recovery/recovery-curves.png) · [Complete receipts](results/real-execution/n2-checkpoint-recovery/) · [Experiment source](deploy/n2_checkpoint_recovery.py)
