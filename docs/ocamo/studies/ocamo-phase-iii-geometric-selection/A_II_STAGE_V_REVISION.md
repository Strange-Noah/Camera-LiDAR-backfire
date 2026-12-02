# Phase III · Stage V revision

Stage A retains its original four architectures, training schedule and durable checkpoints. Once all four architectures finish Stage A and the prespecified shared Validation search is accepted, the best direct-weight reference and N2 enter the matched Stage V matrix. N2 epoch 2 exhibited exact-zero score gradients with measurable feasible descent in weight space. Its separate recovery study supports retaining N2 for the projection and domain comparison.

| Condition | Best direct-weight reference | N2 |
|---|---|---|
| W0 + hard | Reuse Stage A | Reuse Stage A |
| W0 + smooth | Matched training | Matched training |
| Wv + hard | Matched training | Matched training |
| Wv + smooth | Previously specified condition | Included when N2 is the selected reference |

Deduplicate by architecture and condition. Full-population comparisons use identical initialization within each architecture, an initially empty AdamW state, matched seed and track ordering, the frozen 30×84 update budget, Xnew, T1 and one R target (Pw_{
m Oracle}). Smooth projection uses the frozen 20-epoch annealing rule. Wv imposes (eta=0.5) using the observable mask. A label for a changed teacher target would identify a different comparison. The Stage V revision trains the matched conditions against the same Oracle response target and retains the previously computed Wv-R as separate numerical teacher evidence.

The original Oracle weight vector passes the Wv floor on **49/480** Train-pilot frames and fails on **431/480**. For these frames the floor is available in the accepted receipts. The Validation capsule lacks the per-frame floor needed for this vector classification. In both splits the Wv-R witness satisfies Wv. Its response imitation MSE is an upper bound on the best achievable MSE. The QP dual bound is zero on every frame, and all runs reached the iteration cap.

| Population | Feasible response MSE median | P95 | Maximum | Median gap |
|---|---:|---:|---:|---:|
| Train pilot, 480 frames | 5.990e-6 | 1.543e-5 | 4.095e-5 | 5.990e-6 |
| Validation, 960 frames | 7.698e-6 | 1.850e-5 | 9.482e-5 | 7.698e-6 |

On the 49 Train-pilot frames with a feasible Oracle weight vector, that vector is itself an exact response witness. For the remaining 431 Train-pilot frames and the 960 Validation frames, these receipts leave exact response reachability unresolved. When a subsequent decision needs an exact reachability classification, the appropriate feasibility problem is (Pw=Pw_{
m Oracle}), (mathbf1^	op w=N), (0le w_ile4), and (sum_{iin V_{
m obs}}w_ige0.5min(N,4|V_{
m obs}|)). A feasible witness needs residual checks in the frozen scaling. An infeasibility claim needs solver evidence. The common response target makes the current matched design independent of that classification.

Complete Validation and the 120 shared search banks govern selection. Flat response, ineffective mass and infeasible weights fail the non-degeneration checks. Stage X reuses the selected Xnew condition and changes the input to Xphysics while holding architecture, projection, domain, teacher and training schedule fixed. Preserve seed and initialization provenance, every epoch checkpoint and identity hash, per-update training curves, per-frame Validation and search records, failures and resource totals. Stage A completion and selection gate the launch. The original lease, USD 22 cumulative bound, recovery and independent shutdown rules govern execution.

[Matrix resolver](deploy/resolve_stage_v_matrix.py) · [Machine-readable matrix](STAGE_V_MATRIX.json) · [1,440 frame-level Wv-R certificates and source hashes](results/real-execution/stage-v-response-evidence.json) · [Collapsed N2 recovery](A_II_N2_CHECKPOINT_RECOVERY.md) · [Formal Stage A admission and recovery](A_II_FORMAL_ADMISSION.md)
