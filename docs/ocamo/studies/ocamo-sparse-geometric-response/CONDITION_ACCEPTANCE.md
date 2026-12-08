# SGR condition-level acceptance and 1% feasibility

The F4 main working point remains admitted against the complete 120-bank Validation evidence. Development and Historical Test admission have separate coverage. The admission code requires an independently pinned, explicit condition roster. It checks each result against its condition coordinates, input and executor identities. Missing, duplicate and unplanned conditions prevent acceptance. Infeasible, nonrecovery and negative outcomes require matched independent evidence.

## Independent infeasibility of the 1% GT-selected subset

On the first Validation trajectory examined, the solver reported 36 native and 40 background-preserving 1% cells infeasible. The separate elastic LP certified all 76 with positive lower bounds under the unchanged frozen constraints. The lowest bounds were 2.02448e-5 for native and 8.96395e-5 for background in scaled constraint units.

| Diagnostic counterfactual | Native recovered | Background recovered |
|---|---:|---:|
| Omit bias block only | 36/36 | 40/40 |
| Omit curvature block only | 36/36 | 40/40 |
| Omit weight cap only with nonnegative mass fixed | 6/36 | 1/40 |

Each ablation is a diagnostic under a separately named condition. Both geometry blocks participate in the conflict. The weight cap alone accounts for only a minority of cells. An independent positive elastic lower bound separates these cases from a solver timeout. Direction-wise sign availability and rank remain separate diagnostics, and the original feasible domain remains unchanged.

The first matched subset-bank run independently read back five banks and 185 scored method-bank cells. The five 1% banks received no native or background F4 scores when their corresponding optimization cells were infeasible. The controller now admits each eligible next trajectory only after both weight receipts exist, with separate scoring and infeasibility tasks.

Evidence objects in the authorized R2 project:

- `E3_ONE_PERCENT_INFEASIBILITY_READBACK_0e7a22c89461.json` — `0e7a22c894613e63af498c422ed52964e2838afb4494f3ab5bc8c688a995f151`
- `E3_SUBSET_SHARED_BANK_READBACK_010e753d90ba.json` — `010e753d90ba1b1ad301004cb872ac2aa6c30ca738b4b678bac46c0365ee6539`

The global condition plan, complete matched Validation timing, full cumulative and independent extensions, full online matrix and Historical Test admission remain pending.
