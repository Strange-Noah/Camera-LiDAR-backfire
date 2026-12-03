# Line B · FEU budget recovery

The fixed wall-slot and seven-evaluation limiter now use the same per-frame budget exception. The whole-job deadline uses its own control exception. Other optimizer exceptions propagate to the worker. Synthetic replay accepted wall and seven-evaluation limits and verified propagation of both job cutoff and genuine optimizer exceptions.

The real replay resumed from two accepted FEU records. It completed the six missing Validation FEU records, without replacing the 108 development records or the 480 fixed-wall Validation records. The original failure is preserved in the volume. The frozen Original-matched slot is 23.165933205746114 ms. The real FEU gate completed before admission of Historical Test.

The fixed-wall Validation recordings are the pilot 40 and Validation 440. The code path that previously raised an incompatible exception belongs to the FEU limiter. The fixed-wall meter raised the locally caught exception in the prior implementation.

The provider lifecycle, durable work-unit counts, scientific review and GitHub readback are separate acceptance points. A partial Historical Test checkpoint does not close the supplement.
