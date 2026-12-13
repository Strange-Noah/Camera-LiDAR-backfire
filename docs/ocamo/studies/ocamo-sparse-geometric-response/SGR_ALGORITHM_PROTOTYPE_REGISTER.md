# SGR algorithm prototype register

The static Validation pilot covers four scenes, 12 frames and 20 common candidates per frame. The reference minimizes the weighted negative sum of ten exact Gaussian neighbor responses with candidate-specific visibility.

| Route | Pilot evidence | Decision |
|---|---|---|
| A | Conservative visibility envelope removed 81.3% of inputs before projection and preserved every actually visible query and its score. | Refine projection, benchmark equal timing boundaries. |
| B | Raw k=3 and k=5 retained 98.77% and 99.04% of exact pair rankings. Coarse response field and distance raster median construction costs were 59.7 and 106.1 ms. Progressive query repeated tree traversals and did not save runtime. | Refine low-order queries. Hold full-frame fields and current progressive scheme. |
| C | Oracle-assigned high fidelity used about 55–56% of the reference neighbor returns. Pairwise agreement was 97.63%. | Hold for causal allocation and end-to-end validation. |
| D | Top-four exact verification recovered the exact bank winner on 12/12 frames for k=3 and k=5. | Run strict online pilots at 23.165933 ms and 50 ms. |
| E | Conservative exact block pruning preserved the best exact loss on 12/12 frames using about 62% of reference neighbor returns. | Refine candidate pruning. |
| F | The preliminary 11-value visible-point descriptor combines LiDAR and projection neighborhood spread, image and pose gradients, and curvature. At 5%, pose gradient norm retained a median 43.59% Oracle-weighted response. | Hold deployment choice pending replacement and learning controls. |
| G | Independently verified checkpoint and normalization assets. On one real Validation frame the 10⁻⁶-rad stable-neighbor pose-gradient relative error was 4.61×10⁻⁹ across 577 features, versus 0.00425 over all 578 features. | Replay historical baseline and fit Train-only matched descriptor controls before estimating learned gains. |

On Intel Xeon 2.20 GHz the median query-response costs for exact k=10, k=3 and k=5 were 1.751, 1.070 and 1.219 ms. Coarse-grid lookup took 0.099 ms after construction. These prepared-input measurements omit parts of the end-to-end path.

Prior A2 and B/C queues are each 24/24 and Gate–Weight is 4/4. In the 22 Intel equal-12-evaluation trajectories, Full, T2 2.5%, 5%, and 10% reached 1° on 20, 22, 21, and 22 tracks respectively. All four reached 22/22 at the prior privileged 50 ms condition. These are separate evidence from the new algorithm pilot.

Historical Test remains locked. The Phase III architecture and full fixed-reference budget frontier remain open.

## Private R2 evidence

Use authenticated reads below `s3://ocamo-research/projects/ocamo/sparse-geometric-response/`.

- `SGR_ALGORITHM_EXPLORATION_REDUCTION_03d94a0f92f7.json` (`03d94a0f92f78112f043f156aa19a16f9f6ccadcfe425e8d627e9167abb2d35e`)
- `SGR_LINE_A_GRADIENT_INPUT_PILOT_cd2dbf5affc9.json` (`cd2dbf5affc901fdef928673847a9456aea57bc974ad1f51dd8fd3161c8e2b6d`)
- `SGR_LINE_A_GRADIENT_BASELINE_RECOVERY_3be5a7428740.json` (`3be5a74287406dd75d4d3ba6ed24077c36c42fb693c16c7265dbd535ab7976e7`)
