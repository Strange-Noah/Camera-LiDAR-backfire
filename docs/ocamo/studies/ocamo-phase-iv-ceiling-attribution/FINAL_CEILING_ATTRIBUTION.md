# OCaMo Phase IV · Final Ceiling Attribution

## 学习权重与实际标定

N2 的共享有限库 0.5° 成功为 59/540，Numerical Oracle 为 520/540。N2 的原式在线最终误差均值为 4.313°，对 Conditional v1 的场景配对差值为 +0.796°，95% CI [0.414, 1.148]°。N2 的局部及离线有限库几何收益没有转化为在线收益。Numerical Oracle 使用特权权重，为参照解。

## 搜索与资源

0.5° 下 BOBYQA 与 Analytical Trust 匹配库的主要失败是局部和库解均失败且目标偏好远井，分别为 496/540 和 488/540。离线充分搜索可挽救有限的一部分，且部分局部正确解受到更充分搜索的损害。匹配 Intel CPU 的 optimizer-only 结果显示 2% 资源下 Analytical Trust 可改善稳定恢复，但两种完整计时口径均没有有效新输出。现有结果支持保留局部优化器机制证据，广搜不重新准入部署。累计目标在末前缀可纠正 31/108 个 1° 偏好，另有 63/108 在两目标下仍偏远，未验证在线两阶段策略。

## 可行域与信息

同一有限库中，0.5° 各组在各自限时运行中找到正裕量见证的比例为 Free 99.81%、Xnew exact 99.81%、Xnew approximate:8 100.00%。利用已验证的可行域包含关系和同库更严格见证，Free 覆盖 540/540，Xnew exact 覆盖 540/540。N2 的实际成功率为 10.93%。应结合各组未决比例、保留探针与扩展后的见证审计解释。8 近邻的强响应最高 1% 层，X0、Xphysics、Xnew 的轨迹平均归一化 RMSE 依次为 40.6, 40.69, 40.63。接近的描述子中仍可能出现响应冲突。严格结果只覆盖已检查的输入分区，现有有限证据无法证明完整上下文模型的通用信息论硬上限。

## 正式证据

- Module I `s3://ocamo-research/projects/ocamo/phase-iv/formal/91c368e622ba63c91d0047201b3e3aa9f84b2003389f8f8377721ce022ba2bbf/module-i/aggregate-v1/MODULE_I_FINAL_EVALUATION_e27a7cd1c710.md`，SHA-256 `e27a7cd1c7100cd581ea969e67a3c3da3d5edfcca46ca254bd6598ac0b5982c4`。
- Module II `s3://ocamo-research/projects/ocamo/phase-iv/formal/91c368e622ba63c91d0047201b3e3aa9f84b2003389f8f8377721ce022ba2bbf/module-ii/aggregate-v1/MODULE_II_SEARCH_CEILING_b2e5c97d72e7.md`，SHA-256 `b2e5c97d72e722da9b827ea2bdf84c7313bae979a39eebcb9c2edc4c86177b22`。
- Module III `s3://ocamo-research/projects/ocamo/phase-iv/formal/91c368e622ba63c91d0047201b3e3aa9f84b2003389f8f8377721ce022ba2bbf/closure-v1/MODULE_III_DESCRIPTOR_CEILING_f66840c22c0d.md`，SHA-256 `f66840c22c0dad10846cde58c054b28d7f05e5aeba822f1fd1c122ba6349fce0`。
- 资源账本 `s3://ocamo-research/projects/ocamo/phase-iv/formal/91c368e622ba63c91d0047201b3e3aa9f84b2003389f8f8377721ce022ba2bbf/closure-v1/RESOURCE_AND_DEPLOYMENT_REPORT_197dba4309c3.md`，SHA-256 `197dba4309c3607c7861ee779341bbfdb9bdfed6bc257b71f3bc4356effc115f`。
- I/II 图表索引 `s3://ocamo-research/projects/ocamo/phase-iv/formal/91c368e622ba63c91d0047201b3e3aa9f84b2003389f8f8377721ce022ba2bbf/figures/FIGURES_I_II_50eb74cc19fe.json`，SHA-256 `50eb74cc19fe5e690ac7ed472626a88b8cc7a75b659e374f40f6c42e63aa8bc5`。
- III 图表索引 `s3://ocamo-research/projects/ocamo/phase-iv/formal/91c368e622ba63c91d0047201b3e3aa9f84b2003389f8f8377721ce022ba2bbf/figures/FIGURES_III_62d985103d4e.json`，SHA-256 `62d985103d4e3efc6dad657e3dd1cb7bebb00c7842bd6f7d7fdae30fa7d22a7d`。

## 补充图表

- CURVES_A_B_C_G `s3://ocamo-research/projects/ocamo/phase-iv/formal/91c368e622ba63c91d0047201b3e3aa9f84b2003389f8f8377721ce022ba2bbf/closure-v1/CURVES_A_B_C_G_7e829dea71d4.png`，SHA-256 `7e829dea71d480969012fce1565b8e02e9aac7ab4c59d83f4089f6fe5d4a3357`。
- MEASURED_CPU_THROUGHPUT `s3://ocamo-research/projects/ocamo/phase-iv/formal/91c368e622ba63c91d0047201b3e3aa9f84b2003389f8f8377721ce022ba2bbf/closure-v1/MEASURED_CPU_THROUGHPUT_ddb43fc6840f.png`，SHA-256 `ddb43fc6840f0fc602ca2cd7563b22e2cae7fc10e925c01f07e1db3621378015`。
