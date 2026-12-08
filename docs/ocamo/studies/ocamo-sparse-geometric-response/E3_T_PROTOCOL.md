# SGR Supplement — E3-T: Truncated Numerical Oracle

## 0. 研究目的与执行范围

在现有 SGR E1–E4 协议中，将 Truncated Numerical Oracle 提升为 E3 的重点正式对照。

本补充不替代 Subset Numerical Oracle，不改变原 F4 数学构造，不修改既有正式人口，不启动新的神经网络训练。

从最新已验收 SGR 状态继续，保持现有后台队列正常运行。

优先复用已有 `archive_truncated` 实现：

https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/34dbf2bd82ea0db96907c59f0323c48be45312e9/docs/ocamo/studies/ocamo-sparse-geometric-response/execution/subset_shared_bank.py

本研究重点回答：

1. Full Numerical Oracle 的有效几何能力是否高度集中于少量特征？
2. 直接保留原 Oracle 权重、删除低贡献特征，是否能够保持其局部、全局、累计及在线标定能力？
3. 根据 Oracle 加权后的响应进行筛选，是否显著优于根据原始响应强度筛选？
4. 直接截断与重新求解之间的差距究竟来自哪里？
5. 是否可以将原 Oracle 权重直接作为未来子集网络的监督标签？

不得仅因 Subset Numerical Oracle 在某个保留比例下不可行，就跳过对应的截断实验。

---

# 1. 统一数学定义

## 1.1 Full Numerical Oracle

保持原冻结工作点：

\[
\delta=0.01^\circ.
\]

使用已经验收的原归档 Numerical Oracle 权重：

\[
w^O=(w_1^O,\ldots,w_N^O).
\]

原可行域：

\[
0\leq w_i^O\leq4,
\qquad
\sum_{i=1}^{N}w_i^O=N.
\]

原目标：

\[
F_O(R)=\sum_{i=1}^{N}w_i^O\ell_i(R).
\]

主要截断参照使用原归档权重，不需要重复求解 F4。

重建 F4 权重可以作为数值一致性辅助参照。

## 1.2 Truncated Numerical Oracle

给定保留比例：

\[
\rho\in(0,1],
\qquad
M=\lceil\rho N\rceil.
\]

令选中特征集合为：

\[
S_\rho\subseteq\{1,\ldots,N\},
\qquad |S_\rho|=M.
\]

定义掩膜：

\[
z_i=\mathbf1[i\in S_\rho].
\]

直接截断后的权重：

\[
w_i^T=z_iw_i^O.
\]

截断目标：

\[
F_T(R)=\sum_{i\in S_\rho}w_i^O\ell_i(R).
\]

被删除部分：

\[
F_D(R)=\sum_{i\notin S_\rho}w_i^O\ell_i(R).
\]

因此：

\[
F_O(R)=F_T(R)+F_D(R).
\]

直接截断不执行任何新的权重优化。

不得将截断权重强行解释为满足原全人口权重总和约束。

---

# 2. 特征截断排序

复用原78维 construction response：

\[
q_i=
\left[
\frac{a_i}{s_a},
\frac{c_i}{s_c}
\right].
\]

所有尺度使用原冻结 Train 归一化。

不得使用 held-out response 选择特征，再将其作为独立几何验证。

## T1 — Unweighted Response Truncation

\[
s_i^{T1}=\|q_i\|_2.
\]

按原始真实响应强度排序。

复用现有 `archive_truncated` 对照。

## T2 — Oracle-weighted Response Truncation

\[
s_i^{T2}=w_i^O\|q_i\|_2.
\]

这是本补充的主要研究条件。

它衡量原 Numerical Oracle 实际使用的响应质量，而不是特征在未加权状态下的潜在重要性。

## T3 — Oracle Intervention Truncation

\[
s_i^{T3}=|w_i^O-1|\|q_i\|_2.
\]

衡量原 Numerical Oracle 相对于 Uniform 所进行的重要几何调节。

该条件用于判断关键特征是否集中于少量需要显著改变权重的特征。

不预设该排序优于 T2。

## T4 — Weight-only Truncation

\[
s_i^{T4}=w_i^O.
\]

作为消融，判断权重大小本身能否代表几何重要性。

考虑原 F4 二级目标为最小均方权重，不将权重大小直接解释为特征贡献大小。

## T5 — Oracle-weighted Loss Truncation

\[
s_i^{T5}=w_i^O|\ell_i(R_{GT})|.
\]

用于区分 Loss 数值贡献与几何响应贡献。

属于 GT 特权离线参照。

## T6 — Random Truncation

使用既有五个冻结随机种子：

20261130–20261134。

各保留比例共享嵌套随机排序。

用于判断原 Oracle 的几何能力是否具有普遍冗余，而非仅存在于高响应人口。

## T7 — Observable Selector Truncation

复用 E2 中最终冻结的合法筛选器：

\[
S_\rho=
\operatorname{TopK}
\big(s_i^{obs}(\widehat R_t)\big).
\]

只在选中的特征上保留原 Numerical Oracle 权重。

该条件用于分离：

- 特征筛选误差；
- 原 Oracle 稀疏化误差；
- 未来权重预测误差。

注意：虽然筛选器合法，该条件仍使用特权 Oracle 权重，不能称为可部署算法。

## 排序及人口要求

正式保留比例：

\[
\rho\in\{0.01,0.05,0.10,0.20,0.50,1.00\}.
\]

Top 10% 为主要比较点。

同一排序下的各人口保持严格嵌套。

相同分数按原 feature ID 确定性哈希打破并列。

完全相同的子集和权重按内容身份去重，避免重复计算。

---

# 3. 截断权重的三种处理方式

令保留权重总量：

\[
W_S=\sum_{i\in S}w_i^O.
\]

## A. Raw truncation

\[
F_T^{raw}(R)=
\sum_{i\in S}w_i^O\ell_i(R).
\]

这是检验原 Oracle 几何冗余的核心条件。

不改变任何保留权重。

## B. Mass-normalized truncation

分别构造子集人口归一化：

\[
w_i^{M}=\frac{M}{W_S}w_i^O
\]

及全人口质量归一化：

\[
w_i^{N}=\frac{N}{W_S}w_i^O.
\]

当 \(W_S>0\) 时，两者与 Raw truncation 在固定单帧候选库上的最优解相同。

但它们会改变：

- Loss 数值尺度；
- 梯度及曲率；
- 绝对优化容差；
- 累计目标中的帧间相对贡献；
- 原式在线优化器行为。

不得在累计及在线实验中将三者视为等价。

同时记录比例归一化后超过权重上限4的数量及比例。

全人口质量归一化仅为尺度对照，不宣称满足子集原权重约束。

## C. Projected truncation

定义子集可行域：

\[
\mathcal W_S=
\left\{
w:0\leq w_i\leq4,\ 
\sum_{i\in S}w_i=M
\right\}.
\]

对人口归一化后的截断权重执行欧氏投影：

\[
w^{proj}
=
\arg\min_{w\in\mathcal W_S}
\|w-w^M\|_2^2.
\]

复用原 capped-simplex 投影实现。

记录：

- 权重改变量；
- 投影前后响应变化；
- 上限饱和比例；
- 零权重比例；
- 局部及全局几何变化。

投影只恢复权重可行性，不重新优化几何响应。

不得将其称为 Subset Numerical Oracle。

若 \(W_S=0\)，记录 ZERO_MASS，不进行除零归一化。

---

# 4. E3-T1 — 响应质量与截断误差

## 4.1 Oracle 响应保留率

原 Oracle 聚合响应：

\[
Q_O=\sum_iw_i^Oq_i.
\]

截断后的聚合响应：

\[
Q_T=\sum_{i\in S}w_i^Oq_i.
\]

删除响应：

\[
Q_D=Q_O-Q_T.
\]

定义 Oracle 加权响应质量保留率：

\[
C_O(S)=
\frac{\sum_{i\in S}w_i^O\|q_i\|_2}
{\sum_iw_i^O\|q_i\|_2}.
\]

同时报告原始响应质量保留率：

\[
C_Q(S)=
\frac{\sum_{i\in S}\|q_i\|_2}
{\sum_i\|q_i\|_2}.
\]

以及权重质量保留率：

\[
C_W(S)=\frac{W_S}{N}.
\]

三项指标必须分别统计。

## 4.2 净响应误差及上界

\[
E_Q^{abs}(S)=\|Q_T-Q_O\|_2.
\]

\[
E_Q^{rel}(S)=
\frac{\|Q_T-Q_O\|_2}{\|Q_O\|_2}.
\]

对于接近零的分母，报告绝对误差并明确标记相对误差未定义或不稳定。

定义截断误差的确定性上界：

\[
B_Q(S)=
\sum_{i\notin S}w_i^O\|q_i\|_2.
\]

验证：

\[
\|Q_T-Q_O\|_2\leq B_Q(S).
\]

对于固定保留人口 \(M\)，T2 排序严格最小化该上界：

\[
S_{T2}
\in
\arg\min_{|S|=M}
\sum_{i\notin S}w_i^O\|q_i\|_2.
\]

但它不保证最小化实际净响应误差，因为不同特征之间可能存在抵消。

报告：

\[
\kappa_D=
\frac{\|\sum_{i\notin S}w_i^Oq_i\|_2}
{\sum_{i\notin S}w_i^O\|q_i\|_2}.
\]

分析被删除响应之间的抵消程度。

## 4.3 分量级响应保真

分别统计：

- Odd response；
- Even response；
- 正恢复贡献；
- adverse response；
- 各方向净偏置；
- 各方向曲率；
- Hessian 谱及有效秩；
- 最弱方向变化。

重点回答：

截断导致的几何损失究竟来自恢复强度下降，还是原本被协调抵消的方向偏置重新出现？

---

# 5. E3-T2 — 局部几何与数学证书

保持共同归一化分母 \(N\)，定义：

\[
a_O=\frac1N\sum_iw_i^Oa_i,
\qquad
c_O=\frac1N\sum_iw_i^Oc_i.
\]

被删除部分：

\[
a_D=\frac1N\sum_{i\notin S}w_i^Oa_i,
\qquad
c_D=\frac1N\sum_{i\notin S}w_i^Oc_i.
\]

于是：

\[
a_T=a_O-a_D,
\qquad
c_T=c_O-c_D.
\]

原 signed restoring margin：

\[
m_O=c_O-\frac{2|a_O|}{r}.
\]

截断 margin：

\[
m_T=c_T-\frac{2|a_T|}{r}.
\]

利用三角不等式获得：

\[
m_T\geq
m_O-c_D-\frac{2|a_D|}{r}.
\]

另报告较保守的绝对值界：

\[
m_T\geq
m_O-|c_D|-\frac{2|a_D|}{r}.
\]

对于原 \(m_O>0\) 的探针，若下界仍大于冻结数值容差，则得到截断后正恢复方向的充分证书。

同时通过原始 signed response 计算真实截断结果。

定义：

- 原正裕量探针数；
- 截断后仍为正的探针数；
- 通过充分条件获得证书的探针数；
- 正→负反转；
- 负→正反转；
- 未决及平坦响应。

分别统计证书覆盖率和实际正裕量保留率，不将证书不足解释为实际失败。

完整复用原 F2/F4 construction 与 held-out 评价。

覆盖全部24条 Validation 和108条正式 Historical Test 轨迹，分别报告逐帧及场景配对统计。

重点输出：

- Held-out correct-direction rate；
- Worst signed margin；
- P05 margin；
- Curvature；
- Bias；
- Directional coverage；
- Flat landscape；
- 原 F4 约束可行性及残差。

尤其对1%子集进行以下比较：

1. Truncated Numerical Oracle；
2. Projected Truncated Numerical Oracle；
3. Subset Numerical Oracle；
4. Subset Max-margin Oracle。

即使第3项不可行，也必须执行其余有定义的对照。

---

# 6. E3-T3 — 完整有限景观与独立扩展

## 6.1 共享候选库重评分

复用 Phase IV/SGR 共享候选矩阵：

\[
E_{ji}=\ell_i(R_j).
\]

原 Oracle：

\[
L_O=Ew^O.
\]

截断 Oracle：

\[
L_T=E_Sw_S^O.
\]

删除项：

\[
L_D=L_O-L_T.
\]

不重复生成已经存在的逐特征 Loss 矩阵。

验证直接重评分与原物理求值一致。

对全部120个 Validation Bank 和540个 Historical Test Bank，使用相同候选集合评价。

报告：

- Best-bank SO(3) error；
- 0.5°、1°、2°成功率；
- Near/far/ambiguous preference；
- Competitive far candidates；
- Tie-set worst error；
- 最优近端及远端 Loss；
- 平坦目标。

## 6.2 几何裕量扰动界

对于几何阈值 \(\epsilon\)，定义：

\[
\mathcal B_n=
\{R\in\mathcal B:d(R,R_{GT})\leq\epsilon\},
\]

\[
\mathcal B_f=\mathcal B\setminus\mathcal B_n.
\]

原 Oracle 裕量：

\[
\Delta_O=
\min_{R_f\in\mathcal B_f}F_O(R_f)
-
\min_{R_n\in\mathcal B_n}F_O(R_n).
\]

截断裕量：

\[
\Delta_T=
\min_{R_f\in\mathcal B_f}F_T(R_f)
-
\min_{R_n\in\mathcal B_n}F_T(R_n).
\]

证明并数值验证：

\[
\Delta_T
\geq
\Delta_O-
\max_{R_f\in\mathcal B_f}F_D(R_f)
+
\min_{R_n\in\mathcal B_n}F_D(R_n).
\]

同时报告较保守的全库振荡界：

\[
\Delta_T
\geq
\Delta_O-\operatorname{osc}_{\mathcal B}(F_D),
\]

其中：

\[
\operatorname{osc}_{\mathcal B}(F_D)
=
\max_{R\in\mathcal B}F_D(R)
-
\min_{R\in\mathcal B}F_D(R).
\]

如果右侧大于冻结容差，则原几何正确偏好能够在截断后得到充分保证。

比较：

- 理论下界；
- 实际 \(\Delta_T\)；
- 下界松弛程度；
- 正裕量见证保留率；
- 远井反转率。

重点验证：

低响应特征的删除是否只改变 Loss 基线，而几乎不改变候选之间的相对偏好。

## 6.3 全局区分能力排序辅助参照

在冻结原候选库上，可以定义额外的特权诊断：

\[
s_i^{osc}
=
w_i^O
\left[
\max_{R\in\mathcal B}\ell_i(R)
-
\min_{R\in\mathcal B}\ell_i(R)
\right].
\]

由于：

\[
\operatorname{osc}_{\mathcal B}(F_D)
\leq
\sum_{i\notin S}s_i^{osc},
\]

按 \(s_i^{osc}\) 排序能够最小化该可分离的全局振荡上界。

这一条件仅作为 Bank 上的辅助截断参照。

不得使用它评价同一 Bank 后声称具有独立全局泛化能力。

必须在未参与排序的独立扩展候选库上检验。

不将该排序用于可部署筛选器。

## 6.4 独立扩展评价

对 T1、T2、T7 的全部主要人口，以及必要的随机对照：

- 冻结特征集合；
- 冻结原截断权重；
- 在原 Phase IV 独立扩展库中重评分；
- 纳入 SGR 新生成的公共扩展候选库；
- 使用既定扩展规则检验针对截断目标的竞争远端候选。

优先复用已有扩展矩阵。

不能在看到扩展库结果后重新选择特征。

对原 Bank 与扩展 Bank 分别报告几何成功率及裕量证书。

---

# 7. E3-T4 — 累计几何评价

严格保留原累计目标：

\[
\bar F_{O,T}(R)
=
\frac1T\sum_{t=1}^{T}F_{O,t}(R).
\]

截断累计目标：

\[
\bar F_{T,T}(R)
=
\frac1T\sum_{t=1}^{T}F_{T,t}(R).
\]

删除项：

\[
\bar F_{D,T}(R)
=
\frac1T\sum_{t=1}^{T}F_{D,t}(R).
\]

保持：

\[
\bar F_{O,T}
=
\bar F_{T,T}
+
\bar F_{D,T}.
\]

评价前缀：

\[
T\in\{1,5,10,20,40\}.
\]

完整比较：

- 原始截断；
- 子集质量归一化截断；
- 全人口质量归一化截断；
- 投影截断；
- 重新求解的 Subset Numerical Oracle；
- Full Numerical Oracle。

各帧归一化系数可能不同，因此三种截断目标的累计最优位置未必相同。

报告：

- 累计 odd/even response；
- 累计最弱 signed margin；
- Held-out correct rate；
- 累计近远偏好；
- 最佳累计候选误差；
- 正裕量随观测数量变化；
- 当前帧截断失败能否被时间积累修复。

不得在观察后续帧后重新选择此前的子集。

---

# 8. E3-T5 — 在线标定与实际计算成本

仅凭有限库成功不足以证明截断有效。

必须将核心截断条件纳入原 SGR 在线评价矩阵。

## 8.1 原式 SGDSchaul 回放

主要条件：

- Full Numerical Oracle；
- T1 Top 1/5/10/20/50%；
- T2 Top 1/5/10/20/50%；
- T7 Top 5/10/20%；
- 同人口随机截断；
- 对应 Subset Numerical Oracle。

主要在线对照使用 Raw truncation。

至少在5%、10%、20%人口上加入质量归一化及投影对照。

所有正式在线条件覆盖全部108条 Historical Test 轨迹。

若截断条件与原 SGR 条件完全相同，复用已有回放，不重复执行。

保持相同初始外参、原观测顺序、SGDSchaul 更新规则、burn-in 和原优化参数。

每次优化开始前固定该帧子集和权重，在该次优化的所有候选求值中保持不变。

## 8.2 严格资源预算

对核心 T2/T7 Top 5%、10%、20% 条件，接入现有 E3/E4 的 BOBYQA 与 Analytical Trust 比较。

使用原固定23.165933 ms、2%和5%帧间预算及既有三种计时口径。

必须区分：

A. 特权子集和权重已经提供后的优化器计算成本；

B. 合法筛选器实际运行、但 Oracle 权重预先提供时的条件性开销；

C. 真正可部署的无特权算法。

A/B 不属于完整合法端到端部署。

不得把离线 GT 筛选与 Oracle 权重视为真实系统能够免费获得的信息。

## 8.3 评价指标

复用原在线评价标准：

- 最终 SO(3) mean/median/P90/P95；
- 0.5°、1°、2°稳定恢复率；
- 连续五次有效新输出的恢复时间；
- Restricted mean recovery time；
- 完整误差时序；
- 有效新输出比例；
- Deadline miss rate；
- 实际 Loss 求值次数；
- 每次求值人口；
- CPU time 和 wall time。

重点判断：

较小的子集是否因单次 Loss 更廉价而允许优化器在同一预算下进行更有效的数值更新。

同时警惕缩减权重质量后改变原式优化器的步长行为。

---

# 9. E3-T6 — 与重新求解 Oracle 的直接归因

对于完全相同的筛选集合 \(S\)，建立配对比较：

1. Subset Uniform；
2. Raw Truncated Oracle；
3. Mass-normalized Truncated Oracle；
4. Projected Truncated Oracle；
5. Reoptimized Subset Numerical Oracle；
6. Subset Global-margin Oracle；
7. Full Numerical Oracle。

所有条件使用共同物理目标、候选和评价人口。

重点分析以下四类结果：

### Type A：截断良好，重新求解良好

表明原 Oracle 存在较强的稀疏鲁棒性，并且该子集具备足够的几何表达能力。

### Type B：截断较差，重新求解良好

表明筛选人口可能足够，但原权重之间存在必须重新协调的互补关系。

### Type C：截断良好，重新求解不可行或较差

表明原 F4 的局部充分条件、子集权重约束或目标尺度不一定是实际几何恢复的必要条件。

必须进一步区分这些因素，不直接宣称原约束错误。

### Type D：截断和重新求解均较差

表明当前筛选子集可能不足以保留有效几何能力。

仍需结合 Global-margin Oracle 判断是原 F4 构造限制，还是该有限库上的子集表达能力限制。

对所有类型同时报告保留人口、权重质量、响应质量、方向覆盖、偏置和曲率。

不把这些不同机制简单解释为可加的误差分量。

---

# 10. 稀疏监督价值

本轮不训练网络，但必须评价直接复用原 Oracle 子集标签的合理性。

对于重新求解成功的子集，比较：

\[
w_S^O,
\qquad
w_S^{proj},
\qquad
w_S^{reopt}.
\]

报告：

- 权重 MAE/RMSE；
- Spearman correlation；
- 权重分布；
- 响应加权误差；
- 净响应差异；
- Held-out 几何差异；
- Bank 几何差异。

若原权重经过截断即可保持较好几何性质，则未来可能直接使用历史 Oracle 权重作为精选人口的监督目标。

若重新求解显著优于直接截断，则未来子集网络应使用重新构造的 Numerical Oracle 标签，而不是简单删除旧训练样本。

另外比较：

- 全人口 Oracle 权重标签；
- 高响应人口上的原权重标签；
- 子集重新求解标签。

只做标签及响应分布分析，不据此提前宣称网络训练精度已经提升。

---

# 11. 数值处理、统计与任务接入

复用现有 SGR 任务图和 Controller。

新增 E3-T 条件必须接入既有 E3 相关任务族，不另建独立基础设施。

优先利用：

- 现有 F4 原归档权重；
- E1 response cache；
- E2 selector receipts；
- E3 共享候选矩阵；
- 现有独立扩展库；
- 累计目标求值缓存；
- 原式及严格预算在线回放器。

尽量在每次恢复单条轨迹时，一次性完成所有截断排序和人口条件。

同一 Bank 只需恢复一次。

离线候选矩阵可以用于几何诊断，但不能用于伪造真实在线时延。

全部响应、矩阵重评分、几何证书采用 float64。

单帧正比例缩放的几何等价性应使用相应尺度的共同数值容差核验，避免容差变化造成虚假差异。

沿用原2,000次场景 bootstrap、95%置信区间及冻结统计种子。

主要分析为 T2 Top 10% 相对 Full Numerical Oracle 的配对差异。

其他比例用于稀疏能力前沿。

复用现有 SGR 的5个百分点非劣效参考容差；只有对应场景配对置信区间支持时，才能宣称统计意义上的非劣效。

在正式 Historical Test 解锁前，将 E3-T 完整条件清单及代码身份纳入 SGR_PRETEST_FREEZE。

当前已准入开发队列继续执行，不因本补充而暂停或重新启动。

---

# 12. 正式交付与重点结论

在原 E3 正式报告中增加独立章节，并交付：

`E3_TRUNCATED_NUMERICAL_ORACLE.md`

`TRUNCATED_ORACLE_STATISTICS.json`

`TRUNCATION_CERTIFICATES.json`

`TRUNCATED_ORACLE_ONLINE.csv`

完整逐轨迹及逐 Bank 结果保留于 R2。

正式 GitHub 图表至少包括：

1. Unweighted vs Oracle-weighted response concentration；
2. Retained Oracle response mass vs retained population；
3. Raw vs projected vs reoptimized response error；
4. Local restoring-margin retention curves；
5. Finite-bank geometric success curves；
6. Independent-extension retention curves；
7. Cumulative geometry curves；
8. Online calibration recovery curves；
9. Geometry–latency Pareto frontier；
10. Truncated vs reoptimized Oracle paired differences。

最终重点回答：

- 原 Numerical Oracle 是否已经具备高度稀疏的有效几何支撑？
- Top 5%或10%截断能否保留接近完整 Oracle 的几何能力？
- 加权响应排序是否比原始响应排序更有效？
- 直接截断能否在原 Subset Numerical Oracle 不可行时仍获得良好的几何恢复？
- 未来训练是否能够直接使用原 Oracle 的精选人口权重，还是必须重新生成子集监督标签？

完成后纳入现有 Mandatory Research Delivery，不单独等待用户确认，不新增付费算力，不启动新的网络训练。

保持完整 SGR E1–E4 的一次性部署目标。