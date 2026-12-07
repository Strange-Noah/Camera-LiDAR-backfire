# OCaMo — Sparse Geometric Response & Feature Selection Study

## 0. 研究目标、授权与权威入口

正式启动独立于已结项 Phase IV 的 Sparse Geometric Response（SGR）研究。

本研究围绕如下核心假设：

OCaMo 的有效 Loss、几何响应和标定信息可能高度集中于少量特征。如果能够识别这些特征，并证明其子集仍具有足够的几何表达能力，则有机会同时改善权重学习任务的有效性和在线计算效率。

执行四项正式研究：

- E1：Response Concentration；
- E2：Feature Importance Predictability；
- E3：Subset Numerical Oracle and Geometric Ceiling；
- E4：Computational Feasibility。

本轮不启动新的神经网络训练，不重新设计完整描述子，不恢复 B1、RAEE、B12 或广搜在线部署路线。

允许构建无训练的物理筛选器、统计筛选器及必要的轻量非参数参照。其参数只能通过 Train/Validation 确定。

### 权威科研入口

首先读取最新 AGENTS.md：

https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/5bd2d4c37d143d0b065d8d585065ae507d8fec3f/AGENTS.md

跨阶段科研索引：

https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/5bd2d4c37d143d0b065d8d585065ae507d8fec3f/docs/ocamo/RESEARCH_INDEX.md

Phase IV 正式成果：

https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/5bd2d4c37d143d0b065d8d585065ae507d8fec3f/docs/ocamo/studies/ocamo-phase-iv-ceiling-attribution/README.md

原 Numerical Oracle F2–F4：

https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/ocamo/studies/conditional-ocamo-constraint-oracle-2026-11-26/REPORT.md

早期结构性零响应及权重学习失败诊断：

https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/ocamo/studies/conditional-ocamo-post-training-diagnosis-2026-11-27/REPORT.md

R2 项目权威入口：

`s3://ocamo-research/projects/ocamo/RESEARCH_ARCHIVE.json`

Phase IV PRETEST_FREEZE SHA-256：

`91c368e622ba63c91d0047201b3e3aa9f84b2003389f8f8377721ce022ba2bbf`

复用原 F2 数值响应资产、原 Numerical Oracle 权重、Phase IV construction / held-out response、540个共享 Bank、540个独立扩展 Bank、原在线状态及对应描述子缓存。

正式恢复前独立核对具体 R2 对象路径、哈希、源代码版本和输入身份。不要通过猜测旧路径寻找资产。

建立独立研究命名空间：

- GitHub：`docs/ocamo/studies/ocamo-sparse-geometric-response/`
- R2：`projects/ocamo/sparse-geometric-response/`

不得覆盖此前任何已验收科研资产。

遵守 GDE、R2-First & GitHub-Complete 和永久 Mandatory Research Delivery 规范。

优先使用已有资产及 CPU 免费计算，不启动新增付费计算。使用现有获准控制端和 Kaggle CLI 批处理方式，保持既有文件、仓库、数据许可及费用授权边界。

---

# 1. 统一数学定义

## 1.1 原始物理目标

保持 OCaMo 原相机投影、原始特征身份、固定平移和旋转参数化。

令：

\[
R(\theta)=R_0\exp([\theta]_\times),
\qquad
\theta\in[-18^\circ,18^\circ]^3.
\]

所有内部角度使用弧度，最终 SO(3) 误差使用角度。

旋转距离：

\[
d(R_1,R_2)
=
\|\log(R_1^\top R_2)^\vee\|_2.
\]

对第 \(i\) 个 LiDAR 特征：

\[
p_i(R)=R^\top(X_i-t_0),
\]

\[
u_i(R)=\pi(Kp_i(R)).
\]

投影与有效性谓词必须以原冻结实现为准。

令：

\[
v_i(R)\in\{0,1\}
\]

表示原 OCaMo 的投影有效性。

每特征 Loss：

\[
\ell_i(R)=
-v_i(R)
\sum_{j\in\mathcal N_{10}(i,R)}
\exp\left(
-\frac{\|u_i(R)-e_j\|_2^2}{2\sigma^2}
\right).
\]

核对原 Gaussian 参数、边缘集合、十近邻规则、坐标定义和原数值精度，不以本公式的简写替代真实冻结代码。

全人口目标：

\[
F(R;w)=\sum_{i=1}^{N}w_i\ell_i(R).
\]

原权重可行域：

\[
\mathcal W_N=
\{w:0\leq w_i\leq4,\ \sum_iw_i=N\}.
\]

## 1.2 子集目标与归一化

令：

\[
S\subseteq\{1,\ldots,N\},
\qquad M=|S|.
\]

定义保留比例：

\[
\rho=M/N.
\]

子集原始 Loss：

\[
F_S(R;w)=\sum_{i\in S}w_i\ell_i(R).
\]

本轮必须区分三类目标，不能混合解释。

### A. Native subset objective

\[
\mathcal W_S=
\{w:0\leq w_i\leq4,\ \sum_{i\in S}w_i=M\}.
\]

这是 Subset Numerical Oracle 的主要权重可行域。

子集 Uniform 为所有保留特征 \(w_i=1\)。

### B. Scale-matched subset objective

\[
F_S^{\mathrm{matched}}(R;w)
=
\frac{N}{M}F_S(R;w).
\]

单帧固定子集、固定权重时，正比例缩放不改变 Loss 最优候选的位置，但会改变梯度、曲率、绝对终止容差和累计帧间权重。

用于控制因特征数量变化造成的数值尺度差异。

报告原始目标和 scale-matched 目标，不默认将两者视作相同在线算法。

### C. Background-preserving objective

\[
F_{\mathrm{bg}}(R;w)
=
\sum_{i\in S}w_i\ell_i(R)
+
\sum_{i\notin S}\ell_i(R),
\]

其中：

\[
\sum_{i\in S}w_i=M,\quad 0\leq w_i\leq4.
\]

此版本保持全人口总权重为 \(N\)，只允许筛选人口进行权重调整。

用于区分：

- 只减少需要学习或预测权重的特征；
- 从物理 Loss 中彻底删除特征。

Background-preserving 不保证减少完整 Loss 的求值开销。

禁止在保留比例低于25%时，仍要求所有被删除特征权重为零、保留权重不超过4且总和为N。这是不可行的约束。

空子集明确标记为 EMPTY，不执行除以零、伪造权重或静默补入特征。在线 fallback 在 Validation 冻结。

## 1.3 单特征局部数值响应

对于中心姿态 \(R_c\)、方向 \(u\) 和半径 \(r\)：

\[
D_{i,+}(R_c,u,r)=
\ell_i(R_c\exp(r[u]_\times))-\ell_i(R_c),
\]

\[
D_{i,-}(R_c,u,r)=
\ell_i(R_c\exp(-r[u]_\times))-\ell_i(R_c).
\]

定义 odd response：

\[
a_i=\frac{D_{i,+}-D_{i,-}}{2r},
\]

even response：

\[
c_i=\frac{D_{i,+}+D_{i,-}}{r^2},
\]

signed restoring margin：

\[
m_i=c_i-\frac{2|a_i|}{r}
=
\frac{2\min(D_{i,+},D_{i,-})}{r^2}.
\]

真实响应向量复用 Phase III/IV 的冻结78维定义：

\[
q_i(R_c)=
\left[
\frac{a_i(R_c)}{s_a},
\frac{c_i(R_c)}{s_c}
\right].
\]

使用原 Train 归一化尺度，不在 Validation 或 Historical Test 重估归一化。

明确区分：

\[
q_i^{GT}=q_i(R_{\mathrm{GT}})
\]

和

\[
q_i^{obs}=q_i(\widehat R_t).
\]

前者是特权离线信息；后者可以通过当前合法观测计算，但必须计入实际开销。

Construction 与 held-out response 使用原冻结方向集、半径和容差。

---

# 2. E1 — Response Concentration

## 2.1 研究目标

定量检验所谓“10-90效应”究竟出现在哪些物理量上。

不得仅使用 Loss 绝对值衡量全部几何重要性。

至少计算以下逐特征分数。

### Loss contribution

\[
s_i^L(R)=|\ell_i(R)|.
\]

### Gradient contribution

\[
s_i^g(R)=\|g_i(R)\|_2,
\qquad
g_i=\nabla_\theta\ell_i.
\]

### Curvature contribution

\[
s_i^H(R)=\|H_i(R)\|_F,
\qquad
H_i=\nabla_\theta^2\ell_i.
\]

### Numerical response contribution

\[
s_i^Q(R)=\|q_i(R)\|_2.
\]

另外报告：

\[
s_i^{Q2}(R)=\|q_i(R)\|_2^2.
\]

两者分别反映响应幅度质量与响应能量，不混用。

### Signed restoring and adverse contributions

\[
s_i^+=\sum_{u,r}[m_i(u,r)]_+,
\]

\[
s_i^-=\sum_{u,r}[-m_i(u,r)]_+.
\]

使用冻结尺度进行无量纲化后再跨半径汇总，并分别保留各方向、各半径原始结果。

### Oracle intervention contribution

复用全人口 Numerical Oracle：

\[
s_i^O=|w_i^O-1|\|q_i^{GT}\|_2.
\]

同时记录：

\[
s_i^{Ow}=w_i^O\|q_i^{GT}\|_2.
\]

前者描述 Oracle 对 Uniform 响应的调节幅度，后者描述 Oracle 实际使用的响应质量。

这两项仅为特权离线诊断。

不得将单纯权重数值大认定为几何贡献大。

### Global discriminative contribution

对于已有 Bank 中的候选对：

\[
b_i(R_n,R_f)
=
\ell_i(R_f)-\ell_i(R_n).
\]

分别统计该特征对正确近端偏好和错误远端偏好的贡献。

至少使用原 Numerical Oracle 最佳近端候选、Uniform 最佳竞争远端候选，以及冻结的共同近远候选对。

该项用于判断局部高响应是否同时对应全局几何区分能力。

## 2.2 集中度计算

对任意非负重要性分数 \(s_i\)，按降序排列：

\[
s_{(1)}\geq\cdots\geq s_{(N)}.
\]

定义集中曲线：

\[
C_s(\rho)=
\frac{\sum_{i=1}^{\lceil\rho N\rceil}s_{(i)}}
{\sum_{i=1}^{N}s_i}.
\]

计算：

\[
\rho\in
\{0.01,0.02,0.05,0.10,0.20,0.25,0.50,1.00\}.
\]

同时计算达到指定质量所需的最小人口：

\[
K_\tau=
\min\left\{
k:
\frac{\sum_{i=1}^ks_{(i)}}{\sum_i s_i}
\geq\tau
\right\},
\]

其中：

\[
\tau\in\{0.50,0.80,0.90,0.95,0.99\}.
\]

报告 \(K_\tau/N\)。

计算 participation ratio：

\[
N_{\mathrm{eff}}
=
\frac{(\sum_i s_i)^2}{\sum_i s_i^2}.
\]

以及：

\[
\rho_{\mathrm{eff}}=N_{\mathrm{eff}}/N.
\]

总质量为零的帧单独标记，不将集中度设为100%。

相同分数使用原 feature ID 的确定性哈希打破并列。保留实际选择数量及边界并列规模。

## 2.3 不允许仅研究绝对响应质量

对所选子集 \(S\)，同时计算：

\[
Q_{\mathrm{all}}=\sum_iq_i,
\qquad
Q_S=\sum_{i\in S}q_i.
\]

定义净响应保真误差：

\[
E_Q(S)=
\frac{\|Q_{\mathrm{all}}-Q_S\|_2}
{\|Q_{\mathrm{all}}\|_2+\varepsilon}.
\]

以及丢弃响应的绝对质量界：

\[
B_Q(S)=\sum_{i\notin S}\|q_i\|_2.
\]

验证：

\[
\|Q_{\mathrm{all}}-Q_S\|_2\leq B_Q(S).
\]

若总净响应接近零，单独报告绝对误差和 cancellation ratio：

\[
\kappa_Q=
\frac{\|\sum_iq_i\|_2}{\sum_i\|q_i\|_2}.
\]

避免因为分母接近零得到误导性的相对误差。

同时检验：

- 梯度方向余弦；
- Hessian 特征值和有效秩；
- 正、负曲率响应质量；
- 各旋转轴的响应覆盖；
- 全人口与子集 signed probe 的符号一致性；
- 保留响应对最弱几何方向的覆盖能力。

必要时计算响应二阶矩：

\[
A_S=\sum_{i\in S}q_iq_i^\top,
\]

比较谱、有效秩及主要子空间。

它是响应多样性的诊断量，不称为真实 Fisher information。

## 2.4 结构性零响应分解

复查此前 Uniform 约89.31%结构性零投影人口的结果。

区分：

1. 当前姿态投影无效；
2. 当前局部探针全部无效；
3. GT construction 与 held-out 探针全部无效；
4. 共享有限库全部无效；
5. 可通过数学证书证明在指定连续域内始终无效。

只有第5类可以在相应域内被严格证明无需计算。

计算各种零响应定义之间的混淆矩阵，特别关注当前无效、但在其他候选姿态或 GT 邻域有效的特征。

另外报告：

- 可见但 Gaussian 响应极小；
- 非零 Loss 但近零梯度；
- 低 Loss 但高曲率；
- 高响应但错误 signed descent；
- 最近邻切换与投影边界事件。

## 2.5 数据人口与输出

在完整 Train、Validation 和 Historical Test 人口中计算已有资产能够支持的逐帧指标。

正式 Historical Test 使用全部108条轨迹、4,320帧。

全局候选响应使用全部540个 Bank。

分别报告全人口和有效投影人口内部的集中曲线，避免把“排除视野外特征”与“有效特征内部稀疏性”混为一谈。

输出：

- 各重要性定义的集中曲线；
- 50/80/90/95/99%质量对应的人口比例；
- 不同中心姿态、旋转误差、相机、场景及可见性事件的分层统计；
- 高贡献特征之间的交集；
- 几何方向覆盖及净响应保真结果。

E1 不根据观察结果临时更换主指标。

主要指标为 \(s^Q\)、\(s^L\) 和 signed restoring / adverse contribution，其他作为预先规定的辅助诊断。

---

# 3. E2 — Feature Importance Predictability

## 3.1 研究目标

判断离线真实高响应特征是否可以通过低成本、合法、因果的观测信息识别。

将“重要性预测”与“完整响应预测”严格分离。

本轮不要求预测78维真实响应，不要求拟合 Oracle 权重，也不训练新神经网络。

## 3.2 离线目标

以 E1 的 GT 响应范数为主要目标：

\[
s_i^{GT}=\|q_i^{GT}\|_2.
\]

定义：

\[
y_i^{(\rho)}
=
\mathbf1\left[
i\in\operatorname{Top}_{\lceil\rho N\rceil}(s^{GT})
\right].
\]

保留比例主要使用：

\[
\rho\in\{0.01,0.05,0.10,0.20,0.50,1.00\}.
\]

额外建立：

- GT Loss 贡献标签；
- GT 正恢复贡献标签；
- GT adverse response 标签；
- GT Oracle intervention 标签。

这些标签仅用于离线评价和 Train 内统计映射，不得进入在线筛选函数。

## 3.3 筛选器 A：随机参照

采用确定性 feature hash 生成帧内随机顺序。

使用5个预先冻结种子。

所有预算共享嵌套随机排序。

用于判断重要性筛选是否优于无信息的同人口随机抽样。

正式统计包含种子间波动。

## 3.4 筛选器 B：几何可见性

### B0. Current visibility

直接保留当前姿态投影有效特征。

报告自然保留比例，不能强制将其称为 Top 10%。

另设同人口匹配的随机对照。

### B1. Conservative visibility envelope

令当前姿态为 \(R_c\)，允许局部旋转范围：

\[
d(R,R_c)\leq\eta.
\]

对当前相机坐标点 \(p_i\)，旋转位移满足：

\[
\|p_i(R)-p_i(R_c)\|_2
\leq
2\|p_i(R_c)\|_2\sin(\eta/2)
=b_i.
\]

其中 \(0\leq\eta\leq\pi\)。

对由平面

\[
n_k^\top p\geq0
\]

定义的可见视锥，若存在某个必要平面满足：

\[
n_k^\top p_i(R_c)+\|n_k\|_2b_i<0,
\]

则该点在指定姿态域内必然不满足该必要投影条件，可以安全排除。

必须核对真实投影谓词及图像边界，考虑数值容差。

上述证书只在指定旋转域有效。

若求值器允许离开该域，应重新筛选或回退完整人口。

旋转域至少测试：

- 0.5°；
- 1°；
- 2°；
- 5°；
- 10°；
- 原 native rotvec box 的经过严格证明的覆盖范围。

不得简单将 native cube 的18°单坐标界当作以当前姿态为中心的18° SO(3) 球。

全域筛选使用可证明覆盖整个允许搜索域的保守界。

只允许复用此前 RAEE 数学证书，不恢复旧的重复求值缓存加速路线。

## 3.5 筛选器 C：当前姿态的廉价物理评分

在实际在线更新前外参 \(\widehat R_t\) 上计算：

### C1. Current Loss ranking

\[
s_i=|\ell_i(\widehat R_t)|.
\]

### C2. Image-edge proximity

利用当前投影的最近边缘距离：

\[
s_i=
\exp\left(
-\frac{d_{\mathrm{edge},i}^2}{2\sigma^2}
\right).
\]

区分一次最近邻查询与完整10近邻查询的实际成本。

### C3. Analytical response ranking

\[
s_i^g=\|g_i(\widehat R_t)\|_2,
\]

\[
s_i^H=\|H_i(\widehat R_t)\|_F.
\]

以及联合评分：

\[
s_i^{gH}=
\sqrt{
\frac{\|g_i\|_2^2}{s_g^2}
+
\frac{\|H_i\|_F^2}{s_H^2}
}.
\]

\(s_g,s_H\) 使用 Train 中冻结的非零响应尺度。

固定分支解析响应必须独立标记最近邻切换及可见性变化风险。

它不能作为完整非光滑目标的严格有限响应证书。

### C4. Low-budget numerical response

利用当前姿态的三个旋转轴及正负有限探针，形成廉价数值响应。

优先测试：

\[
r\in\{0.1^\circ,0.5^\circ\}.
\]

每个半径对应中心及六个 signed probes。

冻结单尺度版本及双尺度版本，允许复用共同中心 Loss。

记录真实求值次数。

该方案若复用原 SGDSchaul 七次求值，必须保证信息已经因果可用，不能把事后得到的探针结果伪装成同一次优化开始前的免费信息。

### C5. Diversity-preserving response selection

避免简单 Top-K 全部集中于某一旋转方向。

对当前合法响应构造归一化向量 \(z_i\)。

采用轻量方向分层、图像空间分层或三维方位分层。

作为数值参照，可使用：

\[
A_S=\lambda I+\sum_{i\in S}z_iz_i^\top
\]

的增量 log-determinant：

\[
\Delta_i=
\log(1+z_i^\top A_S^{-1}z_i).
\]

按预先冻结的规则兼顾响应强度和响应多样性。

若精确贪心成本过高，使用 Validation 冻结的分层近似，并完整报告成本和质量差异。

该评分是多样性代理，不是正确标定方向的证明。

## 3.6 筛选器 D：历史信息与非参数参照

### D1. Causal historical selection

利用历史已经付费计算的响应构造轻量记忆。

可按照图像区域、三维体素、方位或合法物理属性分组。

例如：

\[
h_{t,g}=
(1-\alpha)h_{t-1,g}
+
\alpha\,\overline s_{t-1,g}.
\]

第一帧无历史信息时采用冻结 fallback。

禁止假定不同帧的 feature ID 表示同一物理点，除非已有独立验证的合法匹配关系。

### D2. Train-only nonparametric selector

复用 X0、Xphysics、Xnew 及其已有 Train 近邻资产。

仅从 Train 检索近邻，预测：

\[
\widehat s_i=
\frac1k\sum_{j\in\mathcal N_k(X_i)}s_j^{GT}.
\]

或：

\[
\widehat p_i^{(\rho)}
=
\frac1k\sum_{j\in\mathcal N_k(X_i)}y_j^{(\rho)}.
\]

测试 \(k=8,32,128\)。

沿用 Phase IV 模块平衡距离、缺失模式处理与 Train-only 标准化。

分别报告使用完整描述子的性能上界诊断和只使用廉价输入的部署候选。

如果筛选本身必须先构建全部昂贵描述子，其成本必须完整计入 E4。

不训练新的 MLP、SetTransformer 或其他神经网络。

## 3.7 评价指标

令真实目标集合：

\[
T_K=\operatorname{Top}_K(s^{GT}),
\]

实际选择集合为 \(S\)。

报告：

\[
\operatorname{Recall}(S,T_K)
=
\frac{|S\cap T_K|}{|T_K|},
\]

\[
\operatorname{Precision}(S,T_K)
=
\frac{|S\cap T_K|}{|S|},
\]

以及：

\[
\operatorname{Jaccard}
=
\frac{|S\cap T_K|}{|S\cup T_K|}.
\]

最重要的质量指标为：

\[
\operatorname{MassRecall}(S)
=
\frac{\sum_{i\in S}s_i^{GT}}
{\sum_i s_i^{GT}}.
\]

同预算最优质量比：

\[
\operatorname{RelativeCapture}(S)
=
\frac{\sum_{i\in S}s_i^{GT}}
{\sum_{i\in T_{|S|}}s_i^{GT}}.
\]

另外报告：

- adverse response 的质量召回；
- 各旋转方向的响应覆盖；
- 与 GT 响应的 Spearman 相关；
- 有效人口内及全人口内的 PR-AUC；
- 真实高响应概率校准（适用于概率评分）；
- 选择稳定性；
- 选择成本；
- 不同初始误差下的性能退化。

重点分析两种不同难度：

1. 从全部特征中找出可能有效的约10%；
2. 在已有效的特征中进一步找出高响应人口。

若前者很容易而后者仍然困难，必须分别报告，不通过大量结构性零特征人为抬高筛选器性能。

## 3.8 姿态与因果状态

至少使用以下合法姿态状态：

- 原初始外参；
- Original OCaMo 已归档更新前状态；
- Conditional v1 已归档更新前状态；
- N2 已归档更新前状态。

GT 中心只作为特权参照。

按实际 SO(3) 误差分层：

- 0–0.5°；
- 0.5–1°；
- 1–2°；
- 2–5°；
- 5–10°；
- 10°以上。

以 GT 误差分层仅用于离线统计，不得成为筛选器输入。

对在线动态选择器，最终在 E3 中验证其自身状态反馈，而不是仅依赖固定归档轨迹。

---

# 4. E3 — Subset Numerical Oracle and Geometric Ceiling

这是本研究的核心。

其目标不是单独验证子集上的 Loss 数值或局部响应，而是完整检验：

少数特征是否足以重构一个具有正确几何性质、能够支持实际在线外参恢复的目标函数。

必须尽可能复现原 Numerical Oracle 从 F2/F4 到 Phase IV 的完整评价链。

## 4.1 严格区分三类 Oracle

### A. Full Numerical Oracle

原冻结 Numerical Oracle。

保留原权重及实际构造算法，作为权威参照。

### B. Subset Numerical Oracle

对于固定子集 \(S\)，复用原 Numerical Oracle 的数学构造和真实求解器，在新的子集可行域 \(\mathcal W_S\) 下重新求解。

不能简单将原权重截断后称为 Subset Numerical Oracle。

### C. Subset Global-margin Oracle

利用完整有限候选矩阵直接求解近远候选偏好的最优权重。

该参照描述子集权重空间的有限景观表达能力。

它使用了比 Numerical Oracle 更多的候选库特权信息，两者必须独立统计。

## 4.2 正式实验矩阵

主要保留比例：

\[
\rho\in\{0.01,0.05,0.10,0.20,0.50,1.00\}.
\]

E3 主筛选策略包括：

1. GT response-norm Top-K；
2. GT Loss-magnitude Top-K；
3. GT Oracle-intervention Top-K；
4. 同人口随机筛选；
5. Current visibility；
6. Conservative visibility envelope；
7. Current Loss Top-K；
8. Current numerical response Top-K；
9. Validation 冻结的最佳廉价合法评分；
10. 全人口参照。

对于自然人口筛选策略，同时提供实际人口和同人口随机参照。

相同子集按 feature ID 集合哈希去重，复用完全相同的计算结果，不重复求解。

E3 静态正式评价覆盖上述策略和适用保留比例。

在线全量矩阵在 Historical Test 前冻结：

- 全人口 Uniform；
- 全人口 Numerical Oracle；
- 原 Conditional v1；
- 原 N2；
- GT response Top 1/5/10/20/50% Subset Numerical Oracle；
- 随机 Top 5/10/20% Subset Numerical Oracle；
- 自然人口 Conservative visibility Subset Numerical Oracle；
- 至少两个经过 Validation 冻结的合法选择器，各自测试 Top 5/10/20%；
- 对应的 Subset Uniform。

主在线实验必须覆盖全部108条 Historical Test 轨迹。

辅助消融至少覆盖：

- 原全人口 Oracle 权重截断；
- 截断后重新投影到 \(\mathcal W_S\)；
- 重新求解的 Subset Numerical Oracle；
- Background-preserving Oracle；
- Scale-matched Subset Oracle。

截断结果必须记录原权重质量损失与重新投影改变量。

所有静态和在线条件在正式 Historical Test 开始前形成机器可读矩阵。

可通过 Train/Validation 确定辅助消融的具体准入条件、成本和数量，但不得根据 Historical Test 结果选择有利筛选器或删除正式条件。

## 4.3 原 Numerical Oracle 的完整数值构造

恢复原 F4 numerical oracle 的真实源码、构造方向、半径、bias tolerance、一级优化及二级选择目标。

原主要参照使用：

\[
\delta=0.01^\circ.
\]

保留原 tolerance frontier：

\[
\delta\in\{0,0.01,0.05,0.1,0.25\}^\circ.
\]

主要 E3 矩阵使用 \(\delta=0.01^\circ\)。

完整 frontier 额外覆盖：

- Full Numerical Oracle；
- GT response Top 1/5/10/20/50%；
- 同人口随机 Top 10%；
- 最佳合法筛选器 Top 5/10/20%。

定义子集归一化聚合响应：

\[
a_S(u,r;w)
=
\frac1M\sum_{i\in S}w_i a_i(u,r),
\]

\[
c_S(u,r;w)
=
\frac1M\sum_{i\in S}w_i c_i(u,r).
\]

在数学上，若构造约束为：

\[
c_S(u,r;w)\geq\gamma,
\]

\[
|a_S(u,r;w)|\leq\delta\gamma,
\]

则：

\[
m_S(u,r;w)
\geq
\gamma\left(1-\frac{2\delta}{r}\right).
\]

在 \(\gamma>0\) 且 \(r>2\delta\) 时，获得相应构造探针上的正恢复裕量。

上述公式解释 bias–curvature 约束的数学机制。实际一级和二级求解必须严格复用原 Numerical Oracle 源码中经确认的约束、归一化和容差，不能以简化公式替换原算法。

若原实现与上述表示存在差异，先通过原资产重建和源码核查确定准确公式，并写入 SGR 协议。

至少先在 Validation 上使用完整人口重建原冻结 Numerical Oracle。

核对：

- 原权重可行性；
- 构造目标值；
- 原 bias tolerance；
- 一级求解结果；
- 二级目标值；
- 保留探针表现；
- 原始权重及重新求解权重之间的等价性。

如权重不唯一，不要求逐元素一致；必须核对一级及二级目标、实际响应和已冻结容差。

不得在 Full Oracle 对照尚未通过时开始正式子集实验。

## 4.4 Subset Max-margin LP

除原 Numerical Oracle 构造外，建立独立的局部最大 signed restoring margin 参照。

\[
\max_{w,\gamma}\gamma
\]

满足：

\[
\frac1M
\sum_{i\in S}w_iD_{i,\pm}(u,r)
\geq
\frac{r^2}{2}\gamma
\]

对于所有 construction 方向、半径及正负号成立。

并且：

\[
w\in\mathcal W_S.
\]

这是 LP。

它用于区分：

- 原 Numerical Oracle 的特定构造是否不足；
- 子集权重空间本身是否缺乏局部恢复能力。

保留两者的独立见证，不混用标签。

## 4.5 Response reconstruction QP

复用原 Full Numerical Oracle 的78维归一化目标响应：

\[
q_O^*=
\frac1N\sum_iw_i^Oq_i.
\]

构造：

\[
P_S=
\frac1M[q_{i_1},\ldots,q_{i_M}].
\]

求解：

\[
\min_{w\in\mathcal W_S}
\frac1{78}\|P_Sw-q_O^*\|_2^2.
\]

同时报告匹配绝对响应尺度的结果。

这一 QP 回答：

只保留少量特征时，是否仍然能够近似重构原全人口 Oracle 的几何响应。

不得将 QP 误差小直接等同于全局 Loss 正确。

## 4.6 可选背景保留参照

在相同子集上，构造：

\[
q_{\mathrm{bg}}(w)=
\frac1N
\left[
\sum_{i\in S}w_iq_i+
\sum_{i\notin S}q_i
\right].
\]

分别求解原 Numerical Oracle 适配、局部 LP 和响应 QP。

用于判断只学习少数特征权重是否足以修复全人口 Loss，而不需要删除其他物理 Loss 项。

Background-preserving 需要原始全人口非选中特征响应或 Loss 的固定背景项。

不得忽略该背景项。

## 4.7 局部几何全面验证

正式使用全部4,320个 Historical Test 帧。

复用原 F2/F4 construction 和 held-out 方向与半径。

保留 Phase IV 的全部主要局部评价。

至少报告：

- Construction curvature；
- Construction bias；
- Construction correct-direction rate；
- Held-out correct-direction rate；
- Held-out worst signed margin；
- P05 signed margin；
- 最弱旋转方向；
- 平均绝对偏置；
- Hessian 有效秩和谱；
- 方向覆盖；
- 几何有效质量；
- 零响应和平坦景观；
- 最近邻切换及可见性事件；
- LP/QP 可行率；
- 数值求解失败率；
- 不确定证书比例。

尤其复现原 Numerical Oracle 在独立方向和独立半径上的评价方式。

筛选器、权重求解器、construction 和 held-out evaluation 必须保持独立。

GT-response 筛选只允许使用 construction response 作为筛选依据。

不能使用 held-out response 来选子集，再将这些 held-out probes 当作独立验证。

E1 全响应集中度可以作为描述性统计，但不得进入 E3 的筛选决策。

## 4.8 完整有限候选库验证

使用 Phase IV 的540个共享候选库。

评价帧索引：

`[0, 9, 19, 29, 39]`

令：

\[
E_{ji}=\ell_i(R_j).
\]

对子集 \(S\)：

\[
E_S=E[:,S].
\]

每种子集目标统一重评分：

\[
L_S=E_Sw_S.
\]

比较：

- Subset Uniform；
- 截断后的 Full Numerical Oracle；
- Subset Numerical Oracle；
- Subset Max-margin Oracle；
- Subset Response-QP Oracle；
- Subset Global-margin Oracle；
- Full Numerical Oracle；
- Full Uniform。

报告0.5°、1°、2°阈值下：

\[
\mathcal B_n(\epsilon)=
\{R\in\mathcal B:d(R,R_{GT})\leq\epsilon\},
\]

\[
\mathcal B_f(\epsilon)=
\mathcal B\setminus\mathcal B_n(\epsilon).
\]

定义：

\[
L_n=\min_{R\in\mathcal B_n}F_S(R),
\]

\[
L_f=\min_{R\in\mathcal B_f}F_S(R),
\]

\[
\Delta_{\mathrm{geo}}=L_f-L_n.
\]

复用 Phase IV 数值容差，并同时报告每特征归一化裕量和原目标尺度裕量。

报告：

- Best-bank SO(3) mean/median/P90/P95；
- 0.5°、1°、2°成功率；
- Near/far/ambiguous preference；
- 竞争远端候选数量；
- 容差内最差并列解误差；
- GT Loss；
- 最优近端 Loss；
- 最优远端 Loss；
- Flat landscape；
- Boundary optimum；
- 相对 Full Oracle 的匹配差值。

为避免旧 Bank 偏向此前模型，额外使用冻结 refinement 规则从各新子集方法的候选出发生成新候选。

新增候选统一加入公共 Bank，对全部比较方法重新评分。

原540个 Bank 的结果和增强公共 Bank 的结果分开保留。

## 4.9 Subset Global-margin Oracle

在固定子集权重空间内定义：

\[
\Gamma_\epsilon(\mathcal W_S)
=
\max_{R_n\in\mathcal B_n}
\max_{w\in\mathcal W_S}
\min_{R_f\in\mathcal B_f}
w^\top
[\ell_S(R_f)-\ell_S(R_n)].
\]

对于固定 \(R_n\)，求解 LP：

\[
\max_{w,\gamma}\gamma
\]

满足：

\[
w^\top
[\ell_S(R_f)-\ell_S(R_n)]
\geq\gamma,
\quad
\forall R_f\in\mathcal B_f.
\]

采用 Phase IV 已验收的 constraint generation。

首先利用：

- GT；
- Full Numerical Oracle 的最佳近端候选；
- Subset Numerical Oracle 的最佳近端候选。

产生可行下界。

必要时枚举其他近端候选，或通过乐观上界：

\[
m_i=\min_{R_n\in\mathcal B_n}\ell_i(R_n),
\]

\[
U_S=
\max_{w\in\mathcal W_S}
\min_{R_f\in\mathcal B_f}
w^\top[\ell_S(R_f)-m_S]
\]

约束尚未枚举的最优值。

保持：

- FEASIBLE_WITNESS；
- RULED_OUT；
- UNRESOLVED。

三类明确区分。

正裕量见证需完整检查所有远端候选、非负性、上限、总权重和数值容差。

求解超时不能判为不可行。

除非相应数学权重空间具有严格包含关系，否则不同保留比例间不强制要求最优裕量单调。

特别注意，\(\sum w=M\) 和固定上限4使不同人口可行域不一定简单嵌套。

不要把不同可行域之间的数值差异错误地解释为求解器失败。

## 4.10 独立扩展验证

必须完整覆盖540个固定帧。

首先在 Phase IV 已归档的独立扩展候选库中评价所有新的子集见证。

其次采用原 Phase IV 冻结规则生成针对新子集目标的独立 adversarial refinement。

复用原规则：

- 64点 shifted native grid；
- 已冻结原库；
- 0.5°、1°、2°近远阈值；
- 0.75°、0.25°、0.05°局部尺度；
- 每尺度26个方向；
- 固定远端 incumbent 选择；
- 原 native 搜索域；
- 原去重与数值规则。

具体实现以原 EXTENSION_BANK_FREEZE 为准。

见证和子集在扩展验证前冻结，不使用扩展结果重新选择子集或修正权重。

分别统计：

1. 原 Bank 正裕量；
2. 已归档 Phase IV 扩展库上的见证保留；
3. 新子集自身扩展库上的见证保留；
4. 新公共扩展库上的见证保留；
5. 固定近端见证失效；
6. 允许近端候选重选后的偏好；
7. 远井反转比例；
8. 最差并列 SO(3)；
9. 新增物理候选数。

对于某个见证失效，不直接宣称该子集在扩展库中不存在其他可行权重。

如进行扩展库重新求解，单独标记为新的离线表达能力诊断，不能充当独立见证泛化结果。

不把有限库结论外推为连续 SO(3) 全局最优证明。

## 4.11 累计目标全面评价

原累计目标保持：

\[
\bar F_T(R)
=
\frac1T\sum_{t=1}^T F_t(R).
\]

对子集：

\[
\bar F_{S,T}(R)
=
\frac1T\sum_{t=1}^TF_{S_t,t}(R).
\]

分别使用 native subset 和 scale-matched subset。

不得将逐帧除以 \(M_t\) 后的目标混入原累计目标。

评价：

\[
T\in\{1,5,10,20,40\}.
\]

在全部108条正式轨迹上计算：

- 累计 construction/held-out correct rate；
- 累计最弱 signed margin；
- 累计偏置与曲率；
- 累计几何有效质量；
- 近远候选偏好；
- 当前目标到累计目标的偏好反转；
- 最佳候选 SO(3)；
- 完整轨迹覆盖率。

必须在同一物理姿态上跨帧求值，不能把各帧独立最优值的平均数当作累计最优结果。

累计目标使用逐帧已冻结的子集与权重历史。

不在看到未来帧后重新选择此前子集。

重点判断少数特征的方向覆盖能否通过时间积累得到补偿。

## 4.12 完整原式在线标定

复现原 Numerical Oracle 的在线评价。

全人口和子集采用相同观测序列、初始外参和冻结 SGDSchaul 更新逻辑。

对于原式固定七次 Loss 评价、burn-in、更新顺序、学习率、边界处理和终止行为，完全复用原实现。

区分四类在线回放。

### A. Privileged subset + privileged weights

使用 GT construction response 选择子集并求解 Numerical Oracle。

这是完整的子集几何上限参照。

### B. Observable subset + privileged weights

使用当前合法姿态选择子集，但对子集使用 GT Numerical Oracle 权重。

用于分离筛选误差和权重预测误差。

子集随算法自身在线状态变化。

Oracle 权重不得影响筛选器输入。

### C. Observable subset + Uniform weights

使用合法筛选器和 Uniform 权重。

完全不访问 GT 或真实 response。

这是当前无需新训练即可进行的实际可部署参照。

### D. Observable subset + Frozen learned policy

仅在 E4 实现通过身份和投影适配检查后执行。

复用已有冻结模型，不训练新模型。

明确其输入人口、上下文及投影可行域已经改变。

不能把该对照的失败直接解释为未来子集专用训练必然失败。

对所有正式在线轨迹报告：

- 全40帧 SO(3) 误差序列；
- 最终 SO(3) mean/median/P90/P95；
- 0.5°、1°、2°稳定恢复率；
- 连续五次有效新输出的稳定恢复时间；
- Restricted mean recovery time；
- 实际新输出比例；
- 实际变化输出比例；
- Loss 演变；
- 误差改善和恶化比例；
- 失败及缺失原因；
- 每帧选择人口及变化；
- 筛选错误与在线轨迹退化的关系。

注意：子集若随着当前姿态变化，应在一次优化开始前固定选择集合和权重，在该次求值过程中保持不变。

禁止在每个候选姿态上重新 Top-K，再将变化后的目标称为同一个固定 Loss。

## 4.13 搜索与优化器验证

核心在线评价必须包含原式 SGDSchaul。

额外对下列参照进行 BOBYQA 和 Analytical Trust：

- Full Numerical Oracle；
- GT response Top 5/10/20% Subset Numerical Oracle；
- 最佳合法选择器 Top 5/10/20% Subset Numerical Oracle；
- 对应 Subset Uniform。

保持原 Line B 冻结优化器参数。

分别测试：

- 原固定23.165933 ms；
- 2% 帧间预算；
- 5% 帧间预算。

使用 Phase IV 三种计时口径：

1. Optimizer-only；
2. Kernel-ready end-to-end；
3. Archive-to-output end-to-end。

保留五次稳定新输出规则、真实到达时间、deadline、禁止借用未来时槽等原约束。

对于特权 Oracle，分别记录：

- Oracle 权重已经预先提供条件下的优化器效率；
- 真实 Oracle 数值求解成本。

不得把预先取得 GT 权重的回放称为实际可部署的端到端算法。

主要实际部署参照是合法筛选器与 Uniform 或经过适配的冻结学习模型。

对匹配状态和相同子集 Loss，复用 A/B/C/G：

\[
A=d(R_{\mathrm{local}},R_{\mathrm{bank}}),
\]

\[
B=d(R_{\mathrm{bank}},R_{GT}),
\]

\[
C=d(R_{\mathrm{local}},R_{GT}),
\]

\[
G=F_S(R_{\mathrm{local}})-F_S(R_{\mathrm{bank}}).
\]

报告 S0–S4、Search-rescuable、Search-harmful 及净潜在收益。

不得将 A/B/C 相加解释为独立误差分量。

不恢复 Grid+BOBYQA 或 Grid+Trust 在线部署。

## 4.14 E3 最终综合分析

对每个保留比例绘制完整能力曲线：

- 原始 Loss 质量保留；
- GT numerical response 质量保留；
- 局部 Numerical Oracle 正确率；
- Max-margin LP；
- Response reconstruction QP；
- Finite-bank 成功率；
- Global-margin 可行性；
- 独立扩展见证保留率；
- 累计几何能力；
- 原式在线恢复；
- 严格实时预算恢复。

将 GT 特权筛选、合法筛选和随机筛选并列。

特别分析可能出现的三种情况：

1. Top-K 保留大量响应质量，却不能维持三维旋转几何覆盖；
2. Subset Oracle 有更好的几何性质，但合法筛选无法获得同类子集；
3. Subset Oracle 几何与全人口相近，但更小人口使在线恢复明显改善。

不能仅凭单项正结果宣布 Feature Selection 已经解决 Line A。

---

# 5. E4 — Computational Feasibility

## 5.1 研究目标

验证筛选是否可以带来真实的端到端加速，而不是理论上减少了特征数量。

特别区分：

- 筛选前仍需对全部特征构建昂贵描述子；
- 筛选真正发生在昂贵描述子计算之前。

## 5.2 三种部署架构

### Pipeline A — Full baseline

完整人口：

原始观测 → 完整描述子 → 完整网络 → 权重投影 → 完整 Loss → 优化器。

复现原 N2 和 N3 的实际开销。

### Pipeline B — Predictor-only reduction

原始观测 → 廉价筛选 → 选中特征描述子 → 选中特征网络 → 背景权重补全 → 完整 Loss → 优化器。

背景使用 Uniform。

用于验证仅减少学习人口的收益。

### Pipeline C — Full subset reduction

原始观测 → 廉价筛选 → 选中特征描述子 → 选中特征网络或 Uniform → 子集权重投影 → 子集 Loss → 优化器。

用于验证完整稀疏部署。

额外提供合法筛选 + Uniform 的无网络控制。

现有 N2 SetTransformer 的上下文随子集变化，不能假设与完整人口输出相同。

若复用冻结网络，单独比较：

- 全人口网络后截取；
- 只对选中人口执行网络；
- 保留廉价全局上下文的已有兼容实现（若可无训练复用）。

不在本阶段训练新的上下文模块。

## 5.3 成本模型

按阶段测量：

\[
T_{\mathrm{total}}=
T_{\mathrm{input}}
+
T_{\mathrm{select}}
+
T_{\mathrm{desc}}
+
T_{\mathrm{network}}
+
T_{\mathrm{projection}}
+
T_{\mathrm{loss}}
+
T_{\mathrm{opt}}
+
T_{\mathrm{publish}}.
\]

归档端到端口径另外计入实际处于关键路径上的 R2/恢复成本。

定义加速比：

\[
S(\rho)=
\frac{T_{\mathrm{full}}}{T_{\mathrm{subset}}(\rho)}.
\]

定义净节省：

\[
\Delta T(\rho)=
T_{\mathrm{full}}-T_{\mathrm{subset}}(\rho).
\]

若：

\[
T_{\mathrm{select}}
\geq
T_{\mathrm{full,downstream}}
-
T_{\mathrm{subset,downstream}},
\]

则筛选没有带来净计算收益。

不得忽略全人口廉价评分所需的投影、近邻查询、数值探针、排序和内存搬运。

## 5.4 实际 benchmark

在同一硬件、相同线程配置、相同输入状态和明确计时边界下做匹配比较。

报告：

- P50、P90、P95、P99；
- 最大时延；
- CPU time；
- Wall time；
- 实际 Loss 调用次数；
- 投影点数量；
- 最近邻查询次数；
- Descriptor 数量；
- Network 输入 token 数；
- Peak RAM；
- 临时盘；
- 序列化及恢复成本；
- 首次有效输出时间；
- Deadline miss rate。

分别记录：

- Cold start；
- Warm execution；
- 固定成本；
- 人口相关成本；
- 真实硬件型号、逻辑核及线程设置。

不将不同 CPU 的历史耗时直接作为公平匹配比较。

严格实时 benchmark 单线程隔离。

离线矩阵和 LP/QP 可以使用实测最优的多核分片方式。

采用 Train/Validation 进行重复测量、验证耗时模型，并冻结正式 benchmark 规则。

Historical Test 报告全部准入条件的真实在线时延。

## 5.5 计算与几何联合 Pareto 分析

针对保留比例和筛选器构造 Pareto 图。

横轴：

- 实际端到端耗时；
- 实际计算预算。

纵轴分别使用：

- MassRecall；
- Held-out geometry；
- Bank 0.5°成功率；
- 0.5°稳定恢复率；
- 最终 SO(3) 误差。

重点判断是否存在能够同时满足：

1. 较高响应质量保留；
2. 较强子集 Oracle 几何能力；
3. 明确正端到端收益；
4. 接近原 OCaMo 时间预算；

的筛选策略。

实际23.165933 ms、2%及5%预算分别标注。

不能仅以网络推理加速倍数宣称整个系统实时。

---

# 6. 数值处理与工程验收

## 6.1 数值精度

- SO(3)、逐特征响应、LP/QP 和最终证书采用 float64。
- 已有冻结网络继续保持原推理精度。
- 若矩阵存储使用较低精度，必须通过重评分和最终见证的 float64 独立检查。
- 使用稳定 SO(3) 对数或等价稳定旋转距离实现。
- 保留投影无效、缺失值、非有限值及数值退化状态。
- 不以任意插值或零填充伪造缺失物理响应。

## 6.2 LP/QP 数值证书

优先复用已有 HiGHS/LP 和 Phase IV QP 实现。

记录：

- Primal feasibility；
- Dual feasibility；
- 最优性上下界；
- 绝对与相对 gap；
- 迭代数；
- Wall time；
- Timeout；
- 数值缩放；
- 实际权重和约束残差。

对每个正全局裕量见证，独立扫描所有对应远端候选。

对于近零裕量情况，使用冻结容差，不根据结果调整判断阈值。

保留完整求解失败人口。

## 6.3 缓存与数据复用

缓存身份必须绑定：

- 原始帧身份；
- 特征顺序；
- 子集 feature ID 哈希；
- 中心姿态；
- 方向、半径；
- 候选库身份；
- 权重可行域；
- 目标归一化方式；
- 物理求值器版本；
- 输入和代码 SHA-256。

同一物理候选、同一帧的原始逐特征 Loss 尽可能只计算一次。

通过选择矩阵列和统一矩阵乘法复用结果。

避免为每个筛选器重复生成全部原始投影和 Loss 矩阵。

离线缓存不得进入在线性能测试的真实成本路径，除非该缓存确实能够在因果部署条件下取得且已完整计费。

## 6.4 工程必测项

正式科研计算前完成：

1. 全人口 Numerical Oracle 与原结果的重建；
2. 全人口 Uniform 原 Loss 重建；
3. 子集矩阵重评分与直接物理求值一致性；
4. 特征 ID 对齐与排序一致性；
5. 子集权重约束；
6. Scale-matched 单帧 argmin 不变性；
7. Background-preserving 正确性；
8. 可见性证书的反例及边界测试；
9. 空人口处理；
10. 低响应但关键方向的合成反例；
11. LP/QP 合成可行与不可行问题；
12. Global-margin 证书核验；
13. Held-out 与筛选、求解之间的访问隔离；
14. 真实在线状态筛选的因果性；
15. Deadline-aware clock 正确性；
16. 断点恢复及重复任务跳过；
17. 独立 R2 回读。

不能仅因为程序可运行就正式开启 Historical Test。

---

# 7. 正式实验设计与统计

## 7.1 冻结人口

沿用原场景划分：

| Split | 场景 | 轨迹 | 每轨帧数 |
|---|---:|---:|---:|
| Train | 14 | 84 | 40 |
| Validation | 4 | 24 | 40 |
| Historical Test | 18 | 108 | 40 |

正式 Historical Test：

- 4,320帧；
- 540个共享候选库；
- 540个原独立扩展库；
- 全108条在线轨迹。

不得根据计算过程中观察到的结果挑选有利场景或相机。

明确这是已经在以前研究中使用过的 Historical Test，而不是未经曝光的独立新数据集。

本轮重新冻结只保证新实验规则在新结果访问之前固定，不消除历史开发选择造成的局限。

## 7.2 阶段顺序

### Stage 0 — Recovery and parity

恢复权威资产，完成工程测试及 Full Oracle 对照。

### Stage 1 — Train/Validation

完成：

- E1 集中度统计；
- E2 筛选器开发；
- E3 子集数值和在线 Pilot；
- E4 性能 benchmark；
- 实际剩余资源估算。

利用 Validation 选择正式廉价筛选器及预先定义的 fallback。

建议冻结两个合法筛选器：

- 最低成本、达到预定响应捕获要求的选择器；
- 在实际预算约束下，质量—成本 Pareto 表现最好的选择器。

比较选择规则必须在查看 Validation 结果前写入协议。

若没有选择器满足要求，仍保留最佳实际可实现参照，明确标记未达到准入目标，不虚构成功。

### Stage 2 — PRETEST_FREEZE

生成并独立回读：

`SGR_PRETEST_FREEZE.json`

冻结：

- E1–E4 正式人口；
- 所有指标；
- 筛选器及参数；
- 特征预算；
- Oracle 目标与数值约束；
- 候选库及独立扩展规则；
- 在线资源矩阵；
- Seed；
- 数值容差；
- 失败处理；
- 统计；
- 输入及代码哈希；
- 全部正式任务清单。

### Stage 3 — Full Historical Evaluation

执行所有冻结任务。

不中途根据 Historical Test 结果调整模型、筛选器或主要实验矩阵。

### Stage 4 — Final Attribution

整理全部结果、负结果及尚未解决的问题，完成正式研究交付。

## 7.3 统计方法

主要比较使用相同场景、相同轨迹、相同帧、相同候选库的配对结果。

沿用：

- 2,000次场景 bootstrap；
- 95%置信区间；
- 原冻结 bootstrap seed 20261130。

不将4,320帧或540个库视为独立场景样本。

报告全部预先定义的比较。

0.5°为主要几何阈值，1°、2°为辅助阈值。

Top 10%为主要研究预算，其他保留比例用于完整稀疏前沿。

正式报告包括：

- 配对绝对差；
- 相对变化；
- 场景级分布；
- 覆盖率；
- 置信区间；
- 随机种子变异；
- 数值未决比例；
- 必要的多重比较敏感性分析。

对于大矩阵探索性比较，明确区分预设主要比较和描述性辅助结果。

不得将缺失或未决样本静默剔除后报告更有利的成功率。

---

# 8. 预先确定的研究判断

以下为科研判断基准，不用于删除正式实验或根据 Test 结果更换筛选器。

## 8.1 Sparsity

重点检验 Top 10% 是否能够保留90%以上的真实 numerical response 幅度质量。

同时报告净响应、方向覆盖和 adverse response。

若只能保留 Loss 数值而不能保留几何响应，则结论为 Loss 稀疏而非几何信息稀疏。

## 8.2 Predictability

判断合法廉价筛选器是否显著优于同人口随机选择，并接近 GT Top-K 的质量捕获能力。

特别关注 Top 10% 的：

- MassRecall；
- RelativeCapture；
- adverse response coverage；
- 高误差初始姿态下的性能；
- 净筛选成本。

## 8.3 Geometric sufficiency

判断 Subset Numerical Oracle 是否接近 Full Numerical Oracle。

Top 10% 的预设参考标准：

- 原 held-out 正确率下降不超过5个百分点；
- 0.5°有限库成功率下降不超过5个百分点；
- 公共扩展见证保留率下降不超过5个百分点；
- 原式在线0.5°稳定恢复率下降不超过5个百分点。

同时报告最终 SO(3) 误差、方向覆盖和完整置信区间。

这些是工程和科研参考容差，并非既有已验证行业标准。

只有相应场景配对置信区间支持该容差时，才可宣称统计意义上的非劣效。

若未满足标准，不一定意味着该子集没有任何价值，完整稀疏前沿仍然必须保留。

## 8.4 Computational value

要求在真实端到端计时中获得正净收益。

分别判断：

- 是否降低模型训练和推理所需人口；
- 是否降低描述子计算；
- 是否降低实际 Loss 求值；
- 是否达到原 OCaMo 时间预算。

达不到严格实时预算，不等于没有加速价值，但不能称为实时部署成功。

## 8.5 后续训练准入

本轮不启动正式新网络训练。

依据 E1–E4 结果提供下一阶段是否值得推进的建议：

- 若 GT 子集 Oracle 良好、合法筛选也良好：建议开展子集专用权重训练。
- 若 GT 子集 Oracle 良好、合法筛选差：优先研究重要性可辨识性。
- 若子集 Oracle 本身几何能力不足：优先调整保留比例及方向覆盖策略。
- 若几何与筛选均良好但实际耗时仍高：优先研究筛选和描述子计算开销。
- 若硬筛选无优势但高响应监督有潜力：保留后续全上下文、重点监督路线。

不能仅因 E1 稀疏性成立就自动启动训练。

---

# 9. 部署与资源安排

## 9.1 资产与执行环境

采用已经验收的 R2-first、Stateless Compute 工作流。

优先使用：

- 已有 R2 数学响应和候选矩阵；
- 现有获准本地控制端；
- Kaggle 免费 CPU Batch；
- 已验收的短期对象授权；
- 任务级独立持久化。

不恢复 RunPod 网络卷。

不启用新增付费 GPU 或 CPU。

不通过额外账号绕过平台资源限制。

## 9.2 分阶段资源验证

首先完成小规模真实 Train/Validation Pilot。

测量：

- 单帧集中度计算；
- 单帧 E2 筛选；
- 单帧 Subset Numerical Oracle；
- 单帧 LP/QP；
- 单个完整 Bank；
- 独立扩展；
- 单条40帧在线轨迹；
- 输入恢复与输出上传；
- 内存及临时盘峰值。

根据真实吞吐给出：

- 正式任务总量；
- Worker-hours；
- Session-hours；
- 存储增量；
- 请求数量；
- 并发与关键路径；
- 预估 R2 费用。

本轮不能直接将 Phase IV 单轨成本作为 SGR 的实际计算成本。

## 9.3 并行与流水线

E1/E2、E3 局部几何、E3 有限库、E3 在线回放及 E4 分为独立可恢复任务队列。

按轨迹组织原始资产复用。

同一帧的不同筛选器和保留比例优先复用已恢复响应及矩阵。

采用通过实测的离线多核并行。

在线 benchmark 使用独立单线程资源，不与其他重负载实验竞争 CPU。

根据实际免费配额安排并发，避免机械重复计算。

若完整实验矩阵超出当前资源边界，优先完成核心任务并报告剩余范围；不得悄然降低正式人口、减少主要比较或启动收费资源。

## 9.4 自动补位

复用此前 Phase IV 已配置及验收过的 CLI 批处理和动态定时任务机制。

首先确认当前控制端及实际定时触发能力仍然有效。

若存在已验收独立调度器，直接使用。

否则：

- 依据真实 Batch 吞吐估计结束时间；
- 设置动态一次性补位任务；
- 结束后独立验收；
- 清理授权；
- 自动提交下一批；
- 发布唯一最新接续入口；
- 安排下一次补位。

保持队列互不重叠，避免高频重复监督。

若需要本机 Codex 可用，应明确报告依赖。

不得将配置成功等同于自动触发已经通过实测。

---

# 10. 正式结果交付

遵守永久 Mandatory Research Delivery 规范。

本轮至少交付：

`PROTOCOL.md`

`SGR_PRETEST_FREEZE.json`

`ENGINEERING_ACCEPTANCE.json`

`E1_RESPONSE_CONCENTRATION.md`

`E2_IMPORTANCE_PREDICTABILITY.md`

`E3_SUBSET_NUMERICAL_ORACLE.md`

`E3_GLOBAL_GEOMETRIC_CEILING.md`

`E3_CUMULATIVE_AND_ONLINE_EVALUATION.md`

`E4_COMPUTATIONAL_FEASIBILITY.md`

`FINAL_SPARSE_RESPONSE_ATTRIBUTION.md`

`RESOURCE_AND_DEPLOYMENT_REPORT.md`

`FINAL_ACCEPTANCE.json`

`RESTORE.md`

完整机器可读统计、图表、源代码、配置、数值见证索引、逐任务回执及原始数据索引。

正式图表至少包括：

1. Loss contribution concentration curves；
2. Gradient and curvature concentration curves；
3. Numerical response concentration curves；
4. Structural-zero population decomposition；
5. High-response selection precision/recall curves；
6. MassRecall versus retained fraction；
7. Selector performance versus initial rotation error；
8. Directional coverage and response reconstruction；
9. Subset Numerical Oracle local geometry curves；
10. Numerical Oracle bias-tolerance frontiers；
11. Finite-bank geometric success versus retained fraction；
12. Global-margin feasibility and unresolved coverage；
13. Independent-extension witness retention；
14. Cumulative geometry comparison；
15. Full online recovery curves；
16. Final SO(3) error distribution；
17. Stage-wise computational cost；
18. Geometry–latency Pareto frontier。

将所有正式交付物按既有项目规范整理进入 R2，形成独立权威 manifest。

将完整科研报告、统计、图表、执行代码、冻结协议及 R2 恢复索引正式提交至既有 GitHub 科研分支。

更新跨阶段科研索引。

不上传未经授权的原始数据、长期凭据或临时签名 URL。

从远端 R2 和 GitHub 独立回读验收。

关闭相关 Session、清理短期授权及定时任务。

完成正式科研交付后才能标记 COMPLETE。

---

# 11. 最终需要回答的科研问题

最终报告应以以下六个问题组织，而不是仅堆积实验表格。

1. 10-90效应是否同时存在于 Loss、梯度、曲率、真实数值响应及全局区分能力？

2. 稀疏性主要来自视野外的结构性零特征，还是在有效特征内部仍存在高度集中的几何贡献？

3. 少量真正重要的特征能否通过当前合法观测、廉价物理量或历史信息可靠识别？

4. Subset Numerical Oracle 是否能够在局部、有限全局景观、独立扩展景观、累计目标和在线恢复上接近 Full Numerical Oracle？

5. 只预测少量特征的权重，与从物理目标中完全删除其余特征，哪一种更有科研和部署价值？

6. 是否存在值得开展后续子集专用权重网络训练的明确证据？

本轮必须保留所有负结果、不确定数值证书、资源限制及未验证的因果假设。

完成 E1–E4 后停止新增计算，提交正式科研结论及下一阶段建议，不自动进入网络训练。