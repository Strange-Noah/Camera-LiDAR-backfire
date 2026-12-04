# OCaMo Ceiling — Phase IV: Final Evaluation and Ceiling Attribution

## 0. 正式科研范围修订

本轮为整个 OCaMo Ceiling 研究的最终科研计算阶段。

取消原 Stage R 四组追加种子训练，保留已经验收的全部 Stage A/V/X 结果及其负结果。明确记录该修订发生在本轮 Historical Test 开启之前，不伪造 Stage R 完成状态。

本轮完成三个正式模块：

- Module I：Final Historical Test；
- Module II：Search Ceiling；
- Module III：Descriptor Ceiling。

不再增加正式神经网络训练轮次，不重新设计描述子、Loss 或网络架构，不试图通过调整超参数救活 Xphysics。

Line B1、RAEE、B12 联合加速正式关闭。Line B2 仅保留 BOBYQA、Analytical Trust，以及条件性广搜组合。

累计总费用授权维持 USD 22，包含计算、存储及相关费用。首先回读实际账单；不得将此前预算预测视为当前可用额度。

遵守 GDE、GitHub First、现有工作区限制和独立关停要求。

### 权威交接

Stage V/X 最终报告：

https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/7798833600ecae8e541623fdbde3b6f9382cd2b1/docs/ocamo/studies/ocamo-phase-iii-geometric-selection/A_II_VXR_DEC04_STOP_ANALYSIS.md

原始回执：

https://github.com/Strange-Noah/Camera-LiDAR-backfire/commit/2317a93a8af883454eb94b19981da4e8dd904c0e

Line B 最终报告：

https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/b8288b39a6c06b61d2b2ebce085d4ba69ce884ee/docs/ocamo/studies/ocamo-phase-ii-2026-12-02/line-b-low-resource-supplement/FINAL_SUPPLEMENT.md

原 Phase III 工作目录：

`docs/ocamo/studies/ocamo-phase-iii-geometric-selection/`

原卷：

`/workspace/results/phase-iii/ocamo-phase-iii-a-ii-1796206092/`

复用 `stage-vx-formal/`、Stage S exact cache、held-out response cache、已有描述子缓存和历史数值 Oracle 资产。

建立独立 Phase IV 结果命名空间。不得覆盖 Phase III 已验收资产。

---

# 1. 数学定义与统一数据接口

## 1.1 物理目标

继续使用原 OCaMo 每特征 Gaussian Loss、原相机投影、原搜索域和 Numerical Oracle 权重定义。

令旋转参数为：

$$
R(\theta)=R_0\exp([\theta]_\times),
\qquad
\theta\in[-18^\circ,18^\circ]^3.
$$

旋转误差：

$$
d(R_1,R_2)=
\left\|\log(R_1^\top R_2)^\vee\right\|_2.
$$

内部计算使用弧度，最终 SO(3) 误差统一报告角度。

定义：

$$
\ell_t(\theta)=
[\ell_{t1}(\theta),\ldots,\ell_{tN_t}(\theta)]^\top.
$$

每帧加权 Loss：

$$
F_t(\theta;w_t)=w_t^\top\ell_t(\theta).
$$

权重基本可行域：

$$
\mathcal W_0=
\{w:0\leq w_i\leq4,\ \mathbf1^\top w=N_t\}.
$$

保持原始求值器，不引入 RAEE 预计算。

历史累计目标保持 Line B 原定义：

$$
\bar F_T(\theta)=
\frac1T\sum_{t=1}^TF_t(\theta;w_t).
$$

不得擅自改变为按特征数归一化的目标。用于跨帧统计和数值证书时，可以额外报告明确标记的归一化量。

## 1.2 人口与数据处理

保持冻结人口：

| Split | 场景 | 轨迹 | 每轨迹帧数 |
|---|---:|---:|---:|
| Train | 14 | 84 | 40 |
| Validation | 4 | 24 | 40 |
| Historical Test | 18 | 108 | 40 |

正式 Test 共4,320帧。

共享广搜固定帧：

$$
T\in\{1,10,20,30,40\}.
$$

对应代码索引 `[0,9,19,29,39]`，共540个正式共享库。

时序累计诊断额外采用：

$$
T\in\{1,5,10,20,40\}.
$$

严格区分上述两组索引，不因索引错误改动原正式共享库。

所有处理必须保留：

- 场景、轨迹、相机及原观测时间戳；
- 每帧 feature ID 及特征顺序；
- 描述子原始值、缺失值掩码和归一化版本；
- construction 与 held-out response；
- 原始 Numerical Oracle 权重；
- checkpoint 和输入资产 SHA-256；
- 初始外参和 GT 的离线身份。

任何 online arm 不得访问 GT、未来帧、真实响应矩阵或 GT-assisted bank。

## 1.3 三种权重使用方式必须区分

A. Archived fixed weight：

使用原冻结描述子，生成每帧固定权重。用于复现原 Phase III 几何评价。

B. Online-state fixed weight：

使用某次在线更新开始时的实际外参计算描述子、预测权重，在该次目标求值全过程保持固定。

C. Dynamic online policy：

每个算法在自身上一帧输出的外参状态上重新计算描述子及权重。

A 用于原科研协议比较；B 用于严格搜索归因；C 用于实际在线算法比较。

不得将 A/B/C 的不同目标直接解释为搜索能力差异。

---

# 2. Module I — Final Historical Test

## 2.1 最终模型冻结

复用 Stage A/V/X 冻结结果：

- Original OCaMo；
- Uniform；
- Numerical Oracle；
- Conditional v1；
- N2 W0-hard / Xnew，seed 20261127，第21轮；
- N3，原 Stage A 冻结响应预测参照；
- 原协议中已验收且明确要求的其他数值控制。

Xphysics 的退化结果保留在正式 Validation 消融中，不提升为部署候选。

修复 `deploy/a_final_evaluate.py` 的 Stage R 强制准入逻辑。

建立真实的协议修订记录：

`STAGE_R_STATUS = CANCELLED_BY_PRETEST_PROTOCOL_AMENDMENT`

不得写入虚假的训练完成标记。

在所有正式 Test 访问之前，生成新的 Phase IV PRETEST FREEZE，记录三个模块的模型、人口、算法、候选库、阈值、统计、预算、失败处理及代码哈希。

原 Historical Test 曾用于更早阶段研究，因此将其称为冻结 Historical Test，而非全新未曝光数据集。

## 2.2 局部几何评价

复用已有每特征 odd/even response。

对于方向 u、半径 r：

$$
D_\pm=
\frac{F(R^*\exp(\pm r[u]_\times))-F(R^*)}{N}.
$$

$$
a=\frac{D_+-D_-}{2r},
\qquad
c=\frac{D_++D_-}{r^2}.
$$

$$
m=c-\frac{2|a|}{r}
=\frac{2\min(D_+,D_-)}{r^2}.
$$

报告：

- construction / held-out 正确方向率；
- 最弱 signed margin、P05 margin；
- 响应强度及 unresolved 比例；
- 真实有效质量和可观测有效质量；
- 零有效质量与平坦景观比例。

使用原归一化尺度和容差，不重新拟合 Test 归一化参数。

## 2.3 共享有限景观

在540个固定帧上复用原 Bank：

- ±18° native rotvec 搜索域；
- 125点初始 Grid；
- 原历史候选；
- 原 GT-assisted 探针；
- 冻结 refinement 尺度；
- 各方法候选并集统一重评分。

对于每个候选保存：

$$
E_{ji}=\ell_i(\theta_j).
$$

因此所有固定权重的 Loss 可以写为：

$$
L=Ew.
$$

区别于目前只保存每个方法聚合 Loss 的实现，本轮应在候选计算过程中直接保存必要的每特征 Loss 矩阵，供 Module III 数值优化复用。

允许分块写盘、压缩或流式计算，不要求全量矩阵同时驻留内存。

保存候选来源、去重规则、容差、边界状态和矩阵身份。

## 2.4 原式在线评价

完成108条轨迹的原冻结 SGDSchaul 在线回放，保留原七次 Loss 调用和时间记录。

报告：

- 最终 SO(3) mean / median / P90 / P95；
- 0.5°、1°、2°稳定恢复率；
- 恢复时间与限制平均恢复时间；
- 完整误差时序；
- 实际描述子、网络、投影及优化开销。

保持原报告的在线评价语义，同时另行提供严格物理时槽评价。不得混淆原串行回放与 Line B deadline-aware 回放。

## 2.5 统计

所有主要比较使用匹配轨迹，以场景为 bootstrap 单位。

Test 使用18个场景；Validation 使用4个场景。固定 bootstrap 种子及2,000次重采样。

报告差异、95%区间、有效样本数、失败及缺失覆盖。

不把4,320帧或540个共享库视为独立场景样本。

---

# 3. Module II — Search Ceiling

核心目标：判断当前学习 Loss 是否存在广搜可以挽救的搜索障碍，并测量实际挽救概率。

## 3.1 有限景观目标偏好

对每个共享库 B、几何阈值 ε，定义：

$$
\mathcal B_n(\epsilon)
=\{R\in\mathcal B:d(R,R^*)\leq\epsilon\},
$$

$$
\mathcal B_f(\epsilon)
=\mathcal B\setminus\mathcal B_n(\epsilon).
$$

$$
L_n=\min_{R\in\mathcal B_n}F(R),
\qquad
L_f=\min_{R\in\mathcal B_f}F(R).
$$

$$
\Delta_{\rm geo}=L_f-L_n.
$$

主阈值0.5°，辅助阈值1°、2°。

沿用原 Bank 的共同数值容差定义，并记录归一化：

$$
\widetilde\Delta_{\rm geo}=\Delta_{\rm geo}/N.
$$

若 Δgeo 大于容差，记为 near-preferred；若小于负容差，记为 far-preferred；否则记为 ambiguous。

平坦景观单独分类，不将 tie ordering 当成真实最优下降井。

同时报告：

- 最优候选误差；
- 近真值候选最优 Loss；
- 远处候选最优 Loss；
- competitive far candidate 数量；
- 容差内并列最优候选的最坏几何误差。

候选数量不得直接解释为下降井数量。

## 3.2 匹配搜索归因

在原108条 N2 动态在线轨迹中保存每个更新前的：

- 当前外参；
- 可观测描述子；
- 固定权重；
- 实际更新结果；
- 候选 Loss 及求值身份。

在540个固定评价帧上，基于该实际更新前权重建立匹配景观。

严格使用同一个目标函数比较：

1. 原式 SGDSchaul 更新；
2. BOBYQA 局部优化；
3. Analytical Trust 局部优化；
4. Offline finite-bank best。

将这些方法的候选加入统一候选库并重评分，但 GT-assisted 候选仅用于离线参照。

基于 Line B 原定义计算：

$$
A=d(R_{\rm local},R_{\rm bank}),
$$

$$
B=d(R_{\rm bank},R^*),
$$

$$
C=d(R_{\rm local},R^*),
$$

$$
G=F(R_{\rm local})-F(R_{\rm bank}).
$$

若 local candidate 已被纳入同一个 bank，G 在数值容差内应非负，否则检查重评分一致性。

A、B、C 不构成可加性误差分解。仅有三角不等式关系：

$$
|A-B|\leq C\leq A+B.
$$

## 3.3 Search-rescuable 与 Search-harmful

在同一目标、相同输入状态下：

$$
I_{\rm rescue}
=\mathbf1[e_{\rm local}>\epsilon,
e_{\rm bank}\leq\epsilon].
$$

$$
I_{\rm harm}
=\mathbf1[e_{\rm local}\leq\epsilon,
e_{\rm bank}>\epsilon].
$$

对于并列最优、退化或 Δgeo 未超过容差的情况，额外标记不确定性。

报告：

$$
p_{\rm rescue}=\mathbb E I_{\rm rescue},
$$

$$
p_{\rm harm}=\mathbb E I_{\rm harm},
$$

$$
p_{\rm rescue\mid fail}
=P(e_{\rm bank}\leq\epsilon
\mid e_{\rm local}>\epsilon).
$$

有限库净潜在收益：

$$
\Delta p_{\rm bank}
=p_{\rm rescue}-p_{\rm harm}.
$$

分类：

| 类型 | 条件 | 含义 |
|---|---|---|
| S0 | 局部与 bank 均正确 | 不需要广搜 |
| S1 | 局部错误、bank 正确、near-preferred | 广搜潜在有效 |
| S2 | 局部正确、bank 错误 | 更充分优化可能损害几何 |
| S3 | 局部与 bank 均错误、far-preferred | Loss 错位 |
| S4 | 平坦或目标偏好不确定 | 信息不足，无法可靠判定 |

报告每类比例、场景分布、时序变化和初始扰动敏感性。

对于 S1，进一步记录原初值至近 GT 候选的 sampled path Loss、局部终止状态和远端竞争候选。

区分真正的局部下降井障碍、资源不足导致的提前停止，以及局部模型构造失败。不得把所有 S1 自动认定为局部极小值。

## 3.4 实际在线优化器消融

仅在最终 N2 / Xnew 上开展完整新优化器对照。

复用 Line B 已冻结算法，不重新筛选参数：

| Arm | 广搜 | 局部优化 |
|---|---|---|
| S | 无 | 固定 SGDSchaul |
| Q | 无 | BOBYQA |
| T | 无 | Analytical Trust |
| GQ | Hierarchical Grid | BOBYQA |
| GT | Hierarchical Grid | Analytical Trust |

Grid 优先使用 Line B 冻结实现。不得使用 GT-directed grid。

BOBYQA 保持原搜索域、信赖域设置及 incumbent warm start。

Analytical Trust 保持已核验的解析梯度、Hessian、负曲率处理及回退策略。不得简化为无约束 Newton。

不运行 DIRECT、RAEE、B12 或其他新优化器。

### 资源矩阵

主资源：

- 固定23.165933 ms，复现 Line B Original-matched reference；
- 2% 实际帧间隔，代表极短资源；
- 5% 实际帧间隔，代表 BOBYQA 开始具有显著优势的资源区间。

避免完整5×3笛卡尔积。正式核心矩阵：

| 资源 | 对照 |
|---|---|
| 23.166 ms | S、Q、T、GQ、GT |
| 2% | S、Q、T |
| 5% | S、Q、T |

总计11个 arm-resource 条件，108条匹配轨迹。

若资源不足，优先保证23.166 ms下完整五臂，以及2%下 T/S 匹配；其他条件的延后执行必须在 Test 前冻结为优先级规则并如实报告。

### 时槽定义

$$
b_t=\alpha(a_t-a_{t-1}),
$$

其中 a_t 为实际观测可用时间。

首帧间隔沿用原0.5 s。

不允许借用未来预算，不允许将未完成候选作为有效输出。分别记录：

- optimizer-only 时槽；
- end-to-end 时槽；
- 实际 CPU 时间；
- 下一帧到达前的有效发布；
- 预算耗尽和 deadline miss。

真实 end-to-end 模式必须计入描述子生成、网络推理、投影、导数及所有优化成本。

若 N2 推理已经耗尽全部23.166 ms预算，应直接记录无有效优化额度这一部署负结果，而不是把推理时间排除后宣称满足端到端实时条件。

Optimizer-only 模式单独保留，用于隔离 Line B 优化器价值。

### 稳定恢复

$$
\tau_\epsilon=
\inf\{a_t:
e_{t-j}\leq\epsilon,\ j=0,\ldots,4\}.
$$

实际恢复时间以第五次有效输出的真实发布时间计算。

五次必须为连续有效 fresh output。区分 fresh incumbent publication 和 actual changed rotation。

报告实际广搜收益：

$$
\Delta p_{\rm Grid,Q}=p_{\rm GQ}-p_Q,
$$

$$
\Delta p_{\rm Grid,T}=p_{\rm GT}-p_T.
$$

使用场景配对置信区间，并报告广搜导致的额外 CPU、恢复延迟和失败轨迹。

## 3.5 时间累计与原两阶段策略诊断

核心问题：是否存在当前目标初期错误、但后期累计观测能纠正的轨迹。

在 T = 1、5、10、20、40 上比较：

$$
F_T(\theta)
$$

与：

$$
\bar F_T(\theta)=
\frac1T\sum_{t=1}^TF_t(\theta;w_t).
$$

使用同一条基准在线轨迹产生的历史权重快照，避免对不同优化器的动态权重历史进行错误归因。

对每条轨迹构造预先冻结的紧凑共享候选库：

- 原125点 Grid；
- 各固定帧已归档的代表近端及远端候选；
- 原在线候选；
- 离线 GT 探针。

逐帧重算或复用相同候选上的 Loss，再通过前缀累加获得所有 T 的目标。

不得跨不同 T 直接比较没有重新求值的 Loss。

为控制开销，在 Train/Validation 预先冻结候选数量上限、去重和代表选择规则。必要时采用流式计算。

重点报告：

- far-preferred → near-preferred 的轨迹比例；
- near-preferred → far-preferred 的反转比例；
- 始终 near-preferred 与始终 far-preferred 比例；
- 正确候选的排名变化；
- 早期淘汰、后期重新成为最优的候选比例；
- 累计目标与当前目标的搜索可挽救比例变化。

如果存在明显的后期偏好纠正，再允许执行预先冻结的轻量两阶段因果对照：

早期 Grid 保留候选，后期在已到达历史的支持下重新评分，并用 BOBYQA 或 Analytical Trust 精修。

切换策略和参数必须在 Validation 上冻结。

若利用 Historical Test 的诊断结果决定是否追加该对照，其结果只能标记为 exploratory，不作为独立确认性结论。

---

# 4. Module III — Descriptor Ceiling

核心问题：在不增加描述子信息的情况下，现有输入能够实现的几何修复能力是多少？

必须区分：

1. 自由权重空间的数值上限；
2. 严格描述子等价约束下的条件上限；
3. 近似等价或连续性约束下的条件上限；
4. 跨场景可学习性的经验参照；
5. 当前 N2/N3 实际表现。

禁止把有限网络训练失败直接称作描述子的理论硬上限。

## 4.1 描述子数据

复用冻结描述子：

$$
X_0\in\mathbb R^{106},
$$

$$
X_{\rm physics}\in\mathbb R^{88},
$$

$$
X_{\rm new}\in\mathbb R^{194}.
$$

其中维数包括原缺失值编码。

保留 XS、XJ、XV 模块身份。

归一化尺度只使用原 Train 拟合值。

数据处理分为：

- 点式特征输入；
- 点式输入加合法帧级上下文；
- 完整无序帧特征集合。

N2 是 permutation-equivariant SetTransformer。因此不能用点式描述子不足直接证明 N2 完整输入的信息不足。

禁止使用 feature ID、场景 ID、GT、绝对数据库索引作为实际预测输入。这些只能用于匹配和离线诊断。

## 4.2 响应信息诊断

原归一化真实响应定义为：

$$
q_i=
[a_i/s_a,\ c_i/s_c].
$$

使用原78维响应及独立 held-out response。

定义：

$$
P=\frac1N[q_1,\ldots,q_N].
$$

Oracle 响应目标：

$$
q^*=Pw_{\rm Oracle}.
$$

理论条件期望分解：

$$
\mathbb E\|Q-f(X)\|^2
=
\mathbb E[\operatorname{tr}\operatorname{Cov}(Q\mid X)]
+
\mathbb E\|\mathbb E[Q\mid X]-f(X)\|^2.
$$

不可约预测误差：

$$
\mathcal E_{\rm Bayes}
=
\mathbb E[\operatorname{tr}\operatorname{Cov}(Q\mid X)].
$$

有限样本不一定足以估计该量，尤其在194维连续输入上。必须报告邻域覆盖和估计不确定性。

### 非参数匹配方法

复用原确定性哈希采样，保证不同描述子比较使用完全相同的特征人口。

同时报告：

- 无偏哈希采样；
- 高真实响应强度特征的单独分层诊断；
- 完整帧的汇总统计。

不能把基于真实响应的分层采样用于可部署预测器。

对每个 Validation/Test 特征，仅从 Train 搜索近邻。

对 k = 8、32、128 进行预先冻结的敏感性诊断。

采用原标准化描述子距离，分模块平衡距离尺度；缺失模式不一致的比较单独报告。

估计：

$$
\widehat\mu(x)=
\sum_{j\in\mathcal N_k(x)}\alpha_jq_j,
$$

$$
\widehat V(x)=
\sum_{j\in\mathcal N_k(x)}
\alpha_j\|q_j-\widehat\mu(x)\|^2.
$$

权重 α 非负且和为1。至少提供等权近邻版本。

报告：

- Odd / Even RMSE；
- 响应余弦相似度；
- signed direction accuracy；
- 高响应特征误差；
- 邻域内部符号冲突率；
- 最近邻距离及覆盖率；
- 条件方差估计与邻域尺度的关系。

使用按场景隔离的 Train 内交叉验证检查非参数估计稳定性。

复用原 Ridge、MLP、Train mean、帧内打乱、可见性及距离分组打乱作为参照，不重复大规模训练。

近邻预测误差是已实现预测器的误差；邻域条件方差是有限样本代理。不得将其中任意一项直接认定为严格 Bayes error。

## 4.3 严格不可区分输入证书

以模型真实接收的 float32 标准化输入为准，检查完全相同的描述子。

首先确认模型输入是否包含位置索引、随机推理或任何打破置换对称性的因素。

对于同一完整帧内，若两个特征具有完全相同的 N2 输入：

$$
x_i=x_j,
$$

由于置换等变性，其输出 score 必须相同：

$$
s_i=s_j.
$$

在 W0-hard 同一帧投影中：

$$
w_i=\operatorname{clip}(s_i-\lambda,0,4),
$$

故：

$$
w_i=w_j.
$$

验证实际 N2 forward 与投影满足该性质。

对于不同帧，不能因为单个特征描述子相同而强制最终权重相同。完整上下文和投影阈值可能不同。

跨帧的严格约束仅在完整输入集合经过置换后完全等价、相关特征能够一致对应时成立。

报告：

- exact collision 数量；
- collision group 数量及有效特征覆盖；
- 相同输入下真实响应差异；
- 完整集合等价事件；
- 不同描述子模块的冲突程度。

若严格 collision 几乎不存在，明确报告：

现有有限样本无法通过严格等价性证明通用描述子硬上限。

不得人为扩大相等定义后称为严格证明。

## 4.4 Descriptor-constrained Oracle

首先在数值权重空间中建立统一对照。

### A. Free Oracle

$$
0\leq w_i\leq4,\qquad
\mathbf1^\top w=N.
$$

每特征权重可独立选择。

### B. Exact-equivalence Oracle

在数学上成立的严格等价组 G_k 内加入：

$$
w_i=v_k,\qquad i\in G_k.
$$

则：

$$
\sum_k|G_k|v_k=N,\qquad
0\leq v_k\leq4.
$$

同帧组约束给出允许完整上下文的乐观权重空间。

对于完整帧集合完全等价的跨帧样本，可进一步施加对应权重一致约束。

即使该 Oracle 能达到很高性能，也只说明必要约束下存在可行解，不保证存在一个能跨场景泛化的共享学习器。

### C. Approximate-equivalence Oracle

对描述子进行 Train 冻结的分层量化或聚类。

建议构造4个预先声明的分辨率，使有效 group 数量由少到多，并保留 exact group / singleton 极限。

分组不能使用 GT、真实响应或 Oracle 权重。

组内强制共享权重：

$$
w_i=v_{g(i)}.
$$

形成：

$$
P_G=PH,
$$

其中 H 为特征至组的关联矩阵。

该设计允许每帧独立选择最优组权重，属于受限权重空间的乐观诊断，不是实际跨帧共享学习器。

如果采用跨帧共享 score 或 Lipschitz 条件，必须显式建模：

$$
|s_i-s_j|\leq Kd_X(x_i,x_j).
$$

并正确处理每帧独立投影阈值。

未经完整建模，不得强制不同帧的最终权重直接相等。

近似组约束的结果属于指定量化、平滑性或映射类别下的条件上限，不是原始连续描述子的普适硬上限。

## 4.5 局部响应数值上限

在上述自由及受约束可行域内，求解两个问题。

### Response approximation

$$
\min_w\frac1{78}\|Pw-q^*\|^2.
$$

### Max restoring margin

$$
\max_{w,\gamma}\gamma,
$$

$$
Bw\geq\gamma\mathbf1.
$$

前者为凸 QP，后者为 LP。

报告 primal feasibility、dual bound、最优性 gap、实际 held-out response 和几何有效质量。

对迭代超时但已有可行解的情况，保留其实际上下界。

不能把 solver timeout、无证书或迭代上限判为数学不可行。

主要对照：

- Free；
- X0 exact / approximate；
- Xphysics exact / approximate；
- Xnew exact / approximate。

优先复用原有 LP/QP 结果和 response cache。

对于描述子量化存在严格嵌套关系的实验，检查随着约束放宽最优目标单调改善。若非嵌套，不要求单调。

## 4.6 全局有限景观数值上限

这是 Module III 的主要几何指标，不能仅依赖局部 signed margin。

使用 Module I 保存的每特征 Loss 矩阵 E。

对近 GT 候选 R_n，求解：

$$
\max_{w,\gamma}\gamma,
$$

$$
w^\top[\ell(R_f)-\ell(R_n)]
\geq\gamma,
\qquad
\forall R_f\in\mathcal B_f.
$$

分别加入 Free、Exact-equivalence、Approximate-equivalence 权重约束。

对固定 R_n，这是 LP。

有限候选库上的最佳可实现几何 margin 为：

$$
\Gamma_\epsilon(\mathcal W)
=
\max_{R_n\in\mathcal B_n}
\max_{w\in\mathcal W}
\min_{R_f\in\mathcal B_f}
w^\top[\ell(R_f)-\ell(R_n)].
$$

若 Γ 大于冻结容差，则存在一组允许权重，使至少一个近 GT 候选严格优于所有远处候选。

若 Γ 小于等于容差，则在该有限库及约束类别内，无法获得所要求的严格偏好。

必须区分：

- 已证实可行；
- 已证实无法达到指定 margin；
- 上下界不足，尚未确定。

### 计算优化

不要为全部近 GT 候选机械构造大规模重复 LP。

采用：

1. 先以 GT 本身及已有 Oracle 的最佳近端候选构造可行下界；
2. 对固定近端候选使用 constraint generation，逐步加入实际违反最严重的远端约束；
3. 使用分组后的 Loss 矩阵减少 LP 变量；
4. 必要时枚举所有近端候选，或为未枚举候选建立有效上界。

一个可用的乐观上界为：

$$
m_i=\min_{R_n\in\mathcal B_n}\ell_i(R_n),
$$

$$
U=\max_{w\in\mathcal W}
\min_{R_f\in\mathcal B_f}
w^\top[\ell(R_f)-m].
$$

因为 w 非负：

$$
\Gamma_\epsilon(\mathcal W)\leq U.
$$

该上界允许不同特征各自选择最有利的近端候选，因此可能较松，但可用于排除部分不可能达到目标 margin 的情况。

若已找到超过容差的可行下界，不必为二元可行性指标继续昂贵的完整枚举。

若上下界仍无法决定，则记录 unresolved，不得编造精确最优值。

### 几何泛化检查

对于找到的理想化权重：

- 重新评价独立 held-out response；
- 在独立扩展候选库上重评分；
- 报告有限库内成功但扩展库失败的比例。

扩展库可采用预先冻结的小规模 adversarial refinement，不能将其结果用于调整学习模型。

有限库证书不代表连续 SO(3) 搜索域上的全局最优证明。

## 4.7 描述子上限的最终消融

| 对照 | 要回答的问题 |
|---|---|
| Uniform | 不使用特征区别时的基础能力 |
| Numerical Oracle | 特权响应构造的现实数值参照 |
| Free global-margin Oracle | 当前权重空间的有限几何表达能力 |
| X0-constrained Oracle | 原始描述子的辨识能力 |
| Xphysics-constrained Oracle | 新物理描述子独立提供的信息 |
| Xnew-constrained Oracle | 完整描述子组合的能力 |
| Xnew 非参数响应预测 | 不同于现有神经网络的跨场景经验参照 |
| N2 / Xnew | 已验收正式学习结果 |
| N3 | 显式响应预测机制的正式学习结果 |

对于非参数响应预测，使用 Train 样本形成预测响应，再复用已冻结的 N3 response-to-weight solver。

不得使用目标帧的真实 response 选择实际部署权重。

若该对照由于点式输入限制、样本稀疏或响应 solver 而表现不佳，必须标记解释范围。

最终报告：

- 每类几何 Oracle 的可行帧比例；
- margin 分布和已证明上下界；
- 约束分辨率与可行比例关系；
- local margin 与 global margin 的对应关系；
- 可泛化的响应信息量；
- N2、N3 距离数值可行参照的差距。

不得将所有差距简单相减后宣称是严格可加的信息、学习与搜索误差分解。

---

# 5. 数据复用与计算成本控制

三个模块共用一个权威输入层，禁止重复加载、重复构造或重复求值相同物理候选。

建议按轨迹组织：

1. 读取原始40帧及必要缓存；
2. 生成各冻结模型的响应与权重；
3. 执行正式在线回放；
4. 构造固定帧共享候选；
5. 计算候选 × 特征 Loss 矩阵；
6. 同时完成 Module I 景观、Module II 搜索归因及 Module III 数值 LP；
7. 提交轨迹级 durable checkpoint；
8. 清理临时内存。

缓存必须同时绑定：

- frame identity；
- candidate rotations；
- feature order；
- objective definition；
- precision；
- checkpoint identity。

跨帧不得直接复用特征 Loss 数值。

不把诊断阶段的离线矩阵缓存演变为 Line B1 在线预计算模块。

### 分阶段计算门槛

第一优先：Module I 完整108轨迹及540共享库。

第二优先：Module II 完整有限景观归因、主要23.166 ms在线五臂对照。

第三优先：Module III 全部描述子严格等价诊断、非参数响应诊断及 Free / Exact / Approximate 数值上限。

第四优先：Module II 其他资源档位、完整累计景观诊断及条件性两阶段对照。

这些是资源调度优先级，不是任意取消实验的授权。

如果全量计算在现有授权内无法完成，先保证三个核心模块都有可解释结果。

任何减小的诊断人口必须在 Historical Test 前按场景、相机和固定哈希规则确定，不得根据结果挑选有利样本。

数值上限建议覆盖全部540个固定帧；若成本超出预算，使用事先冻结的、覆盖18个场景的匹配子集，并明确报告实际覆盖，不外推为全人口精确上限。

---

# 6. 部署模式：CPU / GPU 条件选择

## 6.1 CPU 默认路径

正式在线优化器对照继续使用原 CPU3M 或经独立验收的同类硬件。

采用原单线程、双隔离 worker 模式。

BOBYQA、Analytical Trust、SGDSchaul、LP/QP 优先使用 CPU。

保留原 CPU 计时口径。

若硬件变更，旧 Line B 延迟仅作为历史参照，不直接宣称新硬件上的延迟改善来自算法。

## 6.2 GPU 条件路径

允许在实测证明确有总成本或完成时间收益时使用 GPU。

适合 GPU 的模块：

- 批量 N2/N3 权重推理；
- 高维描述子距离与近邻查询；
- 批量候选投影与每特征 Loss 矩阵；
- 大规模 E×W 重评分；
- 离线响应及候选矩阵计算。

不建议将小规模控制流密集的单轨迹在线 BOBYQA、Analytical Trust 或 LP 求解强行迁移至 GPU。

GPU 只用于离线批量加速，不得将 GPU 离线吞吐代入 CPU 实时更新预算。

如有必要，可单独报告 GPU-assisted end-to-end 模式，但必须包括数据传输、同步、推理、优化及发布全部成本，并与 CPU 结果分别呈现。

### GPU 准入

首先用冻结 Train/Validation 小样本测量：

- CPU 与 GPU 单位任务耗时；
- 峰值内存与显存；
- CPU→GPU 传输和同步；
- 数据读取及预处理；
- 数值 parity；
- 完整任务的预计总费用。

对 feature Loss、聚合 Loss、权重约束、几何排名及 near/far 判定做 CPU/GPU 匹配核验。

正式数值证书使用 float64 或能够通过严格残差核验的精度。

对于 GPU 产生的边界性候选、LP/QP 可行性及接近容差的结论，使用 CPU float64 回查。

只有当：

$$
C_{\rm GPU,total}<C_{\rm CPU,total}
$$

或 GPU 能在同一授权内显著减少关键路径时间，并通过数值验收时，才准入 GPU。

不得为了使用 GPU 而新增训练任务。

## 6.3 完整成本核算

首先核验：

- 最新累计入账；
- 所有历史 Pod 关停；
- 当前余额；
- 持久卷存储费用；
- 待入账上界；
- 剩余累计授权。

建立：

$$
C_{\rm total}
=
C_{\rm posted}
+C_{\rm pending}
+C_{\rm compute}
+C_{\rm storage}
+C_{\rm startup/recovery}.
$$

保留合理迟入账缓冲。

在 Train/Validation 完成最小工程和科研可行性检查后，按实际测量更新三个模块的：

- 基准 Pod-hours；
- 保守 Pod-hours；
- 当前租约实际费用上界；
- 剩余计算成本；
- 未来存储费用；
- 预计累计总费用。

授权额度不足时，不得启动超过授权的租约。报告最小必要差额及其原因。

---

# 7. 执行顺序及非监督运行

## Step 0：只读恢复

核验所有已有资产、checkpoint、账单和原始科研决策。

## Step 1：本地或低成本工程验收

完成：

- Stage R 协议修订；
- 数学公式单元测试；
- 数据接口与 feature ID parity；
- 固定权重/动态权重隔离测试；
- 在线未来数据隔离测试；
- 数值 LP/QP primal/dual certificate 测试；
- CPU/GPU 条件准入；
- 共享矩阵及断点恢复测试；
- deadline 与独立关停测试。

包含人工构造的四类景观：

1. 正确且易下降；
2. 正确井更优但局部受困；
3. 错误井更优；
4. 平坦目标。

验证 Search Ceiling 分类与 Descriptor Ceiling 上下界逻辑正确。

## Step 2：Train/Validation 实测

使用既有缓存完成小规模真实人口测试。

冻结：

- 全部算法；
- 所有主要、辅助指标；
- 近邻和分组参数；
- LP/QP 容差及工作上限；
- 候选库及扩展库规则；
- 资源矩阵；
- 预算优先级；
- 数据抽样规则；
- 正式统计方法。

生成 Phase IV pre-Test 冻结文件。冻结完成前不访问 Historical Test。

## Step 3：正式计算

启动已获准的 CPU 或 CPU/GPU 独立工作实例。

正式启动后只进行约十分钟主动监督。

十分钟内确认：

- 三个模块的工作队列及自动衔接路径已经准备完成；
- 真实轨迹或候选回执持续写入；
- 各 worker 推进正常；
- 内存、显存及磁盘使用正常；
- 实际吞吐与预算可接受；
- 断点恢复和 watchdog 已生效；
- GitHub 归档机制已生效。

通过启动验收后结束人工主动监督，不持续人工轮询、占用 Agent 会话或干预科研运行。

由独立控制器负责：

- 任务推进；
- checkpoint；
- 阶段门槛；
- 资源核算；
- 异常有界恢复；
- 自动统计与归档；
- 自动关停。

控制器应继续执行已经冻结且已获预算准入的后续模块，不需要人工逐阶段再次确认。

## Step 4：自动恢复与关停

区分：

- PROCESS_EXITED；
- STAGE_COMPLETE；
- SCIENTIFIC_ACCEPTED；
- PUBLICATION_COMPLETE；
- PROVIDER_EXITED。

正常租约截止不得被解释为科研完成。

允许在授权内接续租约，但必须先独立确认旧实例退出并重读账单。

无有效工作推进时应有界诊断并关停。

不要等待人工查看结果而保持 Pod 空转。

---

# 8. 最终统计与科研结论

最终报告必须回答以下问题。

## 8.1 Module I

现有 N2 是否显著优于 Uniform 和 Conditional v1？

相对 Numerical Oracle 尚有多少差距？

局部响应改善是否真正转化为广域几何及在线恢复改善？

## 8.2 Module II

当前学习 Loss 的错误主要属于：

- 搜索资源不足；
- 局部优化器不足；
- 正确下降井不可达；
- 错误下降井受到目标偏好；
- 目标平坦或不可辨识。

报告可被离线充分搜索挽救的比例，以及实际 Grid+BOBYQA / Grid+Analytical Trust 的增益。

明确决定是否值得恢复 Line B 广搜储备。

若广搜没有明确净收益，则保持 BOBYQA 和 Analytical Trust 两种局部优化器，关闭本阶段广搜研究。

若存在显著的后期累计目标纠正，则单独报告原“初期允许低、后期快速恢复”设想得到何种程度的支持。

不得将未实测的两阶段策略描述为已部署成果。

## 8.3 Module III

明确回答：

- 当前权重空间是否本来就能产生正确的全局有限景观；
- 描述子约束后，可实现的几何 margin 和成功率如何变化；
- 是否存在严格不可区分输入证书；
- 现有描述子能否支持真实有符号响应预测；
- X0、Xphysics 与 Xnew 的信息贡献；
- 当前学习失败在多大程度上与信息不足相容；
- 哪些结论仍然不能从有限样本证明。

最终不得宣称已经证明现有描述子的通用信息论硬上限，除非确有满足完整模型输入假设的数学证书。

---

# 9. 最终交付文件

建立清晰的 Phase IV 科研归档，至少包括：

- `PROTOCOL_AMENDMENT.md`
- `PRETEST_FREEZE.json`
- `MODULE_I_FINAL_EVALUATION.md`
- `MODULE_II_SEARCH_CEILING.md`
- `MODULE_III_DESCRIPTOR_CEILING.md`
- `FINAL_CEILING_ATTRIBUTION.md`
- `RESOURCE_AND_DEPLOYMENT_REPORT.md`
- `FINAL_ACCEPTANCE.json`
- `FINAL_BILLING_READBACK.json`
- 原始数据、checkpoint、矩阵及逐轨迹回执索引

主要图表：

1. 最终模型几何及在线性能比较；
2. Curve A/B/C/G；
3. Search-rescuable / Search-harmful 分类；
4. 实际广搜收益与计算资源关系；
5. 当前目标与历史累计目标的偏好反转；
6. 描述子相似度与响应冲突关系；
7. 描述子约束强度与几何可行性曲线；
8. Free、Descriptor-constrained、Learned 三层 Ceiling 对照；
9. 计算成本及 CPU/GPU 实际吞吐。

报告原始结果、负结果、置信区间、数值上下界及未解决问题。

GitHub 发布并独立回读全部正式科研材料。

最终反馈必须包含直接可访问的 GitHub 科研报告、验收报告、原始数据索引、账单及全部 Pod EXITED 回执链接。

除真实预算、权限或不可恢复基础设施阻塞外，不在中间阶段主动停止。目标是完成三个模块并正式收束整个 OCaMo Ceiling 研究。