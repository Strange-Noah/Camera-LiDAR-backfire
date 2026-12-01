# OCaMo Ceiling — Phase II Experimental Protocol v1.0

## 0. 任务性质与执行边界

本任务正式冻结 OCaMo Ceiling 后续 Line A（Conditional Weighting）与 Line B（Optimization）的完整实验设计。

本轮目标：

1. 完成全部实验算法、数据接口、训练程序、优化程序、评价程序及实验控制器的代码实现。
2. 完成数学公式、数值正确性、数据关联、因果性、预算控制及可恢复性验证。
3. 完成云端部署准备。
4. 提供正式实验的预计执行时间、计算资源需求、存储需求和分阶段费用估算。

本轮不执行全规模正式训练，不执行大规模正式数值搜索，不擅自启动付费 CPU/GPU Pod。

允许在已有授权且不新增付费资源的环境中运行合成数据测试、小规模数值测试及必要的代码 Smoke Test。

如果真实数据 Smoke Test 或云端部署必须启动新的付费资源，则完成其余所有代码和准备工作，明确列出阻塞项及所需授权，不得擅自启动。

不得将未实际完成的部署或测试标记为 PASS。

---

# 1. 项目环境与冻结基线

唯一授权本地根：

`[local path omitted]`

继续遵守已经完成的项目分离及云端架构。OCaMo Ceiling 是独立科研项目，不再将新实验资料混入已结项 Visual Computing PBL。

权威仓库：

https://github.com/Strange-Noah/Camera-LiDAR-backfire

冻结基础提交：

`1c8191b73eedd34561733a2536c5ff2b463bbba8`

既有个人科研分支：

`noah/ocamo-experiments`

禁止改动历史 Rotation 分支、main、队友分支及冻结科研基线。不得擅自创建任务分支。未获明确远端写权限前，GitHub 保持只读；在已授权环境中准备可部署的完整代码与变更包，不得将提交候选误称为已发布。

首先核读：

- https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/AGENTS.md
- https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/CLOUD_ARCHITECTURE.md
- https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/ocamo/studies/conditional-audit-optimization-cloud-2026-11-27/CLOUD_HANDOFF.md

继续使用原 Runpod EU-RO-1 Standard 持久卷及已有归档：

`/workspace/project-archives/2026-11-27-cloud-migration-v1`

`/workspace/project-archives/2026-11-27-legacy-evidence-v1`

禁止重新下载原始大型数据集、重新计算已经验收的 Oracle 档案或在 Mac 建立新的永久 Git 镜像。

## 1.1 必须复用的科研资料

Ceiling 最终研究：

https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/ocamo/studies/ocamo-ceiling-ii-reference-audit-2026-11-24/completion/REPORT.md

Feature Mathematics 与 Oracle：

https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/ocamo/studies/conditional-ocamo-constraint-oracle-2026-11-26/REPORT.md

Conditional v1：

https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/ocamo/studies/conditional-ocamo-training-2026-11-27/REPORT.md

训练后诊断：

https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/ocamo/studies/conditional-ocamo-post-training-diagnosis-2026-11-27/REPORT.md

Line A：

https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/ocamo/studies/conditional-audit-optimization-cloud-2026-11-27/LINE-A.md

Line B：

https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/ocamo/studies/conditional-audit-optimization-cloud-2026-11-27/LINE-B.md

Oracle Global Gate：

https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/ocamo/studies/conditional-ocamo-global-gate-2026-11-27/REPORT.md

## 1.2 数据划分

复用冻结的 36 个 nuScenes 场景：

| Partition | Scenes | Camera tracks | Observations |
|---|---:|---:|---:|
| Train | 14 | 84 | 3,360 |
| Validation | 4 | 24 | 960 |
| Test | 18 | 108 | 4,320 |
| Total | 36 | 216 | 8,640 |

每个 track 包含完整 40 个按时间排序的观测。

原 Test 已用于 Conditional v1 诊断，因此仍可作为冻结复现评估集，但不再宣称是完全未接触的确认集。禁止依据该 Test 的新结果反复调整超参数。

本次不新增数据集，不自行扩大场景范围。最终独立确认集另行授权。

---

# PART A — CONDITIONAL WEIGHTING

# 2. 数学公共定义

对第 t 帧的 N_t 个原始特征，冻结合法权重集合：

$$
\mathcal W_t=\{w_t\in[0,4]^{N_t}:\mathbf1^\top w_t=N_t\}.
$$

冻结底层标定目标：

$$
L_t(R;w_t)=\sum_iw_{t,i}\ell_{t,i}(R).
$$

不修改原始特征提取、投影有效性判断、十近邻规则或 Gaussian kernel。

Gaussian scale 为 9 px。

对 GT 附近的旋转探针，定义：

$$
D_{t,j}^{\pm}(w_t)=
L_t(R_{\rm GT}\operatorname{Exp}(\pm r_j[u_j]_\times);w_t)
-L_t(R_{\rm GT};w_t).
$$

定义：

$$
a_{t,j}=\frac{D_{t,j}^{+}-D_{t,j}^{-}}{2r_j},
$$

$$
c_{t,j}=\frac{D_{t,j}^{+}+D_{t,j}^{-}}{r_j^2},
$$

$$
m_{t,j}=c_{t,j}-\frac{2|a_{t,j}|}{r_j}
=\frac{2\min(D_{t,j}^{+},D_{t,j}^{-})}{r_j^2}.
$$

所有角度进入计算前转换为 radians。

以上各特征的响应均可通过冻结档案重建。必须保持原 feature ID、场景、相机、观测、扰动及探针的严格关联。

Construction：

- 复用冻结 A 方向集的 13 对反向探针；
- 半径 0.01°、0.1°、0.5°；
- 共 78 个 signed probes，或等价的 39 个 odd/even response pairs。

Held-out：

- 复用原 B 方向集与非 construction radii；
- 不使用 held-out 探针重新估计训练归一化、损失尺度或其他超参数。

保持已有冻结 Numerical Oracle，δ=0.01°，row 6。

该 Oracle 在 Line A 中作为教师及对照；Line A 可以构造新的权重参考解，但不得用新 Oracle 覆盖 Line B 的冻结 Oracle。

## 2.1 统一窗口归一化

对任意完整观测窗口 S：

$$
N_S=\sum_{t\in S}N_t,
$$

$$
D_{S,j}^{\pm}(w)=
\frac{\sum_{t\in S}D_{t,j}^{\pm}(w_t)}{N_S}.
$$

随后计算对应的 a、c、m。

使用该固定特征数归一化保证与 v1 的几何响应口径一致。

从原始 frame sums 到 per-feature normalized quantities 的转换必须明确，禁止混淆。

所有尺度 s_a、s_c 必须来自 Train construction 数据。原 G0 复用其冻结尺度。新 Loss 首先复用已验收的相应响应尺度；如存在维度或数值不兼容，只允许根据 Train construction 数据重新估计，并在正式实验前冻结。

---

# 3. A0 — 权重空间最优性、可行性与目标审计

先直接在合法权重空间中研究 Loss，不通过神经网络。

开发 pilot 选择 12 条来自不同 Train 场景的完整轨迹，六台相机各两条，按固定 SHA-256 顺序选择并保留 manifest。

A0 完整检查使用上述开发轨迹；正式参考标签如有需要，再扩展至 Train/Validation。禁止在 Test 上进行新的权重求解以选择训练目标。

## 3.1 A0-G：原 G 最优性审计

严格复用原始 G0 实现：

$$
G_0=4G_{\rm bias}+G_{\rm negative}+G_{\rm restore}.
$$

保持原始 bias budget、signed curvature、soft-min 温度、响应归一化、时间累计及原系数。

初始权重至少包括：

- Uniform；
- 原 M2-G；
- Numerical Oracle；
- Numerical Oracle 的两个确定性可行扰动；
- 两组确定性随机可行权重。

通过 capped-simplex projected gradient descent 和 backtracking 进行权重空间直接优化。

每个起点的最大接受步数为 200；最大 line-search attempts 为每步 20。记录终止原因、目标值、投影梯度残差和全部有效迭代，不得仅保留最优结果。

达到投影梯度残差阈值后可以提前终止；阈值须由合成数值验证确定，在真实开发实验前冻结。

本实验回答：

1. 原 Oracle 是否能够继续降低 G0。
2. 是否存在 G0 更低但真实几何响应更差的可行权重。
3. 原 M2-G 距离其所在权重空间的较优解还有多远。
4. 原 G0 对结构性无响应权重分配是否存在退化路径。

同时记录 held-out 响应、恢复裕量、最弱方向曲率、错误下降率及有限候选库最优旋转。

原 G0 未被证明为全局凸问题。有限多起点搜索未发现反例，不得宣称 Oracle 是全局最优。

## 3.2 A0-M：最大最弱恢复裕量

定义：

$$
z_{S,j}^{\pm}(w)=
\frac{2D_{S,j}^{\pm}(w)}{r_j^2s_{c,j}}.
$$

求解：

$$
\max_{w,\gamma}\ \gamma
$$

subject to：

$$
z_{S,j}^{+}(w)\geq\gamma,\quad
z_{S,j}^{-}(w)\geq\gamma,\quad\forall j,
$$

$$
w_t\in\mathcal W_t,\quad\forall t\in S.
$$

这是线性规划，使用 SciPy HiGHS 或等价可靠 LP solver。

分别在单帧、T5/T10/T20/T40 窗口进行开发可行性检查。窗口内所有帧必须保持各自权重总和约束。

记录：

- primal feasibility；
- dual feasibility；
- optimality gap；
- 最大恢复裕量 γ；
- 原 Oracle 在相同探针上的恢复裕量；
- held-out 几何性质；
- 计算时间与峰值内存。

只有通过数值最优性和可行性检查的结果才可标记为有限探针上的 M 最优参考。

该结果不是连续 SO(3) 上的全局最优性证明。

## 3.3 A0-C：约束响应前沿

求解：

$$
\min_{w}\ \mathcal L_R(w)
$$

subject to：

$$
z_{S,j}^{\pm}(w)\geq\gamma_0,
\qquad
w_t\in\mathcal W_t.
$$

对于单个固定窗口，定义：

$$
\gamma_O=\min_{j,\pm}z_{S,j}^{\pm}(w^*),
$$

$$
\gamma_0=\gamma_O+
\alpha(\gamma_M^*-\gamma_O).
$$

开发集固定尝试：

$$
\alpha\in\{0,0.5,1\}.
$$

使用适当的凸 QP solver，或经过独立数值验证的等价求解方法。避免显式构造 N×N 的稠密响应 Gram 矩阵；利用响应矩阵或辅助变量构造低维二次目标。

记录景观保真度与最弱恢复裕量的 Pareto/frontier 关系。

特别注意：单个窗口分别可行的约束，在多个重叠窗口共用同一套逐帧权重时，不保证联合可行。

因此 A3 的 C 主实验采用原 Oracle 的逐窗口恢复裕量作为已知联合可行下限。更强 C+ 前沿只作为开发实验，除非额外完成共同权重下的联合可行性证明。

---

# 4. A1 — 新训练 Loss 实现

实现四种独立训练目标 G0/R/M/C。

不得将 R、M、C 机械加权求和为新的混合 Loss。

## 4.1 G0

原始 Conditional v1 几何训练目标，严格复用原实现。

## 4.2 R — Geometric Response Distillation

对每个监督窗口 S，构造：

$$
q_S(w)=
[a_{S,j}/s_{a,j},\,c_{S,j}/s_{c,j}]_{j=1}^{J}.
$$

教师响应：

$$
q_S^*=q_S(w^*).
$$

Loss：

$$
\mathcal L_R(S)=
\frac{1}{2J}\|q_S(w)-q_S^*\|_2^2.
$$

权重空间梯度：

$$
\nabla_w\mathcal L_R=
\frac1J\widetilde P^\top\widetilde P(w-w^*).
$$

该 Loss 监督几何响应，不监督逐特征权重相等。

Oracle 是其权重空间最优解之一。必须验证 construction-equivalent 权重具有相同 Loss。

禁止使用普通逐特征 MAE 作为 R 的替代训练目标。

## 4.3 M — Max-min Restoring Margin

主目标：

$$
\mathcal L_M(S)=-\min_{j,\pm}z_{S,j}^{\pm}(w).
$$

同时实现同一目标的平滑版本：

$$
\mathcal L_{M,\tau}(S)=
\tau\log\left(
\frac1{2J}\sum_{j,\pm}
\exp(-z_{S,j}^{\pm}/\tau)
\right).
$$

使用稳定 logsumexp。

开发候选：

- M-hard；
- M-soft，τ=0.1；
- M-soft，τ=0.01。

由 Train/Validation construction 实验确定正式 M 实现，选择规则必须冻结后才能执行 Test。

始终报告真实 hard minimum，不得仅以 smooth Loss 判定恢复裕量改善。

## 4.4 C — Constrained Response Distillation

主目标为 R Loss。

对所有参与监督的窗口 S：

$$
\gamma_{O,S}=
\min_{j,\pm}z_{S,j}^{\pm}(w^*),
$$

$$
v_S(w)=
\gamma_{O,S}-\min_{j,\pm}z_{S,j}^{\pm}(w).
$$

要求：

$$
v_S(w)\leq0.
$$

采用增广拉格朗日或等价原始–对偶方法实现约束。

一种允许的标准实现为：

$$
\mathcal L_C=
\mathcal L_R+
\frac{[\lambda+\mu v]_+^2-\lambda^2}{2\mu},
$$

$$
\lambda\leftarrow[\lambda+\mu v]_+.
$$

该附加项是约束的数值实现，不是新增独立物理 Loss。

按训练 track/window 维护对应的乘子；Validation/Test 不更新训练乘子。

开发验证 μ 的候选初值为 1、10。根据 Train/Validation construction 的实际约束违反及优化稳定性确定最终配置。

完整记录约束违反率、违反幅度及训练稳定性。若网络无法达到约束，不得通过删除困难样本或擅自降低约束下限掩盖失败。

原 Oracle 的恢复裕量可能为负，因此 C 的初始约束不等同于保证所有方向均具有正恢复力。

---

# 5. A2 — 新物理描述子实现

严格区分当前可观测物理量与 GT-centered privileged labels。

原 v1 描述子记为 X0。

新增三个模块：

- XS：Signed Image Response；
- XJ：Rotational Projection Response；
- XV：Branch Stability and Visibility。

完整描述子：

$$
X_{\rm new}=[X_0,X_S,X_J,X_V].
$$

## 5.1 XS — 有符号图像匹配响应

对当前可观测外参估计下的投影位置 u_i，查询原始十个最近邻边缘 e_ij。

定义：

$$
r_{ij}=u_i-e_{ij},
$$

$$
k_{ij}=\exp\left(-\frac{\|r_{ij}\|^2}{2\sigma^2}\right),
\qquad\sigma=9.
$$

固定近邻分支上的图像梯度：

$$
g_{u,i}=\frac1{\sigma^2}\sum_j k_{ij}r_{ij}.
$$

图像 Hessian：

$$
H_{u,i}=
\frac1{\sigma^2}
\sum_jk_{ij}
\left(I-\frac{r_{ij}r_{ij}^{\top}}{\sigma^2}\right).
$$

XS 至少包含：

1. 最近邻有符号二维残差。
2. Gaussian 加权残差一阶矩。
3. Gaussian 加权残差二阶矩的独立元素。
4. 图像梯度 g_u。
5. 图像 Hessian H_u 的独立元素。
6. 对应的缺失及退化状态。

重复的派生特征必须在 schema 中明确标识；不得无限扩充重复物理量。

## 5.2 XJ — 旋转响应

采用冻结 camera-to-LiDAR 外参约定。

当前相机坐标 p=(x,y,z)^T。

对当前旋转右扰动：

$$
p'=\operatorname{Exp}(-[\delta]_\times)p.
$$

因此：

$$
\frac{\partial p}{\partial\delta}=[p]_\times.
$$

投影 Jacobian：

$$
J_\pi=
\begin{bmatrix}
f_x/z&0&-f_xx/z^2\\
0&f_y/z&-f_yy/z^2
\end{bmatrix}.
$$

旋转 Jacobian：

$$
J_i=J_\pi[p_i]_\times.
$$

以上为无 skew 针孔模型表达式。若实际归档内参存在非零 skew 或其他有效形式，必须使用与原始完整投影等价的齐次商法则推导，不得强行简化相机模型。

进一步计算：

$$
g_i=J_i^\top g_{u,i},
$$

$$
H_i=
J_i^\top H_{u,i}J_i+
\sum_{a=1}^{2}g_{u,i,a}
\nabla_\delta^2u_{i,a}.
$$

XJ 包含 J_i 的六个元素、g_i 的三个元素及对称 H_i 的六个独立元素。

必须实现完整旋转 Hessian，而不将仅有 J^T H_u J 的近似误称为精确 Hessian。

如实现 Gauss–Newton-like 近似，单独命名并用于诊断。

严格区分右扰动局部坐标与原生 rotvec 加法坐标。需要转换时采用正确的 SO(3) Jacobian 及相应二阶链式项。

## 5.3 XV — 可见性与局部可信范围

至少计算：

- 当前相机深度；
- 投影视锥各边界的有符号裕量；
- 第十与第十一近邻距离差；
- 当前投影对旋转的敏感度；
- 局部近邻稳定半径估计；
- 退化与无效投影 mask。

定义：

$$
\Delta d_i=d_{11,i}-d_{10,i},
$$

$$
\rho_{i,\rm NN}^{\rm local}
=\frac{\Delta d_i}{2\|J_i\|_2}.
$$

后者是局部一阶可信尺度，不是有限旋转区域证书。

另行复用 B1 的有限区域认证函数，在固定的小角度半径集合上产生可见性及近邻稳定性标记，作为 XV 的候选补充。第一轮固定半径为 0.1°、0.5°、1°。

对于当前不可见特征，保留原始权重预测输入及缺失 mask，禁止删除这些特征或改变权重总和约束。

## 5.4 描述子审计

使用真实描述子、随机置换描述子、原 X0 进行匹配对照。

首先评估新增描述子能否改善：

- 有符号 odd response 预测；
- signed curvature 预测；
- 高敏感特征的识别；
- 方向响应余弦相似度；
- 可检测响应与弱响应的分类。

允许使用 Ridge 或固定小型 MLP 作为诊断模型，不得据此替代正式 M2 实验。

分别验证：

1. 固定 pre-repair descriptor；
2. 实际在线估计处动态重新计算的 descriptor。

报告训练输入与在线输入之间的分布偏移及可见性变化。

禁止读取 GT-centered 梯度、Hessian、GT 投影、Oracle 权重、GT 相对旋转或特权语义标注作为实际预测输入。

---

# 6. A3 — Loss × Descriptor 联合消融

冻结 M2 Deep Sets 骨干：

- encoder 64/32；
- frame mean context；
- decoder hidden width 32；
- capped-simplex projection；
- 保持每帧权重范围与总和。

第一轮正式比较：

| ID | Loss | Descriptor |
|---|---|---|
| A-G0-X0 | G0 | X0 |
| A-G0-Xnew | G0 | Xnew |
| A-R-X0 | R | X0 |
| A-R-Xnew | R | Xnew |
| A-M-X0 | M | X0 |
| A-M-Xnew | M | Xnew |
| A-C-X0 | C | X0 |
| A-C-Xnew | C | Xnew |

冻结主要训练设置：

- AdamW；
- learning rate 0.001；
- weight decay 0.01；
- 每个 batch 为一个完整 40 帧 track；
- 最多 30 epochs；
- 主消融保持相同更新预算，保存全部必要 checkpoint；
- 第一轮 seed=20261127；
- 入选候选与对应基线增加 seed=20261128、20261129 的重复。

为避免早停导致不同方法实际训练预算严重不一致，主消融原则上执行匹配的 30-epoch budget；同时另行记录原 v1 early-stopping 规则下的可比结果。

新 Loss 允许依据 Train construction 初始梯度进行整体正比例尺度校准，使训练梯度尺度与原 G0 可比。不得任意改变各物理响应之间的相对重要性。

保持原 v1 时间聚合协议：

$$
\mathcal L=
\frac12\operatorname{mean}_{t=1}^{40}\mathcal L(\{t\})
+\frac12\operatorname{mean}_{T\in\{5,10,20,40\}}
\mathcal L([1,T]).
$$

C 的约束在各参与窗口上分别检查，不仅检查约束违反量的平均值。

## 6.1 模块消融

对 A3 入选的新 Loss 与完整描述子，进一步比较：

- X0；
- Xnew；
- Xnew−XS；
- Xnew−XJ；
- Xnew−XV。

保持其他训练设置不变。

记录实际网络参数量。

由于输入维度改变会影响第一层参数数量，必须另设参数量匹配控制，或使用固定维度输入占位的匹配结构，检验新增信息的收益是否独立于额外容量。

## 6.2 模型选择

原 v1 使用 G0 选择 checkpoint，这不适合作为新 Loss 的唯一选择标准。

所有模型采用共同的 Validation construction 选择规则：

1. 优先考察 T40 正确 signed response 比例。
2. 在相同或数值容差内接近的情况下，优先较好的低分位 restoring margin。
3. 再考察响应强度、跨方向均衡性及有限候选物理误差。
4. 最后使用最早 checkpoint 处理并列。

零响应或接近数值零的响应不得被自动记为成功恢复。

signed tolerance 优先复用旧评估的已验证定义；若历史配置无法恢复，必须在开发数值测试中确定并记录新容差，不得伪造与旧口径完全一致的结论。

保持 G0、teacher weight MAE、response error 等指标作为诊断输出，但不让任何单独训练目标拥有选择上的不公平优势。

---

# 7. A4 — 时间累计消融

复用 A3 入选的主要模型及 G0 基线。

每帧独立产生权重；A4 暂不改变网络输入的历史信息。

对于每条 40 帧 track，定义以下监督方式：

| ID | 监督窗口 |
|---|---|
| T1 | 全部 40 个单帧 |
| T5 | 八个非重叠 5 帧窗口 |
| T10 | 四个非重叠 10 帧窗口 |
| T20 | 两个非重叠 20 帧窗口 |
| T40 | 完整 40 帧 |
| Tmulti | 原始 5/10/20/40 前缀 |
| Tmix | 原 v1 的 frame/prefix 各占 50% |

所有窗口累计响应统一除以其完整特征数。

T1/T5/T10/T20/T40 必须覆盖相同的全部 40 帧观测，避免以减少训练样本数量冒充时间尺度变化。

Tmulti/Tmix 保留历史协议的重复前缀权重特征，明确记录不同帧的有效监督次数。

C 使用各自窗口对应的 Oracle 恢复裕量作为约束下限。

同时分析：

- 累计响应误差是否来自逐帧误差相互抵消；
- 不同帧是否提供互补旋转约束；
- 前缀改善是否以严重单帧退化为代价；
- 真实在线标定是否受益。

所有模型统一评价 T1/5/10/20/40，不得只报告其训练所使用的窗口长度。

---

# 8. A5 — 历史物理上下文

完成代码实现与合成测试，但正式执行设为条件推进。

仅当 A4 的 Validation 结果支持时间累计具有明确价值时，开展 A5。

首先不使用复杂 Transformer。

构建低维历史状态：

$$
s_t=[\bar g_t,\operatorname{vech}(\bar H_t),v_t],
$$

其中 g、H 为实际可观测外参处的聚合几何响应，v 为可见性和有效约束统计。

历史状态候选：

- 最近 5 帧聚合；
- 最近 10 帧聚合；
- 指数衰减历史，decay=0.9。

当前预测：

$$
w_t=f_\theta(X_t,h_{t-1}).
$$

历史状态只能使用当前帧之前已经完成的观测。

明确处理：

- 不同 SO(3) 切空间的坐标关系；
- 历史线性化点变化；
- 大幅旋转修正后的历史状态失效与重置；
- 每个 scene 开始时清空历史状态。

坐标转换不能消除线性化点本身变化产生的误差。无法安全复用的历史局部导数，应当重新计算或失效处理，不得直接相加。

---

# 9. Line A 统一评价

输出以下结果：

1. T1/5/10/20/40 错误下降率、正确 signed response 比例。
2. 恢复裕量的最小值、低分位、均值与分布。
3. 正负曲率比例、强度及拟合谱。
4. Odd/even response error。
5. Oracle 权重 MAE，仅作为辅助诊断。
6. 高敏感特征的误差贡献。
7. 结构性无响应特征的权重占比。
8. 有限候选库的 best evaluated rotation error。
9. 原 SGDSchaul 下的完整在线 SO(3) 轨迹。
10. 描述子计算及网络预测成本。
11. C 的约束违反率和违反幅度。
12. 相对于 Original、v1、Oracle 的场景级配对差异及置信区间。

主要统计单位为 scene，而不是将所有相关帧及相机视为独立样本。

至少使用 scene-clustered bootstrap，固定随机种子并记录重采样次数；建议 2,000 次。

不预先强制要求达到某一错误下降率或物理误差数值。研究成功须由明确几何改善、配对统计及在线结果共同支持。

---

# PART B — OPTIMIZATION

# 10. Line B 公共冻结条件

Line B 使用此前冻结的 Numerical Oracle δ=0.01°，row 6。

禁止重新计算其权重。

冻结：

- 传感器观测及顺序；
- 特征及 ID；
- 权重；
- 原始投影模型；
- 原始可见性条件；
- 十近邻边缘集合定义；
- Gaussian kernel；
- 原始加权求和规则。

单帧目标：

$$
L_t(R)=\sum_iw_{t,i}^{*}\ell_{t,i}(R).
$$

累计目标：

$$
F_T(R)=\frac1T\sum_{t=1}^{T}L_t(R).
$$

这里使用原始 mean frame sums，不使用 Line A 的 per-feature normalized training loss。

实现严格区分 current-frame objective 与 cumulative-prefix objective。

所有在线算法不得接触 GT、未来观测、离线参考最优解及含 GT 信息的候选初始化。

Oracle 权重是实验中固定的特权控制输入，因此本研究是诊断性的优化能力研究，不得将其误称为可以直接部署的无 GT 在线算法。

---

# 11. B1-a/b/c — RAEE 区域精确求值器

B1-a/b/c 合并成统一 Region-Adaptive Exact Evaluation 模块。

不要求将三部分作为三套独立算法开展正式消融。

内部仍分别记录预处理成本、筛选比例及近邻查询缩减情况。

RAEE 必须提供与原目标函数数值等价的精确求值。

## 11.1 FramePreparation

预计算：

$$
\bar p_i=R_0^\top(X_i-t).
$$

候选修正旋转 R 下：

$$
p_i(R)=R^\top\bar p_i.
$$

预先建立：

- 原始 feature ID 和冻结权重；
- 基准相机坐标；
- 点的模长；
- 相机内参和视锥半空间；
- 原始图像边缘集合；
- 精确空间索引。

不得使用近似近邻搜索、特征随机抽样、插值响应图或改变 kernel 来冒充精确加速。

## 11.2 RegionPreparation

定义旋转区域：

$$
\Omega(R_c,\rho)=
\{R:d_{\rm SO(3)}(R,R_c)\leq\rho\}.
$$

对于原生 rotvec 中的长方体，使用能够覆盖其全部旋转的保守测地球半径。

对每个特征：

$$
p_{i,c}=R_c^\top\bar p_i,
$$

$$
b_i=2\|\bar p_i\|\sin(\rho/2),
$$

$$
\|p_i(R)-p_{i,c}\|\leq b_i.
$$

所有角半径使用 radians。

区域认证必须覆盖实际候选域。不得将 ±18° per component 的立方体直接当成半径 18° 的旋转球。

## 11.3 精确可见性筛选

针孔模型的有效视锥包含正深度及四个图像边界半空间。

无 skew 情况：

$$
z>0,
$$

$$
f_xx+c_xz\geq0,
$$

$$
(W-c_x)z-f_xx>0,
$$

$$
f_yy+c_yz\geq0,
$$

$$
(H-c_y)z-f_yy>0.
$$

一般内参使用原齐次投影矩阵的对应半空间表达式。

对任意半空间法向 n：

$$
n^\top p_i(R)\in
[n^\top p_{i,c}-\|n\|b_i,\,
n^\top p_{i,c}+\|n\|b_i].
$$

分类为：

- ALWAYS_INVISIBLE；
- ALWAYS_VISIBLE；
- UNCERTAIN。

恒不可见特征的原始 Loss 恒为零，可以精确排除。

恒可见特征可省去重复可见性检查。

边界不确定特征必须执行原始精确判断。

保留严格/非严格边界区别；对浮点误差无法认证的情况采取保守回退。

## 11.4 有限投影位移界限

若 z_c−b>0，对于无 skew 针孔模型：

$$
\eta_i=
\frac{b_i}{z_c(z_c-b_i)}
\sqrt{
f_x^2(z_c^2+x_c^2)+
f_y^2(z_c^2+y_c^2)
}.
$$

则：

$$
\|u_i(R)-u_i(R_c)\|\leq\eta_i.
$$

一般内参以对应齐次商法则构造保守界限。

若区域可能穿过相机平面，或无法给出有限安全界限，则不得使用该认证，直接回退至原始精确求值。

## 11.5 精确近邻缩减

定义中心位置第十和第十一近邻距离 d10、d11。

若：

$$
d_{11}-d_{10}>2\eta_i,
$$

则十近邻集合在整个区域内保持不变。

直接复用这十个边缘点的坐标，但必须重新计算实际候选位置到这些边缘的距离。

否则构造：

$$
\mathcal C_i(\Omega)=
\{e:\|e-u_{i,c}\|\leq d_{10}+2\eta_i\}.
$$

区域内任意位置的真实十近邻集合均包含于该候选集合。

因此可以在该集合中执行精确十近邻选择。

候选集合过大、构造成本过高、存在数值不确定性或缺少有效证书时，使用原始精确 KD-tree 查询。

近邻并列情形须保持原目标求和值一致；如果需要比较 feature/edge ID，则应使用确定性 tie handling，并区分同距离并列与实际距离错误。

## 11.6 图像区域级候选共享

实现可选的精确共享机制。

将图像划分为区域 U，对于中心 u_c 与覆盖半径 η_U：

$$
\mathcal C(U)=
\{e:\|e-u_c\|\leq d_{10}(u_c)+2\eta_U\}.
$$

对于所有 u∈U：

$$
\mathcal N_{10}(u)\subseteq\mathcal C(U).
$$

由此，落入相同图像区域的多个特征可共享精确候选边缘集合。

此模块用于广域搜索阶段。

候选构造必须使用严格覆盖几何，而不是通过像素量化或响应插值改变实际目标。

开发测试比较逐特征候选集合与图像区域共享候选集合的总计算成本。

## 11.7 RAEE 自适应策略

区域尺度较大时：

- 优先使用 frame preparation；
- 保守视锥排除；
- 图像区域共享候选集合；
- 不强制进行昂贵的逐特征局部近邻认证。

区域尺度缩小时：

- 启用投影位移界限；
- 缩减精确候选边缘集合；
- 判断十近邻集合是否稳定。

局部下降阶段：

- 优先使用固定十近邻认证；
- 对不稳定特征精确回退。

选择策略必须基于实际成本，而非人工假定某种预处理必然更快。

定义：

$$
T_{\rm RAEE}=T_{\rm prep}(\rho)+
nT_{\rm eval}(\rho),
$$

$$
T_{\rm base}=nT_{\rm original}.
$$

预处理的盈亏平衡点：

$$
n_{\rm break}=
\frac{T_{\rm prep}(\rho)}
{T_{\rm original}-T_{\rm eval}(\rho)}.
$$

只有分母为正且预计评估次数超过相应阈值时，才有理由采用该区域预处理。

开发阶段先建立固定的策略选择表，正式联合方法允许依据实际搜索区域和预计查询次数动态选择。

不研究底层 CPU/GPU cache、汇编或硬件内存布局；已有成熟库可以直接使用。

---

# 12. B1 独立验证

在匹配的候选旋转集合上比较原求值器与 RAEE。

选用冻结的 12 条 Train 开发轨迹。

区域尺度：

$$
\rho\in\{0.1^\circ,0.5^\circ,1^\circ,
3^\circ,5^\circ,10^\circ,18^\circ\}.
$$

分别考察区域内查询次数：

$$
n\in\{1,7,16,32,64\}.
$$

使用确定性候选生成器。覆盖区域内部、边界及代表性近邻/可见性切换情况。

记录：

- 每个候选 Loss 的绝对及相对误差；
- 可见性认证错误；
- 近邻候选覆盖错误；
- 实际十近邻距离及 Gaussian terms；
- 恒零特征比例；
- 固定近邻认证比例；
- 候选边缘集合大小；
- 原始及加速版执行时间；
- 预处理时间；
- 每个区域总成本；
- CPU time、wall time、峰值 RAM。

数学等价性不要求浮点运算顺序完全相同，但必须符合预先冻结的严格数值容差。

优先复用现有 Optimization Foundation 的数值一致性标准，并根据 Loss 求和与有限差分误差传播明确制定验收容差。

对同一原始 SGDSchaul 的七点评估过程：

- 比较 Loss；
- 比较 finite-difference gradient；
- 比较 curvature；
- 比较内部优化器状态；
- 比较逐步旋转轨迹。

如极小浮点差异可能改变边界判断或优化器分支决策，使用原始求值器复核。

任何可见性或近邻候选覆盖的实际错误均属于 B1 correctness failure，不允许通过总体平均误差掩盖。

---

# 13. B1-d — 解析导数与混合响应

B1-d 独立于 RAEE 的严格等价加速。

复用 Line A 的局部解析梯度和 Hessian：

$$
g^{AN}=\sum_iw_i^*g_i,
$$

$$
H^{AN}=\sum_iw_i^*H_i.
$$

原七点有限差分：

$$
g_j^{FD}=
\frac{L(\theta+he_j)-L(\theta-he_j)}{2h},
$$

$$
c_j^{FD}=
\frac{L(\theta+he_j)-2L(\theta)+L(\theta-he_j)}{h^2},
$$

其中 h=0.001 rad。

实现：

- D-FD：原始有限差分；
- D-AN：固定分支解析响应；
- D-Hybrid：在局部分支稳定且解析模型误差满足开发集冻结准则时使用解析响应，否则采用有限差分。

解析导数与原生 rotvec finite difference 必须转换至同一坐标系统后比较。

比较 signed curvature 时使用未取绝对值的 c_FD；比较 SGDSchaul 实际更新时复现其原有绝对值处理。

记录：

$$
E_g=\frac{\|g^{AN}-g^{FD}\|}
{\|g^{FD}\|+\epsilon},
$$

$$
E_H=
\frac{\|\operatorname{diag}(H^{AN})-c^{FD}\|}
{\|c^{FD}\|+\epsilon}.
$$

同时记录梯度方向余弦相似度、真实 Loss 下降、分支切换、计算成本及最终标定误差。

开发实验考虑有限差分半径变化，但原始 SGDSchaul 基线的 h 不得改变。

D-Hybrid 不允许通过 GT 决定是否接受解析响应。

所有跳转必须由原冻结真实 Loss 验证。

不得宣称解析响应与有限差分数学等价。B1-d 属于保持目标函数不变的优化方法变化。

---

# 14. B2 — Budget-Constrained Basin Acquisition

核心目标：

不再优化每帧即时预测质量，而是在固定资源约束下尽快达到稳定标定精度。

允许探索阶段不输出可用于融合的外参结果。实际系统概念上可采用 LiDAR-only，但本轮不执行 BEVFusion 或 LiDAR-only 推理，不实现最终 Acceptor。

冻结搜索域：

$$
\theta\in[-18^\circ,18^\circ]^3.
$$

使用原生修正 rotvec，并验证与此前 Global Gate 的物理坐标一致。

所有候选必须位于合法搜索域。

## 14.1 两类实验必须分开

### Fixed-prefix optimization

固定：

$$
T\in\{5,10,20,40\}.
$$

所有算法求解完全相同的 F_T。

预算为：

$$
b\in\{8,16,32,64,128\}
$$

次完整前缀目标评估。

每次完整前缀评估的逻辑成本为 T 个单帧评估单位。

固定前缀中的 SGDSchaul-style 对照调用相同 F_T，而非原 tracker 的 current-frame objective。明确记录其与真实在线 baseline 的区别。

### Causal online optimization

按原始观测顺序逐帧接收数据。

保留真正的 Original SGDSchaul（使用冻结 Oracle loss）作为基准。

另外建立 current-frame 与 cumulative-prefix 的匹配策略对照，避免把历史信息使用收益直接归因于广搜算法。

禁止访问未来观测。

---

# 15. B2-a — 广域探索算法

实现三种广搜策略 G1/G2/G3。

## 15.1 G1：确定性分层粗网格

在原生 rotvec 立方体中建立确定性分层网格。

初始空间分割为 3×3×3 个区域，初级中心坐标为每轴 −12°、0°、12°。

该设计覆盖原立方体的全部区域，但初始中心采样本身不构成连续全域最优性证明。

评估顺序采用确定性、尽可能均匀覆盖的序列：

1. 初始旋转；
2. 轴向分离候选；
3. 对角与剩余区域中心。

预算不足以覆盖全部初级中心时，保留尚未探索区域，不得声称广域搜索已完成。

根据当前真实 Loss 排名，在若干较优且彼此分离的区域中进一步细分。

保存多个候选下降井，开发阶段比较最大保留区域数 1、3、5。

## 15.2 G2：DIRECT

实现现有标准 DIRECT 方法，优先复用成熟数值库。

固定前缀实验使用标准有界目标。

记录：

- evaluated points；
- partitioned regions；
- incumbent；
- objective requests；
- termination reason。

在线版本可以复用区域空间结构，但旧前缀的函数值不能作为新前缀的可比 Loss。

新前缀上必须重新评价需要比较的区域，相关成本完整计入。

不得超过实际预算。若库函数的 maxfun 参数不能严格保证预算上限，则使用外层预算控制器中止额外查询，并保留合法的已评价候选。

## 15.3 G3：Region-Bounded Search

实现与 RAEE 共享区域几何界限的 branch-and-bound。

对第 j 近邻距离：

$$
d_j(R)\geq\max(0,d_j(R_c)-\eta_i).
$$

定义特征 Loss 下界：

$$
\underline\ell_i(\Omega)=
-\sum_{j=1}^{10}
\exp\left[
-\frac{\max(0,d_j(R_c)-\eta_i)^2}{2\sigma^2}
\right].
$$

对于恒不可见特征：

$$
\underline\ell_i=0.
$$

无法给出有限投影界限时：

$$
\underline\ell_i=-10.
$$

始终有：

$$
\overline\ell_i=0.
$$

由于冻结 Oracle 可能包含极小的负浮点权重，禁止擅自裁剪权重。

加权下界为：

$$
\underline L_t(\Omega)
=
\sum_{w_i\geq0}w_i\underline\ell_i+
\sum_{w_i<0}w_i\overline\ell_i.
$$

累计下界：

$$
\underline F_T(\Omega)=
\frac1T\sum_t\underline L_t(\Omega).
$$

若：

$$
\underline F_T(\Omega)>
F_T(R_{\rm incumbent})
$$

并且考虑保守数值容差，则可以严格排除该区域。

使用确定性的最长边区域细分及下界优先队列。

区域候选中心必须是合法可行旋转。

注意：

- 不可见处 Loss 为零，不能错误使用只对可见点成立的紧界限排除区域。
- 下界计算本身需要计入预算。
- 不允许仅因区域中心 Loss 较差就将整个区域标记为严格剪枝。
- 无法认证的区域必须保留。

记录：

- 区域下界紧密程度；
- bound computation cost；
- 认证剪枝比例；
- 未解决区域；
- incumbent loss；
- 剩余最小区域下界；
- 可行解与全局下界的 gap。

仅在完整覆盖、严格下界及终止容差均满足时允许使用 global certificate 一词。

---

# 16. B2-b — 局部快速下降

实现以下局部优化器：

L1：原 SGDSchaul；

L2-P：Powell；

L2-Q：BOBYQA；

L3：解析响应信赖域。

Powell 与 BOBYQA 是不同算法，必须分别实现和记录，不可混作同一实验结果。

## 16.1 L1

严格复用原始 SGDSchaul。

如果广搜结束后发生大幅旋转跳转，必须重新初始化与旧位置相关的优化器统计状态。

重新建立 burn-in 或使用经验证的重新线性化状态，其所有 Loss 计算必须计入预算。

不得将旧位置的梯度及曲率统计无条件沿用至新下降井。

## 16.2 L2

使用标准有界 Powell 与 BOBYQA 方法。

可以利用广搜阶段已有且属于同一冻结目标的有效局部采样信息；如果现成库不支持导入历史样本，则如实记录，不得宣称已实现样本复用。

三维完整二次模型具有十个独立系数。

必须检查用于局部拟合的候选点分布和数值条件，不能仅依赖七个轴向点恢复全部交叉曲率。

## 16.3 L3

在当前 SO(3) 局部右扰动坐标中构造：

$$
q(\delta)=F_T(R)+
g^\top\delta+\frac12\delta^\top H\delta.
$$

求解：

$$
\min_{\|\delta\|\leq\Delta}
g^\top\delta+\frac12\delta^\top H\delta.
$$

初始信赖域半径：

$$
\Delta_0=1^\circ.
$$

最大半径 5°。

若 H 正定且 Newton step 可行：

$$
\delta=-H^{-1}g.
$$

否则求解适当的 trust-region subproblem，包括不定 Hessian 情形。

使用真实冻结目标验证：

$$
q_{\rm ratio}=
\frac{F_T(R)-F_T(R\operatorname{Exp}([\delta]_\times))}
{-g^\top\delta-\frac12\delta^\top H\delta}.
$$

若预测下降量不为正，不接受跳转。

初始固定规则：

- q_ratio<0.1：拒绝，信赖域缩小为原来的一半；
- 0.1≤q_ratio<0.25：接受有效真实下降，缩小信赖域；
- 0.25≤q_ratio≤0.75：接受有效真实下降，保持半径；
- q_ratio>0.75 且步长接近边界：接受并尝试将半径扩大两倍，不超过最大值。

所有候选均须满足原始 rotvec 可行域。不可行的候选不得简单投影后继续使用原预测下降量，应重新计算实际候选位移和相应预测。

解析模型严重失配时回退至 FD 或经过验证的局部无导数优化器。

以上为第一轮确定性数值规则；若开发实验要求修改，只能在正式 Test 前形成明确的新配置版本，不得隐式调整。

---

# 17. B2-c — 探索长度与下降井确认

固定探索窗口：

$$
T_{\rm explore}\in\{5,10,20\}.
$$

首先研究同一组物理候选在：

$$
F_1,F_5,F_{10},F_{20},F_{40}
$$

下的排名变化。

记录：

- Spearman rank correlation；
- Top-k candidate/region retention；
- 最终较优候选是否被早期淘汰；
- 下降井位置漂移；
- 错误淘汰率；
- 早期与后期目标偏好反转。

正式在线算法只允许使用当前已获得的目标值及历史信息进行筛选。

不得跨不同前缀直接比较未重新求值的绝对 Loss。

实验比较：

1. 固定探索长度；
2. 多候选保留；
3. 允许重新探索已淘汰区域；
4. 基于当前区域下界证据的自适应切换。

固定前缀中可以使用有效区域下界确认不存在更好的远端区域，但该结论仅适用于当前目标。

不保证增加未来观测后该下降井仍然最优。

---

# 18. B2 预算协议

原 SGDSchaul 基准：

- 40 个观测；
- 每帧 7 次单帧目标评估；
- 前 10 帧 burn-in；
- 之后最多 30 次实际更新；
- 总逻辑单帧评估预算 280。

在线预算倍率：

$$
b\in\{0.5,1,2,4\}.
$$

任意时刻 t 的累计预算上限：

$$
B_b(t)=\lfloor7bt\rfloor.
$$

可以保留未使用预算，但禁止提前借用未来预算。

一次完整 T 帧前缀查询消耗 T 个逻辑单帧评估单位。

如果当前预算不足以完成一个完整前缀查询：

- 可以等待后续观测和预算；
- 或执行预先声明的单帧/低保真候选筛选；
- 但不同低保真候选必须在共同观测支持下比较；
- 最终确认必须重新使用完整冻结目标；
- 不得进行不受控的额外计算。

对精确缓存、同候选增量累计及区域界限分别记录：

- logical frame requests；
- physical frame evaluations；
- newly processed frames；
- reused exact results；
- bound evaluations；
- projected feature counts；
- nearest-neighbor query counts；
- Gaussian term counts；
- CPU time；
- wall time。

固定逻辑预算用于比较搜索策略。

固定实际计算时间用于比较 B1+B2 综合收益。

区域下界、预处理、失败的候选、回退、状态重建、历史样本重新求值等不能视为免费。

所有正式结果同时提供实际 CPU 时间口径，不能单凭函数调用次数宣称总计算效率提高。

---

# 19. B2 正式实验筛选矩阵

开发阶段首先使用原始精确求值器。

| ID | Global strategy | Local strategy |
|---|---|---|
| B00 | None | SGDSchaul |
| B01-P | None | Powell |
| B01-Q | None | BOBYQA |
| B02 | None | Analytical trust region |
| B03 | Hierarchical grid | SGDSchaul |
| B04 | DIRECT | SGDSchaul |
| B05 | Region-bounded | SGDSchaul |

B05 可以使用区域下界，但其候选精确求值仍使用原始版本，以区分搜索剪枝和求值加速。

额外设置：

- 广搜但不执行局部精修的对照；
- 同一广搜初始化下的局部优化器对照；
- 无广搜但允许同等完整预算的局部优化器对照。

固定前缀的广搜预算比例在开发集比较：

$$
\{25\%,50\%,75\%\}.
$$

余下预算用于局部精修。

开发评估后，选择表现较好的两个全局策略与两个局部策略进行 2×2 组合。

不直接在完整 Test 上运行大量未经筛选的全部组合。

正式在线比较必须保留原 SGDSchaul 及能够分离广搜、局部下降、时间累计影响的对应控制组。

---

# 20. B12 — B1/B2 联合优化

RAEE 统一接口至少提供：

- prepare_frame；
- prepare_region；
- exact_evaluate；
- region_bound；
- estimate_preparation_cost；
- evaluation_accounting。

B2 提供 region center、radius、预计候选次数和当前搜索阶段。

RAEE 根据这些信息选择对应求值策略。

区分两个研究贡献：

- exact_evaluate 的成本下降属于 B1；
- region_bound 引起的搜索区域剪枝属于 B2。

## 20.1 核心消融矩阵

| Search strategy | Original evaluator | RAEE |
|---|---|---|
| Original SGDSchaul | Baseline | B1 only |
| Selected broad + local | B2 only | B1+B2 |
| Region-adaptive search | Bound control | B12 integrated |

其中标准 B1+B2 使用开发阶段冻结的求值器选择策略。

B12 integrated 根据区域尺度和估计盈亏平衡点动态选择预处理方式。

解析导数 D-AN/D-Hybrid 作为独立局部算法因素，不混入 RAEE 的精确性声明。

## 20.2 联合实验要求

首先固定完全相同的 candidate sequence，比较原求值器与 RAEE。

然后固定相同搜索策略和逻辑预算，验证两种求值器不会产生非预期策略变化。

最后固定实际 CPU budget，允许 RAEE 节省的计算资源被 B2 重新分配至额外有效探索。

分别报告：

1. 单次求值成本下降。
2. 达到同等目标精度所需的求值次数下降。
3. 达到同等标定精度的实际计算成本下降。
4. 预处理与搜索策略的交互收益。
5. 联合策略是否因额外预处理成本或错误区域选择而产生负收益。

---

# 21. 数值参考解与 Global Gate

现有 Oracle Global Gate 仅有 2/12 的充分远端下降井覆盖。

不能宣称 Oracle 全局景观已通过验证。

本轮实现独立 Reference Builder：

- 复用冻结 Oracle 的历史候选 bank；
- 复用已有合法 Powell endpoints 和 Ceiling 候选；
- 所有候选重新使用当前冻结 Oracle 目标求值；
- 支持确定性多起点和区域下界搜索；
- 支持固定预算及可恢复检查点；
- 区分 GT-assisted 与非 GT-assisted 候选来源。

对 T5/10/20/40 分别建立经验参考解。

开发 pilot 每条轨迹每个前缀最多新增 128 次完整前缀求值作为第一预算档。更高离线参考预算需要根据 pilot 结果另行冻结。

不能为追求形式上的全局证明而无限扩大预算。

定义：

$$
R_T^*=
\arg\min_{R\in\mathcal B_T}F_T(R),
$$

其中 B_T 是已经实际评价的合法候选 bank。

若新算法发现更低 Loss 候选，应在所有算法执行完成后统一更新离线参考 bank，并使用共同版本重新计算评价曲线。

不得让在线算法读取更新后的参考解。

始终报告剩余搜索覆盖限制。

---

# 22. Line B 统一评价

## 22.1 Ceiling 曲线

$$
A(T,b)=d_{\rm SO(3)}(\widehat R_{T,b},R_T^*),
$$

$$
B(T)=d_{\rm SO(3)}(R_T^*,R_{\rm GT}),
$$

$$
C(T,b)=d_{\rm SO(3)}(\widehat R_{T,b},R_{\rm GT}),
$$

$$
G(T,b)=F_T(\widehat R_{T,b})-F_T(R_T^*).
$$

A、B、C 不可简单相加。

G 允许为负，负值表示当前有限参考 bank 尚未包含更好的合法候选。

## 22.2 Time-to-Calibration

对：

$$
\epsilon\in\{0.5^\circ,1^\circ,2^\circ\}
$$

定义连续 5 帧保持目标精度的区间起点：

$$
\tau_{\epsilon,5}=
\min\left\{
t:\max_{j=0,\ldots,4}
d(\widehat R_{t+j},R_{\rm GT})
\leq\epsilon
\right\}.
$$

分别记录：

- 稳定区间起点；
- 第五个连续合格观测的确认时刻；
- 实际观测时间；
- 累计计算时间；
- 累计逻辑评估量；
- 累计实际 kernel 工作量。

GT 仅用于离线测量，不得参与在线停止决策。

未达到阈值的轨迹按未成功恢复或右截尾处理，不允许从统计中删除。

## 22.3 其他指标

- Fixed-budget recovery rate；
- Compute-to-threshold；
- Wrong-basin rate；
- Rebound rate；
- Final SO(3) error；
- Error-versus-observation；
- Error-versus-logical-work；
- Error-versus-CPU-time；
- scene-clustered paired uncertainty。

原始 0.5°、1°、2° 阈值仅作为几何精度研究指标，不得宣称它们已经对应 BEVFusion 的可靠预测阈值。

CARLA 静态及动态控制在 nuScenes 基本验证完成后复用。

如果现有 CARLA Numerical Oracle 权重和动态轨迹之间不存在已验证对应关系，不得直接迁移静态 Oracle 权重到动态实验。标记动态 Oracle 实验未就绪并列出必要准备工作。

---

# PART C — CODE DEPLOYMENT AND ACCEPTANCE

# 23. 公共代码模块

保持原始科学代码不变，新建独立 Phase II 模块。

推荐逻辑结构：

```text
phase_ii/
├── protocol/
├── common/
├── line_a/
│   ├── weight_space/
│   ├── losses/
│   ├── descriptors/
│   ├── temporal/
│   ├── training/
│   └── evaluation/
├── line_b/
│   ├── exact_evaluation/
│   ├── derivatives/
│   ├── global_search/
│   ├── local_search/
│   ├── reference/
│   ├── online/
│   └── evaluation/
├── tests/
└── orchestration/
```

该结构是逻辑建议，实际代码位置服从现有 repo 组织方式。禁止覆盖冻结的 Conditional v1 与 Optimization Foundation。

每个模块必须提供明确的输入、输出、数学定义、资源计数、异常处理和测试。

公共几何数学可以共享，但 Line A 与 Line B 必须保持独立配置与实验记录。

新代码必须包含完整 runner，而不仅是数学 notebook 或零散函数。

## 23.1 必须交付的实验控制器

- A0 weight-space runner；
- A1 loss verification；
- A2 descriptor builder；
- A3 factorial training runner；
- A4 temporal ablation runner；
- A5 conditional history runner；
- B1 exact evaluation benchmark；
- B1-d derivative benchmark；
- B2 fixed-prefix runner；
- B2 causal online runner；
- B12 integrated runner；
- reference builder；
- final evaluation and figure generation。

所有正式 runner 支持：

- frozen configuration；
- deterministic manifest；
- bounded budget；
- checkpoint/resume；
- accepted/rejected/failed 状态记录；
- immutable input identifiers；
- output checksums；
- 资源开销统计。

禁止脚本默认启动大规模实验。

## 23.2 数学与代码测试

至少完成以下测试。

Line A：

- capped-simplex projection；
- 响应线性组合；
- frame 与 prefix normalization；
- odd/even 与 signed margin 恒等式；
- R Loss 梯度有限差分验证；
- M LP 合成可解析最优解；
- C 可行及不可行情形；
- 多窗口联合可行性；
- 描述子坐标、Jacobian、完整 Hessian；
- GT feature leakage rejection；
- 时间窗口覆盖；
- 历史状态因果性。

Line B：

- SO(3) 旋转区域覆盖；
- 三维位移界限；
- 图像投影位移界限；
- 严格及非严格可见性边界；
- 十近邻不变认证；
- 候选边缘集合包含性；
- 图像区域级候选共享；
- 区域 Loss 下界；
- 极小负权重处理；
- 原始与 RAEE 数值一致性；
- 原 tracker 七点更新轨迹一致性；
- 解析导数坐标转换；
- trust-region acceptance；
- DIRECT/BOBYQA/Powell 的预算终止；
- 全域候选可行性；
- future observation rejection；
- GT/reference rejection；
- online budget accounting；
- reference bank 版本一致性；
- checkpoint/resume。

对于数学证书，需要同时提供推导依据及边界、随机、退化合成测试。有限随机测试通过不能替代数学证明。

---

# 24. 文献基础

保留可追溯文献清单，不重复大范围文献检索。

Line A：

- Sobolev Training for Neural Networks, Czarnecki et al., NeurIPS 2017。
- Knowledge Transfer with Jacobian Matching, Srinivas and Fleuret, ICML 2018。
- Deep Sets, Zaheer et al., NeurIPS 2017。
- Deep Global Registration, Choy et al., CVPR 2020。
- Pixel-level Extrinsic Self Calibration of High Resolution LiDAR and Camera in Targetless Environments, Yuan et al., 2021。

Line B：

- Lucas–Kanade 20 Years On: A Unifying Framework, Baker and Matthews, 2004。
- Go-ICP, Yang et al., 2016。
- DIRECT, Jones et al., 1993。
- Generating Uniform Incremental Grids on SO(3), Yershova et al., 2010。
- BOBYQA, Powell, 2009。
- Hyperband, Li et al., 2018。
- 原始 OCaMo/LTO, Moravec and Šára。

文献只为数学方法提供依据。本协议提出的组合、区域界限与响应监督方法不得在未完成针对性查新前宣称具有原创性。

---

# PART D — RESOURCE PLANNING

# 25. 正式执行的资源估算

本轮只做估算，不申请资源。

首先复用历史测量：

- Conditional v1：九组训练总 orchestration time 13.7 min；
- 最大 M2：11,041 parameters；
- Oracle 历史完整构造已有实际 CPU 费用记录；
- Global Gate 与 Ceiling 已有物理目标评估、资源及预算记录；
- 原持久卷 210 GB。

从历史记录中提取真实吞吐量，不要仅依据理论 FLOPs 估算。

## 25.1 预计 Pod

优先计划：

- 1 台 CPU Pod；
- 8 vCPU；
- 优先 32 GB RAM；
- 挂载已有 EU-RO-1 持久卷；
- 有效计算 worker 数初步采用 4，实际按内存及吞吐调整；
- 禁止额外创建 GPU Pod；
- 禁止未经授权扩容持久卷。

检查 LP/QP 的峰值内存是否需要更高 RAM。

利用流式或分块方式避免构造全部数千万特征的冗余稠密矩阵。

不得仅因内存不足而自行增加实例配置或预算。

## 25.2 预算模型

对于每个阶段明确：

$$
T_{\rm compute}
=
N_{\rm jobs}\times T_{\rm job}
$$

或对于几何搜索：

$$
T_{\rm work}
=
N_{\rm frameeval}\times
\overline T_{\rm frameeval}.
$$

并根据实际并行效率：

$$
T_{\rm wall}
\approx
\frac{T_{\rm work}}{p_{\rm effective}}
+
T_{\rm setup}+T_{\rm IO}+T_{\rm serial}.
$$

费用：

$$
Cost=
T_{\rm billed}\times Price_{\rm hour}
+Cost_{\rm temporary\ storage}
+Cost_{\rm other}.
$$

原有持久卷费用与本轮增量计算费用分开。

注意固定前缀搜索中一次 T40 查询等于 40 次单帧逻辑查询。

例如，如果对 216 条轨迹的四个前缀均额外进行 128 次完整目标评估，则仅此参考解阶段的逻辑单帧评估量为：

$$
216\times128\times(5+10+20+40)
=
2,073,600.
$$

这是工作量上界示例，不代表实际必须重新计算全部这些单帧 Loss。

真实成本须考虑已有合法候选、重复评估、精确归档复用、区域预处理、缓存及物理求值数量。

必须据此计算整个实验的任务规模，避免在不清楚工作量的情况下直接启动全量搜索。

## 25.3 CPU Pilot 计划

准备一个单独可授权的 pilot，预算建议不超过 USD 0.50。

Pilot 应覆盖：

1. 新描述子的代表性完整 track 生成。
2. 一个 A0-M/C 数值问题。
3. 一个 M2-Response 训练片段。
4. 原始与 RAEE 的代表性 Loss 求值。
5. 一次固定前缀广搜。
6. 一次局部快速下降。
7. 一次完整 causal online trace。

记录实际：

- feature rows/s；
- LP/QP solve time；
- training tracks/s；
- physical frame evaluations/s；
- region bound evaluations/s；
- peak RAM；
- preparation overhead；
- temporary storage；
- durable output size。

本次只准备 pilot 指令及预算，不启动。

如果已有无新增费用的授权云端环境能够提供代表性测量，可以复用该环境，但不得擅自恢复收费 Pod。

## 25.4 预计正式执行规模

初始规划：

| Phase | Expected runtime |
|---|---:|
| A0 | 0.5–2 h |
| A1–A2 | 1–3 h |
| A3 | 0.5–2 h |
| A4–A5 | 1–3 h |
| B1/B1-d | 1–3 h |
| B2 | 3–10 h |
| B12 | 2–6 h |

以上只是当前 planning estimate，必须在 pilot 后修订。

本轮正式计算的初步预算建议为 USD 5–15，不构成资源启动或支出授权。

如果全量实验超出该预算，优先分阶段完成开发筛选，不得擅自减少冻结的正式评估人口或增加费用。

优先级：

1. A0 与 B1 正确性。
2. A1/A2 与 B2 开发筛选。
3. A3 与固定前缀搜索。
4. A4 与 B12 在线正式验证。
5. A5 条件推进。
6. 新独立确认集与下游 BEVFusion 实验另行授权。

---

# 26. 本轮交付与最终验收

本轮必须完成代码部署准备，而不是仅返回新的实验建议。

最终提交：

## 26.1 冻结协议

- 完整 experiment protocol；
- 各模块数学公式及坐标约定；
- frozen configuration；
- 数据与场景 manifest；
- 全部实验 ID；
- 选择与终止规则；
- 现有基线来源。

## 26.2 实现与验证

- 实际代码路径；
- 已实现模块列表；
- 数学单元测试结果；
- 合成测试结果；
- 已实际执行的真实数据 Smoke Test 结果；
- 未执行的真实数据测试及具体原因；
- 依赖环境锁；
- deployment manifest；
- 可运行命令；
- checkpoint/recovery 说明。

明确区分：

IMPLEMENTED / UNIT-TESTED / SYNTHETIC-PASS / REAL-SMOKE-PASS / DEPLOYMENT-READY / NOT-RUN / BLOCKED。

不得使用一个笼统的 PASS 覆盖尚未验证的正式实验。

## 26.3 资源报告

按 A0–A5、B1、B1-d、B2、B12 分别给出：

- 预估计算任务数量；
- 预计运行时间；
- CPU/GPU 需求；
- RAM 和存储需求；
- 预计费用；
- 估算依据；
- 误差与不确定范围；
- 所需用户授权；
- pilot 具体资源配置与命令；
- 正式执行顺序及停止条件。

明确说明是否有必要使用 GPU。不得仅因为任务涉及神经网络便默认申请 GPU。

## 26.4 科研交接

提供 Line A 与 Line B 的独立交接报告，明确当前代码对应的正式实验协议版本。

附相关 GitHub 基线、源代码、已有科研报告及验收报告的直接链接。

若获得远端写入授权并实际发布，则提供精确 commit 链接及新报告链接。

若仍为 GitHub 只读，则提供本地或已授权云端代码候选与报告的实际路径，明确其尚未发布，不得伪造 GitHub 链接。

继续遵守本地轻量化架构，只保留核心报告、实验导航及最终人工材料。

---

# 最终执行原则

完成全部代码实现与部署准备，尽可能并行推进 Line A 和 Line B。

保持研究目标明确：

Line A：构造具有正确物理响应的标定目标函数。

Line B1：在保持精确数学目标不变的情况下，降低目标求值成本。

Line B1-d：研究解析响应能否成为更加高效的数值下降信息。

Line B2：在固定 Numerical Oracle 与有限计算预算下，更快进入并稳定保持正确的标定区域。

Line B12：利用搜索区域与局部下降阶段的数学特点，联合优化求值过程和搜索策略。

本轮完成后进入 CODE-READY / DEPLOYMENT-READY 状态，并提交可供用户直接批准的正式实验启动方案。

未经进一步授权，不执行大规模正式实验，不新增付费资源。