# Unified Architecture II · Validation 回收验收

2026-12-15，Asia/Shanghai。接续 [原始人口报告](SGR_UNIFIED_POPULATION_READBACK.md) 和 [设计](SGR_UNIFIED_ARCHITECTURE_VALIDATION.md)，基线 f49b62093b332e25f97aa92ebc19e8bb8860a86c。仅分析 Validation，未访问 Historical Test、增加付费计算或训练网络。

|队列|初次回读可用|本轮补齐|产物生成 / R2 持久 / SHA 回读|官方末版和终态|末次平台列表时间|
|---|---:|---:|---|---|---|
|U-Extend 0|4|6|10 / 10 / 10|v11 COMPLETE|12-15 20:05:56|
|U-Extend 1|5|5|10 / 10 / 10|v11 COMPLETE|12-15 20:02:51|
|U-Mechanism|4|0|4 / 4 / 4|v4 COMPLETE|12-14 16:48:08|
|U-Selection 历史|4|0|4 / 4 / 4|v4 COMPLETE|12-14 14:27:55|

三条目标队列共 26 个批次记录。最初 15 次中 13 件可回收，另两次历史 NameError 无有效输出，保留失败记录。检查 R2、Kaggle 输出和旧授权包后，仅将未见已完成产物的 11 条交给原两条免费 CPU 队列，未重算 008/011。两个旧控制器曾要求无条件存在 PF2C，根据已存回执修复接收条件，仅在 V<K 时显式保留结构缺口。末轮清理标记 8b16c55b51b5、525c08727ef6。两控制器均退出，未设置新定时器，查询未见这四组临时 grant 数据集，工作暂存中无存活 grant 文件。已签 URL 有三小时期限，撤下授权包不代表所有签名提前失效。未产生新增付费计算，未取得独立 R2 账单。

[批次账本](unified_ii/sessions.csv) 含另四个历史代表批次，合计 30 次，28 个输出 SHA，记录意图时间、对象时间和按 elapsed 倒推的执行窗口。意图用批次标识时间，不冒充平台排队时长。官方 SDK 取末版号、末版代码和状态，列表核对最近运行。元数据单查 last_run_time 与列表及回执不一致，使用列表值。旧数字版本逐个拉取返回 HTTP 错误，未将当前状态回填到历史版本，也未把批次 ID 当作平台内部 Session ID。历史批次按独立 R2 回执、任务序号和 SHA 对账。临时环境已清理，历史授权的逐次远端撤销时间无法重建。

## 科研验收矩阵

- 两扩展集合互斥，按排除 000、006、012、018 后的升序交错取轨。原四轨与扩展只合并共有的 28 条条件路径，原 U1 额外 Softmax 及其余未扩展条件仍限四轨。两版 Worker 共同使用初姿态、相同尺度、T2、K、12 次上限、逐臂独立滚动和顺序随机流。版本字段摘要一致。以场景、摄像头、条件、40 帧 token 摘要及支持序列摘要建立[绑定](unified_ii/bindings.csv)。原程序校验输入哈希、元数据、相机时间、特征数与帧身份。历史只存索引序列摘要，不宣称重新逐点求解或证明每个旧版本源码逐字节相同。
- 24×40×2=1920 个帧比例格，27 条路径完整 24 轨。5% PF2C 在 008 第26帧 190<197、011 第20帧 187<194，958/960 帧可用，22 轨完整，两轨排除出该条件的整轨统计，原件保留。PF2B 在两处按实际切片短选。共有矩阵 26878/26880 条帧臂。PF2C 不签发全人口通过，不以补点改变定义。
- 机制分支 U3 96、U5 72、U6 232 条整轨条件，400×40 帧，U6 未重复计入 base/full。原统一队列含代表轨附加臂，共 1448 个轨迹条件，其中 2 个不完整。再归并九模型 144、Q3 96、Exact OU/OW 各 48 个旧轨迹条件，合计 2184 个位置、2182 个完整。104 个唯一轨迹级原件按工作线保留，重叠轨迹不能当成独立样本。6 组旧配对上界重算与旧回执一致。
- [全条件](unified_ii/conditions.csv) 的 scene0–3 为各场景确认数/保持数/末误差均值。SO(3) 用 GT 与估计相对旋转向量模长转度。只按新鲜输出累计连续 5 次 ≤1°，确认后再有新鲜超限即失去保持。H 分母含未恢复者。confirm_frame、first_relapse 为一基帧序，post 是确认后新鲜观察数，步前/步后均值只在可定义时统计。末误差包含失败轨。真实发布时间可用时保留 seconds，固定调用回放仅用帧序。changes 为姿态变化计数，不自动等于接受次数。延迟字段为对应扰动点之后首次再确认的观察帧数，空白含未确认或不适用，需对照压力条件。
- 24 轨用种子 1213 两级配对有放回抽样，抽四场景及每场景六轨，共 10000 次。ΔR、ΔH=参考减候选，ΔE=候选减参考。单侧 95% 分位上界限 .05 和 .1°，H 独立列示。[留一敏感性](unified_ii/omit.csv) 逐个重算剔除后配对均差，[配对](unified_ii/paired.csv) 另列去 008、同 CPU 子集和胜负。四轨与缺损子集不作 24 轨非劣判断。

## 复查和恢复

[Line I](SGR_U2_LINE_I_GEOMETRIC_SELECTION.md) · [Line II](SGR_U2_LINE_II_COMPUTATIONAL_AUDIT.md) · [Line III](SGR_U2_LINE_III_SOLVER_STATE.md) · [联合决策](SGR_U2_ARCHITECTURE_DECISION.md)

R2 只读证据为 [evidence.ref](unified_ii/evidence.ref)。桶 ocamo-research，路径 projects/ocamo/sparse-geometric-response/SGR_U2_EVIDENCE_9a193fe2d500.json，SHA-256 为 9a193fe2d5002c6eabdd05fa9a2818aa3764059118a542c13040cc3a1d77f8d7。沿用入口 efa6d336e65bd3ad7ce53a7401538ac45d1034e6c5db84547e11fef68df20e39，关联原件、程序、依赖、配置、平台终态及审计样本。F4 准入 d62f6c4eadba5d9726c873bf54d53f95696f8123e087999c169cab875610ddab，scale 44d05901590a2b5acf38967559b17530f5baa8f40b02cb5068b11107ddd0e064，模型 40f9329125d45696c043b3fade8c76bb0f8a98220d858825889517b1a441fa96，标准化 a1cfbe721cfc304dad5a0a1ef7b2b997fd1ae59241ef519c4f5a5387d913d8a3。

在获准的空白临时目录放入 unified_ii 的脚本与 evidence.ref。使用清单记录的 Python、NumPy、SciPy、PyTorch 和 botocore，授权身份由环境提供，设置 OCAMO_R2_ENDPOINT。按顺序运行下列分析，不启动优化实验或 Kaggle。

```sh
python3 restore.py --inputs
python3 review.py
python3 detail.py
python3 integrity.py
python3 profile15.py
python3 check.py
```

先验证清单和逐件内容 SHA。结果写入 review。需复核微基准时再运行 sample.py，单帧训练缓存核对依次运行 cacheaudit.py、channel.py。计时随机器变化，不应覆盖原记录。大表 gate_frames、mech_detail、q_detail、u_frames、pf 保存在 R2 交付索引。发布数据以轨迹序号替代场景和传感器标识，不含原始数据或运行凭据。
