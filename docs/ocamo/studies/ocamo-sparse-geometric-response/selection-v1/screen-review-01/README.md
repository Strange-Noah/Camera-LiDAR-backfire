# SGR 配对初筛 01 复核与本机交接

本轮只复核初筛 01。GitHub 汇总表已复算，R2 逐帧复核等授权控制端执行。两个场景各有六条轨迹，同一轨迹用了三个起点。下文按轨迹配对描述。

[初筛报告](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/86cf5d761d8e5e5208cc070280d5ebcc4678bc85/docs/ocamo/studies/ocamo-sparse-geometric-response/selection-v1/screen/results/README.md) · [验收凭据](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/86cf5d761d8e5e5208cc070280d5ebcc4678bc85/docs/ocamo/studies/ocamo-sparse-geometric-response/selection-v1/screen/results/verification.json) · [复核程序](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/133c0272bc95f0860f87b50c887f3730a673ebdc/docs/ocamo/studies/ocamo-sparse-geometric-response/selection-v1/screen-review-01/review.py) · [R2 索引](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/86cf5d761d8e5e5208cc070280d5ebcc4678bc85/docs/ocamo/studies/ocamo-sparse-geometric-response/selection-v1/screen/results/r2.json)

## 1. 错误姿态也会产生高度集中的响应

给定一个旋转中心，F4 通过调节特征权重，让该中心在附近的小扰动中得分更高。每条轨迹取第 20 帧，用严格 F4 计算权重。按单点权重与几何响应强度的乘积排序，求前 5% 特征占全部加权响应的比例。

| 指定中心 | 前 5% 响应占比 | 在指定中心双侧胜出的探针对数 | 用相同权重在真值处胜出的探针对数 |
|---|---:|---:|---:|
| 真值 | 98.34% | 59.75 | 59.75 |
| 偏离 0.5° | 98.41% | 60.47 | 20.43 |
| 偏离 2° | 98.75% | 60.06 | 12.68 |
| 偏离 5° | 99.32% | 60.69 | 13.51 |

每帧有 64 对留出扰动，每对沿同一方向正负各走一步。中心得分同时高于两侧才记一次胜出。真值有 12 个中心，其他每档每帧六方向。5° 组从同一个原始起点做单帧局部搜索，平均向所指定的错误中心靠近 1.024°，同时离真值远了 0.642°。这说明高集中度可以和朝错误方向更新同时出现。[逐中心表](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/86cf5d761d8e5e5208cc070280d5ebcc4678bc85/docs/ocamo/studies/ocamo-sparse-geometric-response/selection-v1/screen/results/centers.csv)

另一个对照直接考察盲参考能否替代真值。在 5° 人工起点各轨第 20 帧，固定同一个评价候选库 H 和可见点集，比较选中候选与真值的角距离。此处 5° 指起点误差，上表 5° 指传给 F4 的中心偏移。

| 赋权依据 | 平均误差 | 落入 1° 内 |
|---|---:|---:|
| 等权 | 3.228° | 2/12 |
| 当前帧估计构造 F4 | 3.872° | 2/12 |
| 过去五帧估计构造 F4 | 3.227° | 2/12 |
| 真值构造 F4 | 0.529° | 12/12 |

这一结果体现了参考中心对最终选解的影响。要进一步判断稀疏性有多少来自原始几何，需要对照同帧的未加权响应。已有归档记录了这项量。[全可见集对照](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/86cf5d761d8e5e5208cc070280d5ebcc4678bc85/docs/ocamo/studies/ocamo-sparse-geometric-response/selection-v1/screen/results/controls.csv)

## 2. 历史直接参考减少了多少误差

每段轨迹内真值固定，因此保留初始外参的全程误差等于初始角误差。这条参照可直接计算，用于衡量净收益，不参与主动无损计数。A 表示按时间平均的角误差，E 表示末帧角误差。下表只含固定工作量闭环。

| 起点 | 保留起点 | 历史直接 A | 历史直接 E | A 低于起点的轨数 |
|---|---:|---:|---:|---:|
| 原始 | 5.702° | 4.855° | 5.597° | 8/12 |
| 0.5° | 0.500° | 1.425° | 1.999° | 4/12 |
| 5° | 5.000° | 4.777° | 5.521° | 5/12 |

原始组中，静态 H 无法覆盖真值 1° 邻域的五条轨迹，A 从保留起点的 9.026° 降至 6.658°，全部改善，稳定恢复 0/5。另七条从 3.327° 升至 3.567°。两组初始难度不同。H 是固定的评价库，闭环每步另取候选，因此这里的分层只描述收益集中在哪些轨迹。[逐轨事件](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/86cf5d761d8e5e5208cc070280d5ebcc4678bc85/docs/ocamo/studies/ocamo-sparse-geometric-response/selection-v1/screen/results/events.csv) · [覆盖](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/86cf5d761d8e5e5208cc070280d5ebcc4678bc85/docs/ocamo/studies/ocamo-sparse-geometric-response/selection-v1/screen/results/coverage.csv)

| 原始与 5° 共 24 个远场事件 | 实际移动 | 单次误差增加超过 0.05° 的移动 | 至少一次进入 1° | 最终稳定恢复 |
|---|---:|---:|---:|---:|
| 当前直接 | 840 | 382（45.5%） | 11/24 | 4/24 |
| 历史直接 | 343 | 161（46.9%） | 5/24 | 3/24 |
| 五帧均值 | 459 | 192（41.8%） | 11/24 | 6/24 |

历史直接取过去最多五帧各自优胜姿态中最居中的一个。五帧均值让最近几帧评价同一组候选，再按平均分选取姿态。前者在 19 个远场事件中始终未进入 1°。后者在固定 H 的非首帧上相对单帧等权平均降低 0.422°、0.612°、0.635°，但 0.5° 闭环仅 1/12 全程无损，独占计时仅 34/80 帧交付。移动次数和移动前的误差都随算法变化，需要拆开观察。[固定候选时间窗](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/86cf5d761d8e5e5208cc070280d5ebcc4678bc85/docs/ocamo/studies/ocamo-sparse-geometric-response/selection-v1/screen/results/windows.csv) · [实现](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/86cf5d761d8e5e5208cc070280d5ebcc4678bc85/docs/ocamo/studies/ocamo-sparse-geometric-response/selection-v1/screen/geometry.py)

## 3. 本机 Agent 执行指令

本次仅执行现有结果的只读复核。沿用项目授权控制端和现有 r2-ocamo 读取身份。禁止新建或重启付费资源、运行 driver.py、重新推理或求解、访问验证集和测试集、修改 Voting 或调度。私有对象只在内存中解析。向用户回报脱敏汇总与验收状态即可。

1. 按仓库 AGENTS.md 和 docs/ocamo/HANDOFF.md 接入。程序固定在提交 `133c0272bc95f0860f87b50c887f3730a673ebdc`，同提交的 `selection-v1/screen/results/` 目录只需 verification.json、r2.json、events.csv、centers.csv、coverage.csv、controls.csv、windows.csv。按仓库相对路径保留与 `screen-review-01/review.py` 的同级关系。使用原始文件字节。
2. 在授权控制端、已有 boto3 和 OCAMO_ENDPOINT 的 Python 3.11+ 环境，进入 `selection-v1/screen-review-01/`，依次执行下列命令。第一条只读 GitHub 表，第二条额外 GET 一份登记表与 36 个固定工作量任务，任务压缩体合计 13,836,417 字节。脚本只向标准输出打印汇总。

```bash
python3 -B review.py
python3 -B review.py --r2
```

3. 复核结果按 S1、S2 和 pooled 汇报，覆盖下面三组问题。关键字段缺失、哈希或配对数异常时单列原因，保留已核实的公开结果。只修复读取或口径问题，保持初筛原值与判据。
   - **响应集中度**。按真值、四档偏移、盲选错误峰列出 `mass`。q 是未加权响应强度，wq 是乘以 F4 权重后的强度。字段 `u_on_v` 表示按 v 选前 5%，计算这批点占 u 总量的比例。比较 `q_on_q` 与 `wq_on_wq`，用 `wq_on_q` 和 `q_on_wq` 检查两组选点保留对方响应的程度。先在同一帧平均六方向，再跨轨汇总。差值体现赋权和重排带来的变化，避免解读为因果贡献率。
   - **固定起点的时间信息**。看 `track_delta_deg`。D 为发现库，比较历史与当前直接估计。H 为独立评价库，分别比较五帧均值、平均名次、旋转中心样本与单帧等权。每轨配对相同 39 个非首帧，先取轨内均值，再给均值、中位数和改善轨数，负差为改善。两种候选库分别解释。
   - **闭环的进入与越界**。看 `transitions`。以当前直接、历史直接、五帧均值为主，分起点报告从 1° 外进入的次数 / 外部移动数、从 1° 内越界的次数 / 内部移动数、外部移动平均误差变化（outside_delta / outside_moves）。分母为零记缺失。移动次数与发生过入界的事件数分开报告。跨方法的差异包含各自经过的姿态和更新频率的差异。
4. 验收时核对脚本正常退出、两次 github 部分一致、严格 F4 加权响应占比、各臂移动数及 H 固定窗口差值回算一致。返回上述表格、两场景方向是否一致和剩余疑点。到此结束，第二轮实验另行决定。

**当前检查状态**。本次已运行 GitHub 表格模式，并用合成数据检查 36 项任务的读取与聚合、摘要损坏拒绝及越界计数不符拒绝。真实 R2 复核仍待执行。
