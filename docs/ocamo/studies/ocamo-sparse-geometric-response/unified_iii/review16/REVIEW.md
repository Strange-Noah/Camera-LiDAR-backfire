# SGR UII–III · Validation 复核

仅限开发研究。保持 Historical Test 锁定。没有冻结 Phase III。以下结论适用于项目执行版本和实测硬件。原始传感器输入的 O 及 C0–C5 使用独立条件键。

## 六个架构问题

1. **修正输入有局部收益，恢复仍有地板效应。** F2-MLP、全人口、固定 12 请求下，5% 从错位输入的 16.772° 降至对齐后的 14.749°，两者均 0/24 确认。2.5% 从 17.120° 降至 16.984°，同样全失败。可见池 5% 的确认却从 2/24 降至 1/24，保持从 1 降至 0。50 ms 全池 5% 从 0 升至 2 条确认，保持仍为零。方向依赖支持池与预算。不能把输入错位视为全部失败的原因。[A 人口表](ABC_population.csv) · [逐轨差分及交互](contrasts.csv) · [置信界](NI.csv)
2. **稀疏化省计算，代价是恢复损失。** 四轨同 D4、正值映射、Exact、12 请求下，全可见、2.5%、5% 的平均 CPU 分别为 65.17、47.10、51.57 ms，确认分别 3、0、0 条，保持全为零。这里成本包含树构建，质量只代表四轨。资源档和重复矩阵仅对已登记组合提供证据。[四轨矩阵](../rep_matrix.csv)
3. **独立小头没有显示稳定收益。** 2.5% 和 5% 的固定调用下，单分数 λ=0.5 的末误差分别 16.376°、15.537°，小头 16.682°、18.381°。确认分别从 1/4、0/4 变为 0/4、0/4。97 次共同起点的有效检查均选中相同身份，639 个起点已分化，不能将后续闭环当作逐帧同支持替换。[身份核验](../rep_head_identity.csv)
4. **解析步可减少合法求解开销，等质量收益未成立。** 同四轨、D4、λ=0.5、总 12 请求，Exact 换成 O3，2.5% 平均求解从 20.70 降至 15.81 ms，确认从 1 降至 0。5% 从 29.37 降至 20.58 ms，均无确认。此处包含融合实现差异。T2 2.5% 的特权参照在固定调用下 O0 和 O3 都能 4/4 确认及保持。O2 另外允许 8 次精修，不进入等总请求结论。[求解器](ABC_operators.csv)
5. **平均预算调度没有稳定改善再恢复。** 单次跳变后两种比例、四种策略均为 0/24。重复跳变第 14 帧后仅 2.5% 动态策略出现 1/24，第 28 帧后所有条件为零。2.5% 重复跳变的动态策略覆盖 26.46%，时间平均误差 6.264°，固定信用策略覆盖 12.40%，时间平均误差 5.400°。每帧严格档另列为 fixed。动态实现主要依赖前次运动及发布状态，未验证更复杂的触发器。[事件记录](III_events.csv)
6. **没有找到合格的完整合法架构。** 13 配置、6 档、2 钟、24 轨、3 重复，共 11,232 个轨迹条件。156 格均未达到 23 条确认和 22 条保持的提议底线。以 Train 锁定的 50 ms V02 为参照，只有两种时钟的自比较通过双非劣。31 格观察到零占用与发布超限，不能据此承诺质量或硬实时性。两种时钟都没覆盖传感器前端。

![预算与稳定性](budget.svg)

## 证据与限制

- 19 个 UII–III 队列均有平台终态及授权清理回执。已验收 14,716 个 Validation 轨迹条件和 96 个 Train 内部闭环条件，另有训练、预处理与矩阵诊断。Worker 区间合计 7.708 小时，含输入恢复等开销。使用免费 CPU。资源费未单独出具账单，不将 R2 费用填作零。[运行账本](execution.csv)
- B 工程回归覆盖 16,000 个记录，选点、权重、候选次序一致，记录的最大 Loss 差与步长差均为零。实时模型路径各轨各比例中位数的平均总耗时从 B0 的 38.21 到 B1 的 29.27、B4 的 27.36 ms。只覆盖微基准，不推算整机加速。B1 合并了按需哈希与选择实现变化。[微基准](micro.csv)
- D4 全候选池硬选点在另一个 Train 留场景诊断中有 99.93% 的候选向量为零。软选择为 0%，F2 硬选择也为 0%。D4 在 UIII 中使用可见池，不能直接套用该退化率。修正输入后的不同监督仍须以闭环判断。[D 结果](D_matched.csv) · [软硬差](response_held.csv)
- 旧首轮 624 格见[独立对照](../context/REVIEW.md)。重复扫描按每条轨迹先平均三重复，再聚合 24 轨。50 ms 含建树时 V08、V11 均确认 20/72 个回放重复，分别保持 3/72、4/72。72 次回放共享 24 个样本。树就绪 50 ms 最佳平均确认 8/24，最高保持 4/24，二者不保证来自同一方法。计算 1° 以内连续五个新鲜输出，保持以全部轨迹作分母。A 是按真实发布间隔积分的平均角误差，E 是末误差，单位为度。超时返回和迟到发布分开计数。
- 在 50 ms 含建树的 13×3 次回放中，008 有新鲜输出却零确认，014 四次确认全部反弹，020 四次确认中三次保持，另有 707/1,560 帧占用超限。这三条均留在分母。建议最先核对 008 共同起点上的候选方向和有效支持，区分可用观测遭到错误排序与目标本身误导。禁止依据这些 Validation 结果调参。[失败表](failures.csv)中 confirm 和 held 为三重复平均后跨方法之和。
- 四场景两级配对、10,000 次、种子 1213，R 和 H 取参考减候选，E 取候选减参考。95 为单侧上界，1 与 6 表示去一轨或去一场景的范围。恢复损失不超过 5 个百分点且末误差增加不超过 0.1° 时通过历史非劣，保持单列。零失败的经验上界不能外推成零风险。CPU 类型和轨迹分片关联，绝对计时以同 Worker 表为准。汇总表 mean_track_p95 是逐轨 P95 平均，只作描述，曲线前沿标签仅作开发导航。[架构身份](architecture.csv) · [预算曲线](curves.csv) · [四轨交互](III_interactions.csv) · [R2 版本及文件导航](index.json)
- C 系列来自 Train 内 72 轨训练和留两场景 12 轨选择。C2 入选空间主干，C5 添加过去状态。全可见、2.5%、5% 入围者依次为 C5、C0、C3。全可见 C5 在内部确认 6/12、保持 2/12，C0 分别为 4/12、0/12。内部比较不得充作 Validation 证据。[内部成绩](inner.csv) · [逐轮记录](fit.csv)
- 恢复时发现最后一个 checkpoint 引用覆盖了训练汇总的本地索引。独立核验原任务完成记录、对象内容、24 个 checkpoint 和 960 帧运动变换，原始汇总字节与 R2 一致。修改收集器变量及落盘前断言，原错误索引单独保留。旧队列关闭后分别调度原生与匹配、固定调用与双时槽、短时槽三个互斥队列。没有重训或重复提交。最终 C/O 判断另见同目录更新。

## 数据入口

[ABC_held.csv](ABC_held.csv) · [ABC_operators.csv](ABC_operators.csv) · [ABC_population.csv](ABC_population.csv) · [ABC_scenes.csv](ABC_scenes.csv) · [D_by_track.csv](D_by_track.csv) · [D_matched.csv](D_matched.csv) · [III_events.csv](III_events.csv) · [III_interactions.csv](III_interactions.csv) · [NI.csv](NI.csv) · [architecture.csv](architecture.csv) · [contrasts.csv](contrasts.csv) · [curves.csv](curves.csv) · [execution.csv](execution.csv) · [failures.csv](failures.csv) · [fit.csv](fit.csv) · [inner.csv](inner.csv) · [micro.csv](micro.csv) · [native.csv](native.csv) · [native_rows.csv](native_rows.csv) · [paired_23.165933.csv](paired_23.165933.csv) · [paired_50.csv](paired_50.csv) · [paired_calls.csv](paired_calls.csv) · [paired_cold_edges.csv](paired_cold_edges.csv) · [paired_tree_ready.csv](paired_tree_ready.csv) · [response_held.csv](response_held.csv) · [scenes_cold_edges.csv](scenes_cold_edges.csv) · [scenes_tree_ready.csv](scenes_tree_ready.csv) · [strata_cold_edges.csv](strata_cold_edges.csv) · [strata_tree_ready.csv](strata_tree_ready.csv) · [traces_cold_edges_10.csv](traces_cold_edges_10.csv) · [traces_cold_edges_15.csv](traces_cold_edges_15.csv) · [traces_cold_edges_20.csv](traces_cold_edges_20.csv) · [traces_cold_edges_23.165933.csv](traces_cold_edges_23.165933.csv) · [traces_cold_edges_5.csv](traces_cold_edges_5.csv) · [traces_cold_edges_50.csv](traces_cold_edges_50.csv) · [traces_tree_ready_10.csv](traces_tree_ready_10.csv) · [traces_tree_ready_15.csv](traces_tree_ready_15.csv) · [traces_tree_ready_20.csv](traces_tree_ready_20.csv) · [traces_tree_ready_23.165933.csv](traces_tree_ready_23.165933.csv) · [traces_tree_ready_5.csv](traces_tree_ready_5.csv) · [traces_tree_ready_50.csv](traces_tree_ready_50.csv)

[原生完整时钟回读](native_review.md)
