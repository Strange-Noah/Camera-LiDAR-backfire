# OCaMo operating rules

Follow ancestor project safeguards. The current user-authorized OCaMo policy supersedes historical branch routing: use noah/ocamo-baseline for original unweighted calibration and noah/ocamo-experiments for later authorized extensions. Read docs/ocamo/HANDOFF.md before work. Do not modify historical Rotation branches, main, teammate branches or the closed local preflight branch. Do not create task branches.

Keep large sensor data, CARLA archives and checkpoints remote. No local bulk downloads, paid resource creation/start, large remote downloads or inference without authorization. Preserve the official objective, optimizer, feature extraction and parameters; isolate necessary adaptations. Do not build an alternative estimator before the official example runs. Conditional research requires scope-specific authorization. Never label unexecuted gates successful. Keep private raw logs outside Git and redact public reports.

## Cloud-only architecture

Follow [the branch's cloud architecture](docs/CLOUD_ARCHITECTURE.md). Use GitHub for source and scientific records, and authorized persistent Runpod storage for large data, models and outputs. Run normal development, validation and experiments in the cloud. Keep only selected final deliverables and human-authored materials on the Mac. Use verified reversible quarantine moves for local cleanup. Continue to honor scientific, permissions and spending boundaries.
## GitHub First · 科研归档与验收

GitHub 是项目唯一权威科研入口。正式归档顺序为 **实验完成 → 完整性核验 → 科研分支发布 → 从确切 GitHub commit 独立回读 → 选择性本地归档**。发布包须包含可复查的数学与物理推导、研究假设、设计、完整科研代码及配置、环境、原始和派生统计、完整实验矩阵、逐轨迹与逐帧结果、图表、正负结果、失败及未完成事项、资源和交接记录。结论必须能追溯到具体数据和统计过程。

受访问控制的原始数据、权重、checkpoint 和不适合 Git 的大资产保存在获准的持久云端存储。GitHub 必须有版本、完整 manifest、逐件 SHA-256、访问条件和可执行的恢复入口。公开仓库只发布获准公开的科研数值和脱敏记录。凭据、账户信息、受限制原件、数据访问标识、临时 Pod 和个人绝对路径不得成为权威入口。Mac 保留精选报告、图表和必要备份。采用原分支及原卷，执行与付费边界照旧。

只有从 GitHub 精确 commit 独立回读并通过完整性核验、可追溯审查和必要资产恢复核验，才能正式结项。挂卷尚未核验、没有保存和从未执行是不同状态，按证据逐项标注。冻结开发选择、Test 和策略选择间的隔离持续有效。Phase II 的 A Test 只进入 Line A 封存与评价，不提供给 B 的选择流程。只在用户指定的科研分支归档，不修改 main、其他分支或历史。
