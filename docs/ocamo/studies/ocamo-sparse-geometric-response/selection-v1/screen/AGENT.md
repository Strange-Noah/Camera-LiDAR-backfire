# 发给 OExCa 本机 Agent 的执行指令 · SGR 配对初筛 01

使用消息中指定的 Strange-Noah/Camera-LiDAR-backfire 提交。接续已有 OExCa 控制端的 RunPod 和 r2-ocamo。按顺序完成归档分析、输入绑定、真实算力初筛、独立回读和关闭。先读 AGENTS.md、docs/ocamo/HANDOFF.md、docs/CLOUD_ARCHITECTURE.md、[本轮说明](README.md)、[1B 定义](../ORACLE.md)和[历史回收实现](../pilot/results/RECOVERY.md)。GitHub 交付沿用 noah/ocamo-experiments。不修改历史试跑和其他项目。受限数据、签名、日志和明细只进入现有授权私有环境。

## A　先完成已有 1B 的零新增算力分析

在控制端只需本目录 [pilot_review.py](pilot_review.py)、已有 boto3、r2-ocamo 及 OCAMO_ENDPOINT。新建私有临时目录 `PRIVATE`。即使后续算力或资料受阻，先做完这一项并交付。

```bash
set -eu
umask 077
python3 pilot_review.py --out "$PRIVATE/1b-review.json"
```

此入口只读已登记的 24,460 字节 real/offline.json，校验摘要和 26 个中心、7 组配对。若已独立恢复该文件，可加 `--file "$RESTORED/real/offline.json"`。输出的 private_rows 供受控回读。按 [README](README.md) 汇总原始读数、六组结果、等权偏好的翻转、双侧约束、偏移导致的权重及选中误差变化。重点解释 5° 六个中心与盲选错误峰的区别。单帧中未观察到的量留空。把脱敏结论写入新报告，先交付再继续，不以结果好坏阻断初筛。

## B　开机前把权限和输入落实

本轮以用户转交消息所授权的一台 RunPod CPU Pod 为限，优先前次 Secure cpu3g 的 2 vCPU、8 GB 内存、8 GB 临时盘。整轮自请求前 T0 算起至多 16,200 秒，新增总费用上限 0.40 美元，先到即止。要求报价含临时盘及附加费能覆盖整个上限且有退出余量，前次同价约 0.365 美元。若价格变化，按实际费率收紧外层保护或在授权范围内换同类 CPU。禁开 GPU、持久盘、追加实例、跨 Pod 自动续开、Validation、Test、完整矩阵及训练。不要改 Voting 调度。

1. 检查现有任务、已验同版本回执和实际余额。旧结果先复核。有同任务在途时接续该任务。无独立资源回收保障时先修复再申请。复用并针对本批适配 [原控制器及守护程序](../pilot/results/ops/driver.py)、[守护](../pilot/results/ops/guard.py)、[节点](../pilot/results/ops/worker.py)。**旧程序里硬编码了试跑对象、时限、白名单、路径和 13 个输入，不能原样启动。** 本次新前缀、新租期、新任务表，原归档只读。允许在原控制环境实现必要的签名、传输、停止、监测、回读适配和逻辑修复。科学参数有冲突时保留本版、标注缺口。
2. 以本提交的 `selection-v1/screen` 为下列命令的工作目录。打包 [source.json](source.json) 列出的源文件及本目录的 manifest.json 和 source.json。保持相对路径，或将 lsclock.py、original.py 放在 selection-v1 顶层。运行 `python3 freeze.py --check`。核对 [ABC 注册](../../unified_iii/ABC-v1.1/README.md)最终有效版本 6ea8cb8933a1，限内层 72–83。按注册核对 12 条轨迹、每轨 40 帧顺序、相机、点集、内参、几何、场景隔离与对象摘要。读取范围按原 Range 精确授权，Worker 下载后重新核对。
3. 在私有归档及原控制端查找 F4 的真实 13 条单位方向及顺序，三个构造半径的 s_a、s_c 和 GT 下同帧标定响应。沿用[历史 T2](../../execution/e3_t_matched_f4_worker.py)。生成私有 cal.json，字段 directions 为按原正负对顺序的 13 × 3 单位向量，s_a、s_c 各为 0.01°、0.1°、0.5° 三个尺度，source_sha256 为来源清单 SHA-256。记录文件本身的 SHA-256 为 CAL_SHA。对已有真实帧检查正负顺序、转动乘法方向、点身份、逐点损失差、严格解、前 5% 支持、净分差。可用同一批前端数据在 Worker 开始阶段复核。验收依据沿用归档阈值，另存逐项偏差。若历史构造与右乘不同，单独实现历史适配并复核，不能代入自建方向冒充 F4。若历史源确实不可达，标明未验项目，保留 1B 待完成，继续运行不依赖它的项目。
4. 完整时钟抽查只取 Train-inner 72、83。ABC 的训练输入是图像和预提取点，需要另从授权原始资料绑定同帧原始点云、相机运动消息。准备私有 raw.json，以字符串 72、83 为键，每轨按 token 顺序给 40 个字典，字段 token、time、lidar、motion 与 [worker11.py](../../unified_iii/ABC-v1.1/worker11.py) 的 packets 对齐，ref 是原点云的 R2 引用，包含 key、bytes、sha256 和可选 offset。源物理身份与哈希由控制端核实，原始输入只授权同一开发轨迹。先验证代码和冷前端与存量几何的配对一致性。若只有一轨可用仅做该轨。找不到的计时块列缺口，禁止把预提取特征路径报告为完整时钟。
5. 预装或缓存 Python 3.12 与 [requirements.txt](../pilot/requirements.txt) 对应的依赖。仅控制端需要 boto3。核验源码和清单。完成合成测试、签名模拟、回收守护、异常退出与断点恢复检查。授权和临时文件权限保持最小。控制端如无科学计算环境，只做编译、授权与回收预检，合成计算移至同一 Worker 内完成。

## C　一次有界部署

提交申请前记录统一 UTC 秒 T0。先启动独立控制守护并核实已签收租期，按唯一运行 ID 限定本次创建的资源。T0 后 15,120 秒前结束计算，15,600 秒前进入强制释放，余下 600 秒用于终态复核。设置供应商 stopAt、禁重启及容器退出自动销毁，守护继续复核终态。预算可能提前触及时进一步提早释放。进程 timeout 无法代替 Pod 回收。完成即释放，无需等满上限。

控制端签发临时输入，授予已确定范围。`stage.py` 只签读权限。已有控制器负责 Worker 软件包、新 R2 前缀逐个结果 PUT 与回读授权，禁止覆盖数据。不得把主账号密钥传入容器或 Git。

```bash
STOP_AT=$((T0+15120))
INDEX=$(python3 stage.py "$PRIVATE/grants" "$STOP_AT" --raw "$PRIVATE/raw.json")
```

如无任何冷输入，省去 --raw。将 grants 目录、已验 cal.json 和代码通过已有私有传输渠道送入 Worker。T0、INDEX 和 CAL_SHA 独立绑定到经校验的控制消息。以 Worker 内的绝对私有路径 WORK 运行。已签发的 URL 只能存在于受控临时目录，绝不进入输出归档。确保与控制端时钟对齐，外部守护覆盖安装、测试、正式命令、归档及退出全过程。

```bash
set -eu
umask 077
python -m pip check
python freeze.py --check
python bench.py > "$WORK/synthetic-bench.json"
python tests.py > "$WORK/checks.json"
python freeze.py --settings "$WORK/settings.json" --t0 "$T0" \
  --grants "$WORK/grants" --index "$INDEX" --cache "$WORK/cache" \
  --out "$WORK/results" --cal "$WORK/cal.json" --cal-sha "$CAL_SHA" --clock 72 83
python admission.py "$WORK/settings.json" > "$WORK/admission.json"
remain=$((T0+15120-$(date +%s)))
test "$remain" -gt 0
timeout --signal=TERM --kill-after=5s "$remain" python launch.py "$WORK/settings.json" "$WORK/admission.json"
python readback.py "$WORK/results" "$WORK/summary.json" --cal-sha "$CAL_SHA"
```

- 缺输入时使用 freeze.py 的 `--partial`。缺标定文件时去掉 --cal、--cal-sha 及回读的 --cal-sha，此时 1B 与额外九项 Oracle 对照保留未验。缺冷输入时将 --clock 放在命令最后，仅列可用轨号，无轨可用时只留 --clock。原定 38 项清单不缩分母。
- admission.py 取第一轨真实输入，分新进程比较旧求解器与显式单线程版本的目标轨迹、两种 QP 权重和候选分数，记录线程 CPU 增量。双进程测试用两个独立可用逻辑核。结果一致且同步吞吐提高才使用两个执行槽，其他情况按单槽。若对应数值不一致，先定位并保持原算法等价性，不能用吞吐掩盖差异。
- 先单独做两个计时块，再做固定工作量。计时期间不启动其他计算或并行传输。记录软硬件、CPU 可用集合、进程线程数与活跃增量、峰值内存、墙钟、入站及出站字节。交错计时次序由代码固定。若初筛更快，以真实用量结算。
- 外层控制器须在完整文件原子出现后同步结果，按任务 ID 及内容 SHA-256 验收。文件为 `clock-72.json.gz`、`clock-83.json.gz` 与 `fixed-{72..83}-{0..2}.json.gz`。忽略 .partial 文件。产物上传后立即独立回读，保留已验和失败原因。计时块传输延后至两块均结束。每个任务仅一个执行者，沿用唯一前缀和互斥锁。恢复时先取回已验文件，并在 settings.json 的 accepted 字典填入任务 ID 到文件 SHA-256 的映射，再签收 admission。任何恢复均沿用原 T0、资源和余额。到时优先关闭，禁止为补齐缺项自动开新实例。

## D　验收和交付

1. 控制端另从 R2 取回任务文件、版本清单、资源与费用回执，复核摘要与条件映射。运行同版本 readback.py，比对节点和独立结果。保留缺项、求解不可行与超时原始计数。独立抽查起点角度、历史因果性、逐帧交付时间、角误差、阈值事件、候选最优误差及额外误差、原始与放宽 1B 的同帧比较。不得仅凭存在结果文件验收。
2. 按三类初值分开报告，逐轨与按场景汇总。给出分歧十分位正负贡献、覆盖及同库排序、真值与错误中心双侧胜出、权重与响应替换后的变化、放宽版相对原版的中心偏移代价、棋盘格自身与交叉、直接参考与再赋权、历史窗口和错误峰、远场稳定恢复与恢复时长、近场主动无损和实际移动。给出各层有效分母及失败行。报告半组对全组 LP/QP 实测、冷前端与实际 P95、完整回放预算修订、双进程实测吞吐、费用与残余不确定性。
3. 本轮原始、标定与私有输出归档至唯一 R2 前缀。发布脱敏科研报告、表和图、控制适配源码、注册指纹、R2 索引、运行环境、恢复命令和独立核验凭据到同一指定研究分支。在新目录交付，不覆盖本次冻结源文件。更新研究索引，提交后逐件回读。完成时报告固定提交链接、R2 入口、实际完成数、所有缺口和资源关闭凭据。
4. 核实本次 Pod 终止、无附加卷、无后续调度、授权文件清除及过期、最终账单或待入账估值。停机优先于发布。无权读取、超时、自动审批拦截和其他确实阻塞的事项按真实状态说明，先完成所有可独立推进的工作。完成本轮即停，不扩展实验。
