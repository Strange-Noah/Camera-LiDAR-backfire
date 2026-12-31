# 原 OExCa 控制端执行指令 · SGR 单次排错

你在已接入 RunPod 以及 r2-ocamo 的原 OExCa 控制环境，执行一次小规模工程试跑。使用交接指定的 Strange-Noah/Camera-LiDAR-backfire 提交，分支 noah/ocamo-experiments。先读根目录 AGENTS.md、docs/ocamo/HANDOFF.md、docs/CLOUD_ARCHITECTURE.md、本目录 [README.md](README.md)。完整方案的 1B 确认为计划内任务。本次只运行本目录的有界技术子集。不要启动整套研究、训练、Validation、正式 Test、其他项目或其他调度。

## 1　资源和停止时间

1. 本轮只使用一个临时 RunPod CPU 计算环境，单线程，不申请 GPU。以用户本轮明确授权的半小时为总上限，含 Pod 启动、安装、输入、试跑、结果回传、回读及释放。不要沿用其他项目或 PF 的金额授权。已有运行任务和挂载卷保持原状。先核对现有项目控制器、前次回执、报价、当前可用性与计费限制，避免重复启动。
2. 使用已有控制器的独立资源回收机制。提交申请前记录 UTC 秒 `T0`，同一时钟下至多第 22 分钟结束算例，第 25 分钟开始释放，给终态复核和释放失败的处理保留五分钟。提前结束即回收。工作进程的 timeout 不能释放 Pod。必须由原控制端对本次新建的临时 Pod 设置独立的超时终止，按请求身份核实它的终态。若控制端缺少限时回收功能，先补齐再发申请。没有跨 Pod 续跑或自动重开。
3. 先在控制端核验注册与输入哈希清单、临时授权和包完整性，尽可能在申请前准备 CPU 依赖。真实授权临近运行时签发。向 Worker 只传本次所需的临时读权限，不传入账号密钥。私有输入、签名 URL、授权文件、真实输出和日志留在授权的私有环境。

## 2　准备代码

以 `docs/ocamo/studies/ocamo-sparse-geometric-response/selection-v1` 为运行目录。把该目录下 `check_design.py` 和 `pilot` 子目录代码、上一级 `unified_iii/original.py` 一同送入临时运行目录。为节省传输可只把后者拷到 `check_design.py` 同目录。其 SHA-256 必须为 `16e9b2f75ec883b3d597229d9209bbcc8d1ad6d831a22d94b6b7e77eea56524b`。控制端逐文件核对提交内容。Worker 用 Python 3.12 和自有虚拟环境，避免改动其他作业。

```bash
python -m pip install -r pilot/requirements.txt
python -m pip check
python -m compileall -q pilot check_design.py
python pilot/run.py --synthetic --out "$PRIVATE_DIR/synthetic"
python pilot/readback.py "$PRIVATE_DIR/synthetic" synthetic
python pilot/tests.py "$PRIVATE_DIR/synthetic"
```

核对 [selfcheck.json](selfcheck.json) 中的点集核验、可行与不可行测试和次数。不同主机的耗时及含耗时摘要会不同。检查数值差异的原因，不用预期命中率作为准入条件。

## 3　签发并运行一次

控制端使用原有 boto3、r2-ocamo 和 OCAMO_ENDPOINT。`T0` 必须来自提交申请前的控制器记录。`HOST_PRIVATE` 与 `PRIVATE_DIR` 分别是新建的控制端和 Worker 私有临时目录，均仅拥有者可读写。确认两端时钟一致。

```bash
umask 077
STOP_AT=$((T0 + 1320))
GRANT_DIGEST=$(python pilot/inputs.py "$HOST_PRIVATE/pilot.grant" "$STOP_AT")
```

签发器从 R2 核验有效 ABC-v1.1 注册文件 6ea8cb8933a1，仅签发内层开发轨迹 72 的一份几何、六份图像与六份特征的临时读取，保留源对象的 Range 和 SHA-256。通过已认证的控制通道把 grant 文件传至 `$PRIVATE_DIR/pilot.grant`，给 Worker 传入 `GRANT_DIGEST`、`STOP_AT`，使用已有的私有传输方式。不要在公开输出里打印签名 URL。Worker 在同一运行目录执行以下命令，仅执行一次。

```bash
set -eu
umask 077
remaining=$((STOP_AT - $(date +%s)))
test "$remaining" -gt 0
test "$remaining" -le 1320
timeout --signal=TERM --kill-after=5s "$remaining" python pilot/run.py \
  --grant "$PRIVATE_DIR/pilot.grant" --digest "$GRANT_DIGEST" \
  --stop-at "$STOP_AT" --out "$PRIVATE_DIR/real"
python pilot/readback.py "$PRIVATE_DIR/real" train_inner_72_first_six
```

若超时或身份校验失败，直接保留已落盘分片与故障原因，进入回收。不要下载其他场景补样。当前试跑不要求历史 T2 方向或逐半径尺度已恢复。输出只供技术排错。

## 4　独立回读和关闭

- 用现有控制器把真实输出和私有日志送至本轮唯一 R2 实验前缀，按不可覆盖的运行 ID 存储。归档不含临时授权、密钥或签名请求。独立取回结果，运行 `python pilot/readback.py "$RESTORED_RESULT_DIR" train_inner_72_first_six`，逐文件核对摘要。若剩余时间不足，优先保全已完成分片和回收资源，在控制端继续核验。
- 读取 6 帧身份核对、投影等价检查、1B 25 或 26 个中心的 LP 可行性、严格与放宽 QP 成对数、历史可用标志、求解次数、首帧和后五帧主库耗时、LP/QP 耗时、CPU 型号及峰值内存。第六帧历史最多含前五帧。不可行是保留行，运行异常单列。LP/QP 耗时只覆盖实际调用，主库时间包含投影、近邻和矩阵构造。
- 及时使临时授权失效或等待其明确过期，清理本轮临时授权副本。独立核实本次临时 Pod 已终止、无遗留付费盘、没有下一次调度。回报计时边界、总分钟、费用与来源、私有归档入口、结果缺口和停止原因。区分技术运行成功、真实资产验收和科研验证。不得用六帧得出方法优劣结论。
