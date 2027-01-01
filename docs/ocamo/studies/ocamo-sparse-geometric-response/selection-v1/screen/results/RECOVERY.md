# 私有恢复与版本核验

[运行源版本](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/2c35ed56f7a30064edfc84aa8e5e7723b876d0c6/docs/ocamo/studies/ocamo-sparse-geometric-response/selection-v1/screen/source.json) · [任务定义](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/2c35ed56f7a30064edfc84aa8e5e7723b876d0c6/docs/ocamo/studies/ocamo-sparse-geometric-response/selection-v1/screen/plan.py) · [1B 先行交付](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/d16fb51c381fa010c6a1b8843729c6386a964f69/docs/ocamo/studies/ocamo-sparse-geometric-response/selection-v1/screen/README.md) · [R2 入口](r2.json) · [147 件清单](manifest.json) · [恢复结果](recovery.json) · [控制端科学核验](audit.json)

冻结提交为 2c35ed56f7a30064edfc84aa8e5e7723b876d0c6。Train-inner 72–83 使用 ABC-v1.1 注册 6ea8cb8933a1ae7985036c8e6bfa8f61c36c856dc9f32d74b783fee9b3c00e31。每轨 40 帧，两场景隔离。私有对象只允许项目授权控制端访问。GitHub 保存相对键、尺寸、SHA-256、脱敏科研表和恢复程序。原始传感器、同帧关联、特征、位姿、完整逐帧明细、日志与私有账单身份保留在 R2。控制端私有绑定使用原对象的精确 Range、长度与内容指纹，不复制整个源归档。没有签名 URL 或账户密钥作为恢复入口。

## 只读复核

从此提交取本目录及 ops 子目录，在已有 r2-ocamo 配置和 OCAMO_ENDPOINT 环境的控制端、具备 boto3 的 Python 3.11 或以上环境执行。命令校验绑定清单，读回所有登记对象，在私有临时目录验证源码并执行相同 readback.py，比较节点与控制端摘要，不会创建算力。

```bash
umask 077
python3 ops/restore.py r2.json
```

完整审计另用 [audit.py](ops/audit.py)、[统计器](ops/tabulate_screen.py) 和 [图表程序](ops/figures.py)。需要授权读取注册几何以及 NumPy、SciPy，版本见 audit.json。将程序及依赖的 cloud.py 放入私有临时工作目录，按 source.json 中 source 字段还原冻结源码到该工作目录的 src 下。运行 python3 tabulate_screen.py 和 python3 figures.py。恢复与统计期间不要运行 driver.py。它是本次部署的审查材料。未授权再次付费执行。

## 身份与工程修正

- 根据[原协议方向](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/2c35ed56f7a30064edfc84aa8e5e7723b876d0c6/docs/ocamo/studies/ocamo-phase-iv-ceiling-attribution/execution/frozen/Phase_II/phase_ii/protocol/directions.json)、[三档尺度](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/2c35ed56f7a30064edfc84aa8e5e7723b876d0c6/docs/ocamo/studies/ocamo-phase-iv-ceiling-attribution/execution/frozen/Phase_II/phase_ii/protocol/v1_response_scales.json)和[历史 T2](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/2c35ed56f7a30064edfc84aa8e5e7723b876d0c6/docs/ocamo/studies/ocamo-sparse-geometric-response/execution/e3_t_matched_f4_worker.py)生成私有校准文件，SHA-256 为 7f7af7fbd60376a869fc134401b3791d1f720d43f3cc507f1b65098107fd3267。按原顺序取每对正向，GT 右乘。72、83 轨第 1、20 帧对照历史原始逐点权重和损失增量。点身份顺序一致，四个前 5% 集合完全一致，最大逐点响应差 8.52e−13，最大权重差 1.25e−5，最大净分差偏差 6.16e−9，无分差符号变更。原始解没有要求逐比特相同。详见 [parity.py](ops/parity.py) 与 [各帧偏差](resources.json)。
- 旧点云索引先找到 78/80 帧。按缺失两帧的原文件名补查同一历史资产索引，定位额外分片；80 帧逐项长度和 SHA-256 一致。按时间戳连接同帧外参与运动包，最大矩阵回代残差 4.55e−13。工作节点再次核对原始点云提角、图像边缘、运动变换和存量几何。原 motion.transform 由注册摘要锁定，仅提供其依赖的 NumPy 导入。
- [调度适配](ops/dispatch.py)保留冻结任务、锁和槽位，允许单项失败后保留失败状态并继续独立工作，两块独占计时完成才开放传输。[计数修正](ops/taskrun.py)仅补前端提前截止时缺少的 history=0。该路径确实发生 1 次。未修改冻结源文件或科研判决。控制端先行模拟签发的范围为 1,052 个引用。准入与实际执行均在唯一 Pod 内。每个完整任务先条件创建，再独立 GET，比对 SHA-256。未触发任务恢复或重开。
- [独立复核](ops/audit.py)从几何重建初始角度、时序及 H 的物理误差，逐帧复算 FIFO、交付、角度、1° 阈值、稳定恢复及积分，核对历史可用数量、34,020 个候选读数和 492 个中心版本。因果检查依据源码和可用历史计数，不声称从摘要恢复了全部中间优化迭代。归档的 source.json 保存完整运行代码。公开 ops 省略了四个辅助模块的本机调试入口，保留运行函数。私有 delivery 目录还保存完整原始计数和恢复证据。
