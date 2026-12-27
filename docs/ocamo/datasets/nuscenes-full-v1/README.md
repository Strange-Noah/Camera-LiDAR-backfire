# nuScenes v1.0 全量归档准备

2026-12-27 的检查点。已核查两个官方来源和两份元数据。**11 个传感器原包尚未在本次全量归档中入库**。已有的局部数据仍按 [PF-v1.2 覆盖报告](../../studies/projfusion-transfer/PF-v1.2/coverage.json) 管理。元数据计数不能替代实际文件验证。

## 范围和来源

使用已登记的 [nuScenes 非商业科研数据](https://www.nuscenes.org/nuscenes#download)，限获授权成员。按项目此前下载的 CloudFront 渠道核查清单，测试集大包 HEAD 返回 400，改查 Motional S3 后返回 200。S3 上 14 项均有长度和 ETag，另 13 项与 CloudFront 一致。官方提供的 test 不包含完整真值。项目自行封存的历史评估与官方 test 是两件事，未访问封存登记、输入路径清单或评估结果，未启动模型实验。

[sources.json](sources.json) 前 10 项是 trainval 全传感器分包，随后为 test 全传感器、test 元数据、trainval 元数据、地图扩展 v1.3。数据含 samples 和 sweeps。基础版 372,554,100,969 字节，地图扩展 398,535,531 字节，合计 372,952,636,500 字节。mini 是子集。语义分割、全景分割、CAN 总线扩展与 nuImages 不计入基础版。ETag 是源对象版本核查依据，未下载的包没有本地计算的 SHA-256。

## 实际核查

[metadata.json](metadata.json) 记录两个官方包的 SHA-256 与逐传感器计数。两次会话均已正常结束。私有 CPU 从 R2 对已有 trainval 元数据整包回读，校验先前存档的 SHA-256 和官方 ETag。另一私有 CPU 会话从官方 S3 下载 test 元数据，计算文件摘要及计数，只将核查回执存入 R2。读取元数据时只按目录及传感器计数，不回传样本路径。以下为 sample_data 的记录数，未逐文件解码。

| 划分 | 场景 | 关键帧时刻 | 各传感器关键帧文件 | 非关键帧文件 | 合计 |
|---|---:|---:|---:|---:|---:|
| trainval | 850 | 34,149 | 409,788 | 2,221,295 | 2,631,083 |
| test | 150 | 6,008 | 72,096 | 390,805 | 462,901 |
| 总计 | 1,000 | 40,157 | 481,884 | 2,612,100 | 3,093,984 |

## 恢复与续传

- 私有 R2 根目录为 `s3://ocamo-research/projects/ocamo/nuscenes/full-v1/`。当前不完整登记表位于 `registry/83fc8a40faa2e74e0aa432fb9ccd41896de16863e0df10024ea83be148472973.json`，文件名为其 SHA-256。只登记了原有的 trainval 元数据。新增的约 372.49 GB 涉及持续存储和原始数据中转，须确认对应授权后才能调度。
- [controller.py](controller.py) 使用 Python 3.13、botocore 和 Kaggle API 2.2.4。设置已授权的 AWS 配置、AWS_ENDPOINT_URL_S3、NUSCENES_BUCKET、NUSCENES_PREFIX、NUSCENES_TRAINVAL_META_KEY 和 NUSCENES_KAGGLE_OWNER。已有 trainval 元数据的私有键由上述登记表中的 parts 提供。只向私有 CPU 会话提供限对象、限时的读写链接。不要将任务启动包、密钥或临时链接公开。控制端仅处理清单及回执。
- [worker.py](worker.py) 以 128 MiB 为单位分块并发传输，逐块校验来源版本、范围和字节数，写入后回读 SHA-256，按原序计算整包 SHA-256 和基于 8 MiB 源分段的复合 ETag，必须与登记版本匹配。每包保存独立回执。已归档对象只读，已有分块重新回读，失败时仅对未完成原包采用新任务标签，禁止同一分包并发重复认领。
- 授权后按唯一作业标签和互斥文件索引使用 submit，按 status 检查进度，用 register 和各已完成索引到作业标签的 JSON 映射生成不可变登记表。索引从 0 开始，12 复用首次核查。命令行参数见 `python controller.py --help`。登记表的 complete 表示原始压缩包齐备。后续实验仍需将实际成员逐一匹配元数据并检查解码。
- [restore.py](restore.py) 仅供获准云节点使用，依次传入登记表 S3 URI、登记表 SHA-256 和原始文件名。默认按顺序校验各块再向标准输出写出原始压缩包，使用 --verify-only 只核验。只有进程成功退出才能接纳输出。控制端不接收原始样本。
- [test_transfer.py](test_transfer.py) 使用合成字节检查传输、跳过已存块、整包损坏拒收、原包重建和分块损坏拒收。[test_metadata.py](test_metadata.py) 为本次官方 test 元数据临时核查程序，使用受限启动包，仅返回计数和核验结果。
