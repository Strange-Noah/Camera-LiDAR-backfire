# nuScenes v1.0 全量归档与 ProjFusion 覆盖核验

2026-12-27。全库 1,000 场景，14 个官方包共 372,952,636,500 字节，已写入私有 R2 并回读。10 个 trainval 包都补入了此前缺失的 M135 关键帧。对照 [PF-v1.2 原库存](../../studies/projfusion-transfer/PF-v1.2/coverage.json)，现可在数据层面覆盖完整 M135。

## 新增数据的用途

| 分组 | 场景 | 采集日志 | 七路齐全的关键帧，原有 → 现有 | 全序列齐备的场景，原有 → 现有 |
|---|---:|---:|---:|---:|
| M135 | 135 | 42 | 39 → 5,419 | 1 → 135 |
| V35 | 35 | 13 | 1,406 → 1,406 | 35 → 35 |
| T115 | 115 | 18 | 4,613 → 4,613 | 115 → 115 |
| 官方 test | 150 | 15 | 0 → 6,008 | 0 → 150 |

七路指六台相机与一台顶部激光雷达。M135 新增前视图像 3,853 张，其他五路各 5,380 张，图像合计 30,753 张，另增 LiDAR 扫描 3,853 份。各场景有 39 至 41 个关键帧。逐帧核对 sample 链、相机内参、安装外参、车体位姿和传感器各自的时间戳。全组 5,419 帧均可关联到相应的标定和位姿记录，可用于按路时间补偿。

沿用 [PF-v1.1 分组](../../studies/projfusion-transfer/PF-v1.1/README.md)。M135、V35 都在 ProjFusion 公开校准训练名单外，二者的扰动设计不同，分别报告。T115 是有训练重叠的参照。官方 test 在公开训练和验证名单外，已具备已知旋转注入与恢复研究所需的参考外参。官方 test 的目标检测真值未公开。不能仅据这两份名单断言预训练或选模阶段没有接触过其内容。没有把官方 test 并入既定面板，也没有读取项目 Historical Test 的封存登记或评估结果。归档覆盖不授予运行许可。

## 全库验收

| 划分 | 关键帧时刻 | sample_data 引用 | 非空唯一传感器文件 | 缺失 | 额外传感器路径 |
|---|---:|---:|---:|---:|---:|
| trainval | 34,149 | 2,631,083 | 2,631,073 | 0 | 0 |
| test | 6,008 | 462,901 | 462,900 | 0 | 0 |
| 合计 | 40,157 | 3,093,984 | 3,093,973 | 0 | 0 |

- 11 条重复引用全部来自 samples 下的雷达记录。两组之间没有相同的传感器路径。用归一化相对路径 SHA-256 的前 128 位匹配文件，全量比对非空成员与官方 sample_data，包括关键帧和 sweeps。原始图像、点云没有逐个解码。未运行标定、训练或评分。
- 复用了旧归档的 461,678,030 字节 trainval 元数据。实际新增原包 372,490,958,470 字节。包含 nuScenes v1.0 trainval、test 和地图扩展 v1.3。mini 是子集。独立的 lidarseg、panoptic、CAN 总线扩展和 nuImages 不在本次清单内。
- 从项目使用的 CloudFront 与 Motional S3 官方来源读取。限获准的[非商业研究用途](https://www.nuscenes.org/nuscenes#download)。共 5 个私有 CPU 传输会话和 2 个私有 CPU 匹配会话，均已结束。未使用 GPU。初次传输时 trainval02 和 trainval10 各发生一次导致该包中断的连接错误。补传分别复用 33 和 63 块。生成最终登记表时只接纳通过整包回读的版本。
- [源文件清单](sources.json) · [逐包 SHA-256 与恢复登记表](archives.json) · [逐通道计数](metadata.json) · [逐组核验与新增来源](membership.json)。表内分包索引从 0 开始，0 至 9 分别对应 trainval01 至 trainval10，10 为 test。公开文件只含统计和内容摘要。受限文件、个别路径的摘要索引和任务回执保存在私有 R2。

## 恢复和复查

私有 R2 登记表为 `s3://ocamo-research/projects/ocamo/nuscenes/full-v1/registry/4a2f0afe06b432f9176c1c3781f1b650ce4c307501ff1455fbfdedbab61620aa.json`。文件名是登记表本身的 SHA-256。已验收的传感器包保持压缩，转换为分块存储。后续按需在获准云节点复原。无需为日常运行重新获取官方源包。

1. 在有数据权限的隔离云端配置 AWS 身份与 AWS_ENDPOINT_URL_S3，使用 [restore.py](restore.py)。依次传入登记表 S3 URI、其 SHA-256 和原始文件名。--verify-only 只核验。默认将完整原包写至标准输出，进程成功退出后才能使用。每个分块及整包都应与登记表中的 SHA-256 一致。控制端不接收传感器数据。
2. [传输控制器](indexed_controller.py) 采用 Python 3.13、botocore 和 Kaggle API 2.2.4。需配置 NUSCENES_BUCKET、NUSCENES_PREFIX、NUSCENES_TRAINVAL_META_KEY 和 NUSCENES_KAGGLE_OWNER。受限键由私有登记表解析。任务标签唯一，分包互斥。submit 仅向私有 CPU 提供按对象和操作签发的临时链接。status 检查任务，register 汇总通过核验的分包。不得公开启动包或链接。
3. [原始下载任务](indexed_worker.py) 每 128 MiB 一块，验证 HTTP 范围与版本，写入 R2 后回读并计算 SHA-256，再按顺序计算原包 SHA-256 与基于 8 MiB 源分段的复合 ETag。读取解压流时仅索引非空传感器文件名。[续传任务](resilient_worker.py) 支持较小的 HTTP 范围、分阶段重试和已有块回读。对应控制器参数 --resilient。
4. [分组代码](groups.mjs) 接收 [PF-v1.1](../../studies/projfusion-transfer/PF-v1.1/README.md) 中固定版的 devkit splits.py 和 ProjFusion train.txt、val.txt。[匹配控制器](verify_controller.py) 需要 NUSCENES_PRIOR_INDEX_KEY 指向已有可信库存，使用私有分包任务映射和分组结果。先核对 [test](verify_test.py)，再运行[全库复核](verify_members.py)计入重复引用并核查两组路径交集。全库复核是最终口径。
