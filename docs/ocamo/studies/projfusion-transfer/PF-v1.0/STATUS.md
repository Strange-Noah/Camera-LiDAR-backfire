# PF-v1.0 · 云端收取与迁移审查

2026-12-27 · [资产清单](artifacts.json) · [恢复步骤](RESTORE.md) · [实测回执](cpu-restore.json) · [模型核对](inspection.json)

**已通过 CPU 离线恢复。原始工程不能直接用于 ABC。** 建议先冻结主 checkpoint，在模型外处理数据和坐标差异。官方 test 传感器数据未取得，CUDA 扩展尚未编译，未运行任何标定推理、训练或历史测试。

## 核验结果

| 内容 | 实际结果 |
|---|---|
| R2 版本清单 | 26 个载荷共 4,520,115,652 字节，另列 10 个核查记录。目录内其他启动过程记录未计入总量。 |
| 直接来源 | 主模型、配置、两套 PointGPT、DINOv2 权重、三份源码与论文均通过收取时及独立会话复读。主权重 SHA-256 为 `71b28d665da5c8d17f7c93850fd5096c70dce8aeff0830b1702fb6be8525a0c8`。 |
| 独立恢复 | CPython 3.10.18，Linux x86_64。10 个分包内 124 个 wheel 的 SHA-256 全部重验。使用离线包和另行重打包的 KNN，pip install、pip check 均返回 0。 |
| 导入与反序列化 | torch 2.6.0+cu118、torchvision 0.21.0+cu118、timm、Open3D、nuScenes devkit、yaml_include 等在 CPU 上导入成功。torch.load 读取 426 项。未构造 GPU 网络。 |
| CUDA | NVCC、CUDART、CCCL 对照 NVIDIA 11.8.0 发布表校验成功。作者的 KNN_CUDA 0.2 直接下载地址返回 HTTP 404，保留原失败记录。另从 619617b 历史源重新打包，未声称等同失效的原 wheel。 |
| 数据缺口 | 官方 nuScenes test 的元数据、地图与真实传感器输入未归档。项目内 ABC 注册表未在本轮交给云端逐轨审计，既有协议数量不等于输入读回数量。 |
| 资源 | 五个成功提交的私有 CPU 会话均已回查结束。无 GPU 或付费实例。单对象临时访问凭据由平台按时失效，未写入科研仓库。 |

R2 清单位于 `s3://ocamo-research/projects/ocamo/projfusion/PF-transfer-v1/registry/MANIFEST_f5d3b3210673a6ca.json`。清单与本目录 artifacts.json 一致，共 9,140 字节。SHA-256 为 `f5d3b3210673a6ca3eac156337dafb26b6713b7dfeff91eb76d87dbd36401eed`。首次来源表在 registration/SOURCES_33a8f932610b2221.json。公开代码不含数据、权重和访问链接。

## 关于能否原样迁移的判断

保留上游主权重和网络结构是可行的起点。把作者的测试命令直接指向 ABC 则不可行。以下区分输入、模型与评价三部分，避免将接口适配误读成训练需求。

### 模型证据

在第二个独立 CPU 会话中从 R2 重读主模型、两套 PointGPT、DINOv2、三份源码、配置和论文，九份 SHA-256 均与收取会话一致。通过 PyTorch 的 weights_only 模式在 CPU 读取模型，统计见 [原始核对结果](inspection.json)。

| 比较对象 | 模型内条目 | 同名且形状相符 | 值完全相同 |
|---|---:|---:|---:|
| 图像编码器与 DINOv2 ViT-S/14 | 175 | 175 | 175 |
| 点云编码器与外部 KITTI PointGPT | 153 | 151 | 2 |
| 点云编码器与外部 nuScenes PointGPT | 153 | 151 | 2 |

主 checkpoint 共 426 项，含全部已观察到的 175 项图像编码器状态、153 项点云编码器状态和 98 项其他状态。比较前仅归一化包装器前缀，按键和形状对齐，逐项执行 torch.equal。比较没有构造 CUDA 网络，不能推出全部期望键均已匹配，也不能反推训练时的初始化来源。发布配置虽然引用 KITTI 命名的 PointGPT 文件，但不应把另一个名称含 nusc 的权重覆盖到最终模型。应当保留初始化所需文件，最终以校准 checkpoint 为准，并在 GPU 构造后比对全部键与形状。

### 数据证据

官方测试扰动共 150 场景、6,008 行，旋转向量范数转为角度后均值 4.827557°，其中 2,627 行至少 5°。作者训练、验证名单分别有 680、170 个场景，均与其官方测试名单无交集。上述是输入条件。它们不提供像素、原始三维观测、模型预测或本项目的性能结论。

对 R2 既有迁移归档的 533,572 行文件元数据做了名称计数。发现 trainval、mini、图像、LiDAR 和标定元数据相关条目，未匹配 v1.0-test 或 test_blobs.tgz。范围限于已查归档。该检查没有逐轨验证原始字节、核实跨项目训练重叠，不能证明当前所有项目轨迹都可直接加载。作者 [数据说明](https://github.com/gitouni/ProjFusion/tree/30236d6b3cc339d2515a04357555633a231ae650#link-nuscenes-dataset-to-the-root) 所需的 test 元数据和观测需单独取得。项目 Historical Test 不充当这一来源。

[ABC 控制器](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/33de978b50abbf6be933854cb3086b2881fa644b/docs/ocamo/studies/ocamo-sparse-geometric-response/unified_iii/ABC-v1.1/control11.py) 和 [逐帧入口](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/33de978b50abbf6be933854cb3086b2881fa644b/docs/ocamo/studies/ocamo-sparse-geometric-response/unified_iii/ABC-v1.1/worker11.py) 显示，两类输入需要区别处理。

| 项目开发部分 | 协议规模 | 接入前必须核对 |
|---|---:|---|
| Validation | 24 轨 × 40 = 960 帧次 | 已设计 JPEG、原始五列点云、K、时间戳与运动包读取。用原始 LiDAR 坐标下的 xyz，核对对应时刻。 |
| Train-fit 和 Train-inner | 84 轨 × 40 = 3,360 帧次 | 旧入口用图像和 x0…x39 特征包。按原始帧身份重新定位原生点云并核实覆盖，不能假定特征点与完整点云等价。 |

所有分母按登记协议统计。六相机可以共享同一时刻激光雷达扫描，不把 4,320 帧次视为独立扫描。前视单列，其他五视角单列。四个验证场景可以用于工程复查，作者训练场景重叠核清前不作为独立泛化结论。

### 保持网络不变的接入方法

设原始点到 ABC 的中间坐标为 A，ABC 的投影前旋转为 R 的转置。对同一时间约定和同一输入点，送入网络的等效绝对变换是 diag(Rᵀ, 1) A。仅当 A 确实表示该帧完整的 LiDAR 到中间坐标的刚变换，且其中不含不可用真值时才能这样组装。对运动引起的额外变换只补偿一次。先用合成已知点验证零修正、三个轴正负扰动和一次往返投影，再接入实帧。

作者三次更新均在一帧内左乘到六自由度绝对变换。保留原模型三次更新作为一个整体，将最终姿态转换回相同的传感器坐标约定，在 ABC 的控制变量中只保留旋转。若原始平移也参与了中间迭代，就将其标作六自由度推理的旋转投影。每次迭代强行重置平移属于算法改动。作者的独立重置输入不直接跨帧传递，ABC 连续模式应传递物理标定状态，下一帧重新计算时间补偿。

只在作者复现口径使用正确标定筛选的扩大视野。迁移主结果用合法初值筛选，两者匹配相同帧、采样与起点。统一使用整体旋转距离评价，另外保留 metrics.py 的欧拉角向量范数与联合成功率，禁止混淆单次命中与连续稳定。
