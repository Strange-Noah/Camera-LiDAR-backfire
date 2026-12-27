# PF-v1.0 · ProjFusion 迁移准备

[迁移审查与验收结果](STATUS.md) · [恢复步骤](RESTORE.md) · [R2 清单](artifacts.json)

本阶段只整理 nuScenes 复现依赖、核对数据和装载路径，不启动训练和标定评测。用现有 ABC 开发数据做迁移，与复现作者在官方 nuScenes test 上的指标分开登记。项目 Historical Test 保持封存。

## 固定来源

- [论文](https://arxiv.org/abs/2603.29414) 和 [作者代码 30236d6b3](https://github.com/gitouni/ProjFusion/tree/30236d6b3cc339d2515a04357555633a231ae650)。上游许可为 GPL-3.0。各模型、数据和扩展保留原许可，公开仓库仅提供来源和复查方法。
- [上游对象与版本](sources.json) 列出源码、模型、论文和扩展。DINOv2 与 PointNet2 使用复查日可获取的提交，上游未注明训练时的准确提交。公开的 nuScenes 权重对应 10°、50 cm 范围。
- [原开发协议](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/33de978b50abbf6be933854cb3086b2881fa644b/docs/ocamo/studies/ocamo-sparse-geometric-response/unified_iii/ABC-v1.1/PROTOCOL.md) 与 [输入恢复逻辑](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/33de978b50abbf6be933854cb3086b2881fa644b/docs/ocamo/studies/ocamo-sparse-geometric-response/unified_iii/context/mapraw.py)。原始图像、点云、场景身份和映射仅留在获准私有存储。
- [环境目标](requirements-target.txt) 依据作者的 Python 3.10.18、PyTorch 2.6、CUDA 11.8 建立，另加 yaml_include 的发行包与编译工具。第三方库的补充约束是本项目复现选择，作者未提供完整锁文件。

## 代码和数据核对

1. [测试入口](https://github.com/gitouni/ProjFusion/blob/30236d6b3cc339d2515a04357555633a231ae650/test.py) 接收 `--config`，用 YAML 的 `path.pretrain` 指向校准权重。README 的 `--config_file ...pth` 与代码不符。恢复相对路径和本地 Torch Hub 后使用 `python test.py --config nusc_r10_t0.5.yml --run_iter 3`。运行前将输出目录指向新工作区，避免上游脚本清空旧结果。
2. [编码器](https://github.com/gitouni/ProjFusion/blob/30236d6b3cc339d2515a04357555633a231ae650/models/tools/attention.py) 依赖 Torch Hub 源码及 DINOv2 ViT-S/14 权重。PointGPT 初始化显式使用 cuda:0。需构建 models/tools/csrc 下的三个 CUDA 扩展、PointNet2、KNN_CUDA 和 models/pointgpt/chamfer_dist 的 chamfer 扩展。源代码可以归档，编译兼容性要在目标 GPU 镜像验证。
3. [PointGPT 装载](https://github.com/gitouni/ProjFusion/blob/30236d6b3cc339d2515a04357555633a231ae650/models/pointgpt/PointGPT.py) 中 PointTransformer.load_model_from_ckpt 读取与改名后未调用 load_state_dict。随后 core/tools.py 对校准 checkpoint 使用 strict=False。不可仅凭文件名判定实际生效的骨干。应检查装载后的缺失键、冗余键、形状和张量。
4. [原数据路径](https://github.com/gitouni/ProjFusion/blob/30236d6b3cc339d2515a04357555633a231ae650/dataset.py) 读取车体标定得到静态 LiDAR 至 camera 矩阵，先按正确标定扩大视野裁剪，再生成逐帧扰动。普通测试使用 CAM_FRONT 和 v1.0-test，配置采样 8192 点。独立计时设置 20000 点。项目合法迁移路径只能使用初估进行筛选。原始筛选仅允许在隔离的作者口径对照中使用。
5. ABC 将状态定义在运动补偿后的校正坐标系中。上游输入为 LiDAR 原始点与绝对变换，输出是左乘更新的六自由度外参。适配器要保留相机内参缩放、时间戳和刚体方向，避免重复运动补偿。单独报告完整六自由度原输出与回到校正坐标系的旋转结果，固定平移、传递上一帧状态和持续稳定评价都属于新协议。
6. 全量开发样本分层，先核对作者训练和验证场景的重叠。官方 test、ABC 开发轨迹和项目 Historical Test 不可混用。六相机迁移中单列前视与其余视角。耗时只记录，不截断。所有适配保持在上游网络外侧。任何网络或状态装载的修正应单列版本。

[阶段状态和复核入口](STATUS.md) · [云端收取](collect.py) · [静态分析及张量核对](inspect_assets.py)
