# PF-v1.4 坐标表示配对复算

[真实推理结果与判读](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/e12349fe71d0e70fe9a40842aaa9733254b65022/docs/ocamo/studies/projfusion-transfer/PF-v1.4/basis/basis31a/README.md) · [逐轨表](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/e12349fe71d0e70fe9a40842aaa9733254b65022/docs/ocamo/studies/projfusion-transfer/PF-v1.4/basis/basis31a/tracks.csv) · [私有资产清单](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/e12349fe71d0e70fe9a40842aaa9733254b65022/docs/ocamo/studies/projfusion-transfer/PF-v1.4/basis/basis31a/delivery.json) · [独立恢复与验收](basis31a/verification.json)

2026-12-31 已完成本轮回放。非前视末帧误差 40/40 改善，19/40 优于初值，末五帧稳定 0/40。工作节点已销毁。原始提交的取件脚本会在运行前因两个历史文件的末尾换行差异而停止。本分支保留了经双重哈希校验的修正。复核已有回执时使用 `python fetch.py d9f6bea7fbd38f6dfc2c3f9b694268f722efd9f9 verify`。下文为[原预设方案](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/d9f6bea7fbd38f6dfc2c3f9b694268f722efd9f9/docs/ocamo/studies/projfusion-transfer/PF-v1.4/basis/README.md)。

本轮复用 [angles27a](../angles/README.md) 的两个 T565 开发场景、原有两次注入、每场六路相机、3D/6D 与当前/固定筛点四种设置、每条 40 帧。两个场景均在作者训练名单中。48 条轨迹来自 12 个场景与视角组合，各有四种更新设置。保留逐轨原版作为配对对照，冻结权重、筛点、每帧三步、相机内参和车体运动补偿。试验仅涉及开发数据。

## 假设

点云编码可能对输入点云的朝向敏感。将坐标绕 LiDAR 的正 z 轴旋转 A，输入 p'=Ap，外参改写为 X'=X diag(Aᵀ,1)。物理投影保持相同。相机系左乘更新无需改动，输出右乘 diag(A,1) 映回原坐标后再递推。只在网络入口对已筛选的点做此操作。按通道固定前、右前、左前、后、左后、右后的旋转为 0、+55、−55、180、−110、+110 度。这些是假设的名义方向，没有按场景、真值或输出调参。固定虚拟方向只对齐大致方位，保留相机间视觉差异、俯仰差异和初始误差。

前视 8 轨的第 1 帧另做 90°、180° 两次独立探针，直接检验同一物理输入的坐标表示敏感性。前视 0° 对照保持原表示。原版、虚拟版各自递推，动态筛点臂可能从第二帧开始分叉。首帧及固定筛点要求索引完全相同。记录筛点后 float32 虚拟表示带来的三维投影前相机坐标误差，阈值 0.05 mm。

## 判读

预先报告非前视 40 轨全部配对末误差变化中位数、改善与恶化数、末五帧全部 ≤1° 的增失；同时按相机、场景与臂查看第一步、首帧三步及完整轨迹。前视两次探针仅测物理输出变化。对照历史 scalar.gz，逐轨重核原始稳定判定。前视恒等对照偏差 ≥0.0001° 或历史稳定判定变化时另报复现问题。判定转好也需要检查初始覆盖、近场破坏和独立轨迹。此处无零扰动条件，复用压测样本优先，暂不扩充主测。

## 运行及归档

沿用原控制端 Python 3.11+、numpy、Pillow、boto3、r2-ocamo、AWS_ENDPOINT_URL_S3 和 RunPod 配置。控制端在本目录运行 python check.py、python deploy.py dry，再执行 python deploy.py run。也可用 fetch.py 加完整提交号和 run 命令，在临时目录按 SHA-256 恢复依赖。无密钥入库。命令 verify 只复核已产生的回执和清理本任务的短期授权，不申请算力。

唯一标签 basis31a。单张 Secure RTX 4000 Ada，卡价 ≤0.28 美元/时，80 GB 临时盘，最长租期 1800 秒，卡与盘按 0.295 美元/时估算上界约 0.148 美元，总授权 0.20 美元。禁止并发启动或在失败后自动购买第二台。重用原 poll.py 的容器超时和退出销毁设置。控制端在任务完成后核实实例消失、清理临时签名包、独立回读私有输出。若控制端中断，在相同版本用 verify 补验。账单须单列核对。

R2 前缀为 s3://ocamo-research/projects/ocamo/projfusion/PF-v1.4/basis31a/。提交前核对原 pack-27a 及 angles27a 的对象与依赖；原版及虚拟版推理结束并上传后才加载评分表及旧结果。保留 original.gz、virtual.gz、probes.gz、paired.json、metrics.json、done 和 readback.json。后两个验证环节分别检查云端回读和控制端回读。代码提交本身只表示准备完成。
