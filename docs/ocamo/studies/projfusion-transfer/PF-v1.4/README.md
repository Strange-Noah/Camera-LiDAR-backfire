# ProjFusion 六摄像头迁移 · PF-v1.4

[压测与开跑判断](RESULTS.md) 建议启用 single_eager，排除 96 和 24。原始批量压测的核验失败记录完整保留。

本次固定 TEST150 每场 10 种旋转与 1 个无扰动初值，保留全部 6,008 个关键帧，每个场景每路相机独立更新。仅部署非主测开发数据的工程压测。本文档和代码不签发正式实验。

## 样本和判据

沿用 [PF-v1.3](../PF-v1.3/README.md) 的原始矩阵、相机顺序、投影、单扫运动补偿和统计目标。先按原规则固定场景排位 r，令 x、y 为 floor(r/6) 除以 5 的商和余数。在 j 取 0、1，t 取 0 至 4 时，选择零基条件 k = 5((x+2t) mod 5) + ((y+t+j) mod 5)，供体为 (r+k) mod 6。干净组另算一次。每个场景的两组五次各自覆盖所有 σ 和种子，150 个旋转矩阵各用 10 次。

计划 39,600 条轨迹，1,586,112 次相机帧更新，4,758,336 个帧内迭代样本。每路每臂 1,400 条初始角大于 1°，100 条非零小误差，150 条干净初值。65 场有 10 次需恢复扰动，70 场有 9 次，15 场有 8 次。保持 6D/3D 与 current/initial 的四臂配对，每个观测使用三个内部更新。3D 每步屏蔽平移增量，锁光心。记录耗时，不以超时跳过观测。只计算一次预先确定的完整面板，不以 Test 结果选样、调参或提前停止。

主检验保留 PF-6D/current 的五路平均与前视末角差。仅纳入初始角大于 1° 的扰动。场景内条件等权，再对场景等权。按 15 条日志整簇重采样 10,000 次，并逐日志、逐种子复核。分别报告绝对恢复量、最后五帧均在 1° 内的恢复率、干净组损伤、光心位移及两因素主效应和交互。15 簇的统计推断存在不确定性。沿用上版的首帧冻结和零更新对照。项目 Historical Test 始终封存。

## 工程压测

- [design.py](design.py) 按既有清单验证固定分配。受信处理器 [pack14.py](pack14.py) 在官方首个 trainval 分包中选择 PF 训练内 T565 排位最前的两场完整开发序列。逐段和整包校验，逐帧核对六路相机、LiDAR、设备内参和自车姿态，分离真值与观测。GPU 推理子进程仅接收观测、带误差的初值、独立任务键及成对种子，不加载评分表。
- [fast.py](fast.py) 仅在同一批已到达观测内共享不可变图像与逐字节相同的有序采样点。首个网络预测共享的前提是输入、内参、状态均一致，之后按更新规则分离。每步按各自状态重新计算投影和融合。模型固定 eval，禁止随机推理，保留原始网络增量。
- [pipeline.py](pipeline.py) 分场景解码预取，合并可同时推进的轨迹，异步写入完整轨迹。单个场景最后一帧结束后不补齐、不复制。每次仅推进一个实际时间步。
- [stress.py](stress.py) 先核对 426 项权重、扩展、单路与批处理、换序、缓存与原路径，再走完整前视四臂的单路对照。矩阵最大元素差不超过 1e-5，采样索引相同，光心漂移不超过 1e-6 m。批量按 96、24、1 回退。数值准入失败时只保留工程吞吐证据，禁止解释为可用精度或自动进入正式实验。
- [worker.py](worker.py) 核验输入和轨迹输出，逐轨重读比对。节点退出后 [audit.py](audit.py) 用新的会话核对 R2 清单、回执和实例释放。正式运行仍需隔离签发、任务状态和跨会话恢复，开发压测不构成正式批次授权。

## 恢复

在受信控制环境使用父提交 5ce6895d75ec00ba53ae317cdc832f66abe174b4 提供的 PF-v1.2、PF-v1.3、nuScenes 全库清单与 PF-v1.0 的 artifacts.json、requirements-target.txt。将四个目录分别作为 v12、v13、ds 和 pf14 放在临时工作根，下放两个 PF-v1.0 文件至工作根。控制器使用 Python 3.11+、boto3、numpy、scipy、Pillow 和现有授权的 R2 配置与 RunPod 客户端配置。设定 AWS_ENDPOINT_URL_S3，PYTHONPATH 使用 pf14、v13、v12 三个目录。运行 python pf14/test_pipeline.py 检查两场不同长度与逐轨回读。启动入口 [launch.py](launch.py) 的 stage 只准备私有开发包，poll-ada 在有单独付费许可时使用。每个标识单次认领。临时启动对象、签名地址、原始数据、权重、云端实例和个人路径均不入库。

[资源与前序协议](../PF-v1.3/RUN.md) · [CUDA 扩展清单](../PF-v1.2/environment.json) · [完整数据清单](../../datasets/nuscenes-full-v1/archives.json)

## 版本和复查入口

- [压测结论](RESULTS.md)给出数值准入判断和时间、费用估算。首批 [release.json](release.json) 的文件摘要对应 [75e7a8f](https://github.com/Strange-Noah/Camera-LiDAR-backfire/tree/75e7a8fe201be706afdae6e51e6326f5dda0cea9/docs/ocamo/studies/projfusion-transfer/PF-v1.4)，[verification.json](verification.json) 对应 [4c03d91](https://github.com/Strange-Noah/Camera-LiDAR-backfire/tree/4c03d91f729677646790b8a615531e02c1bcb557/docs/ocamo/studies/projfusion-transfer/PF-v1.4)。首次跨会话核验在这两版基础上增加了无点重投影与原始字节验证。以 [inventory.json](inventory.json) 记录的每个私有 spec.json 为各次实际运行身份，当前 [delivery.json](delivery.json) 核对最终代码与记录。
- [audit.py](audit.py) 和 [handoff.py](handoff.py) 在首个实例销毁后复核回执，签发只读旧输出的独立恢复任务。复原历史任务时，初次运行的 pipeline.py、stress.py 和受信打包器使用 75e7a8f 版，后续独立核验使用实际 spec 对应的程序。受信准备当前保留原开发分支并增加正式清单检查。不要用最新文件覆盖历史摘要。
- [prior](prior) 保存 24 行对照及 CUDA Graph 失败时的 3 个程序，仅用于核查。首次回退的失败状态保留在 [negative.json](negative.json)。当前 [single.py](single.py) 使用原生单样本核函数，在同一步多个独立任务间按精确输入复用编码和原始首步预测。首次回退和最终回退均复用相同的已验证开发输入。
- [formal.py](formal.py) 为另行授权后使用的受信组件，含正式名单校验、150 场预打包、75 对任务、断点核对、上传回读及闭幕后离线逐轨评分。它没有创建资源或自行签发正式许可的入口。正确调用需要控制器从可信来源传入获准清单摘要、场景名单、环境/权重及资格记录，绑定原始矩阵与数据清单、正式开销和回收边界。正式数据与训练开发包的签发相互独立。按需续签对象权限，分段结果逐场验收。每个段使用同一冻结配置并保留所有逐帧记录。
- [test_formal.py](test_formal.py) 用合成数据核查未授权拒收、任务跳过、冲突拒收、非等长尾批、空点、写回和离线评分。[panel.py](panel.py) 在完整结果闭幕后再做六路配对和四臂统计，[test_panel.py](test_panel.py) 仅用已有的场景计数与旋转清单生成模拟数值。
