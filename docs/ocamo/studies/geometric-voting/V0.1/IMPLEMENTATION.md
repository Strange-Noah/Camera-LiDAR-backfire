# V0.1 P1 实施版本与恢复

当前范围限定在两个 Train-fit 采集日志的工程验证。设计原稿中的正式实验、科学分层评分和发布策略选择仍未启动。元数据准备、共用前端与计票分开核验。本次使用受监督的控制端发起独立私有 CPU 会话。程序一旦提交，云端任务不依赖控制端在线，跨会话接续仍依赖控制端和网络。没有启用常驻调度器。

## 代码与环境

| 部分 | 可核对的版本 | 范围 |
|---|---|---|
| 设计归档和元数据 | [964983e](https://github.com/Strange-Noah/Camera-LiDAR-backfire/commit/964983ef8beed7061bbe170fe79a6cfd98d81f3b) | 开发正清单、两场日志隔离、逐测量坐标核对 |
| 真实前端 | [ca1455a](https://github.com/Strange-Noah/Camera-LiDAR-backfire/commit/ca1455aa6999f2ae912629c0546a05c5bebe3fcc) | 单次扫描和图像读取、特征提取、压缩回读 |
| 两场计票 | [de6d574](https://github.com/Strange-Noah/Camera-LiDAR-backfire/commit/de6d5743d924daff3b538ba91d8b0ba8cd893185) | 三进程计算，逐轨复唱，父进程独立读取 |
| 独立复核 | [1a48552](https://github.com/Strange-Noah/Camera-LiDAR-backfire/commit/1a48552a73efd62520bc863338cf691f1f1dd40f) | 两场交接控制脚本与第三方计算会话的倒序全量验证，求解器沿用上版 |

每个分片以 `spec.json` 的模块哈希和 `source.json.z` 为实际执行依据。后一文件用 zlib 解压得到模块与源码的 JSON 映射。元数据分片只处理正清单的两场关联，前端从私有归档读取限定成员。计算端 Python 3.13.18、NumPy 2.1.3、SciPy 1.16.3、OpenCV 4.14.0、PyArrow 23.0.1、x86-64、4 核配额、30 GiB 内存限额。C++17、O3、关闭浮点乘加收缩。OpenCV 和 BLAS 各限单线程。未另行捕获编译器小版本和镜像摘要。

## 实现边界

- Hough 在首场解码前加入 Sobel 法向差不超过 12°、切向占据至少 55%、拟合 RMS 至多 1.5 px。L/H 重复组用确定性逐组完全链接，保留所有成员。C 使用原边缘像素、方向桶和法向，E 破冠军同分时查 25 px 邻域并做方向与角距验证。未单独物化边缘链、分叉、Chamfer 图、地面标签和全部检测器淘汰记录。
- 特征匹配基于固定锚点，初筛使用包含相机角域和搜索半径的保守圆锥。精评分在每个候选下按图像边界和正深度裁剪。当前场景固定原生 1600×900，其他分辨率需要同步更改 C++ 裁剪边界。仅为已评分候选保存精确票。重新分箱或放宽超出保留范围的阈值需从原语重算。
- 机械确定性匹配按稳定 ID 构图与增广，路径改进容差 1e-13。未证明多组等价最优解的全局字典序最小性。同一主分与残差下的 E 破同分只计算争夺第一名的候选。完整次级排名可从原语重算。完整原始端点、K 和 U 可重建裁剪系数与像素残差，未将所有派生字段各自物化。弱向投影、按组删票、近真值峰与共识寿命等科学统计不在这次压力测试内。
- 可发布的 V3 粗峰可以没有当前帧支持。当前帧无票仍可在窗口历史上求得修正。这类发布单列，报告不得将其解释为当前帧主动纠偏。新增发布和实际输出发生变化也分别统计。
- 关联几何由注入端核验。求解入口仅允许 X 与有序 packet，完整会话内由调度层拆分。R2 的短时签名只授权指定对象和读写方向。会话终态后清理任务授权文件，签发过的单对象 URL 按原始有效期到期，删除任务文件不等于提前撤销每条链接。无账户密钥进入任务。核验回执不含链接。

## 可恢复格式

1. `v01-p0-1228a` 保存受信关联数据，不发给普通求解进程。受信端按 [pressure_host.py](pressure_host.py) 的 plan 函数重建每场盲键。每个通道 14 条，轨次 j 仅在其场景分片内唯一。
2. `v01-front-1228a/front/{场景}/{相机}.npz.zst` 以 0–5 表示相机，6 表示 LiDAR。前八字节为解压后长度。使用 [frontjob.read](frontjob.py) 获得 40 个原语字典，包括点云原行引用及图像线、成员组和边缘。测量索引和盲键仅作私有恢复。
3. `v01-cpu{场景}-1228a/episodes/{j:03d}.parquet` 为每轨 40 行 Arrow 二进制列，外层 Parquet + Zstd。用 [bench.frames](bench.py) 读取。首行 anchor 含受扰姿态、K、运动与时间。每行 source 保存提案源、组、候选排序和固定目标。U 是当前全部精评分旋转。前 k 个是单帧池。local 和 cross 逐格记录格向量 3、代表旋转向量 3、独立源对数、误差、两对帧和对应 ID 共 4 项、保留序号，负序号为未入选。
4. tallies 按历史至当前帧排列。每个观测的 ids 按同一观测内精确 U 首次出现的顺序索引。added 按新出现顺序记录三张表。调用 Ledger.access 依时还原窗口。状态首列 −1 表示视野外，−2 表示过短，非负表示合格目标数，后两列为最佳合格和最近落选目标。统计表按原语、组、固定目标排列，含票数、总代价和 H 六个对称元素。边表依次为新增候选号、源、目标、标志、裁后两端有符号点积、法向角、切向角、重叠、代价。标志按位取 1 合格、2 原语获选、4 组指派获选、8 固定目标，0 为备查落选。
5. states 按输出流保存排名、峰、拒绝原因、更新或保持、精修和发布姿态。V0 直接拟合，无投票峰。每轨 journal 与场末 receipt 为运行统计，check 的 receipt 同时记录全部帧的源状态、六通道票数、独立峰及其支持交并。统计列顺序见 [audit.py](audit.py) 与 [pressure_stats.py](pressure_stats.py)。

## 恢复步骤

在获准的私有计算环境使用项目 R2 读身份和指定分支代码。先核对 [objects.tsv](objects.tsv) 的 SHA-256。仅恢复一条轨次所需的最小计算输入为相应票据、该相机前端和该场 LiDAR 前端。下列函数使用已验字节，不需重新申请原图、评分标签或运行写入任务。

```python
import hashlib
import bench, frontjob
from engine import setup

def verify_episode(blob, scan, image, hashes):
    for buf, sha in zip((blob, scan, image), hashes, strict=True):
        if hashlib.sha256(buf).hexdigest() != sha:
            raise ValueError("digest mismatch")
    setup()
    return bench.replay(blob, frontjob.read(scan), frontjob.read(image), full=True)
```

已配置项目读身份的受信控制端可运行 `python control.py verify v01-cpu0-1228a` 和 `python control.py verify v01-cpu1-1228a` 读取已有验收。相同环境用 `python pressure_stats.py` 复核目录和回执并生成统计，再用 `python render.py` 生成报告和图。需要名为 r2-ocamo 的既有只读配置、OCAMO_ENDPOINT 和 OCAMO_BUCKET，且禁用实例元数据凭证探测。不要用提交命令代替回读。

两个正式场景分片均实际完成。不同进程顺序、父进程重载、后续会话从持久化票据重启已验证。未模拟中途杀进程，现有两场脚本遇同名已占目录会拒绝重投，缺轨按任务键补投的通用控制器还需在大规模运行前完善。本轮无遗留待补轨次。

