# PF-v1.0 · 在云端恢复

## 资产与代码

以 artifacts.json 指明的版本前缀作为只读根。每个文件的字节数与 SHA-256 都在表中。wheel-27a/wheels.json 给出分包、单个 wheel 的哈希和依赖解析状态。[公开 wheel 目录](wheel-index.json) 提供相同明细。挂载须使用已获准的私有云端通道，勿将凭据或签名链接提交到 GitHub。原有归档和模型均保留，不要把临时输出写回输入目录。

- collect.py 收取上游资产。对已归档对象只读验证。原 KNN wheel 的 404 记录保留在原回执内。
- collect_environment.py 收取独立 CPython 和依赖。原始约束只用于复盘首次解析，重复实验直接用已验 wheel，避免新版本变化。
- collect_toolkit.py 收取并比对 NVIDIA 的 redistrib 校验值。归档提供 11.8 的 NVCC、CUDART、CCCL 组件，基础系统、驱动和兼容的主机 C++ 编译器由 GPU 镜像提供。
- inspect_assets.py 核对扰动、源码、配置和张量。只在通过字节校验的私有临时副本上运行。cpu_restore.py 在独立会话中读取 Python 和所有 wheel 分包做恢复检查，含重新打包 KNN 的实现。收取脚本由私有控制器在内存中向 GRANTS 注入输出文件名到限时单对象 PUT 与 GET 的映射，SOURCES 为只读输入。仓库没有访问权。
- KNN 的退路来自[保留原历史的仓库](https://github.com/unique1i/knn_cuda/tree/619617b51ce2df785e276164cd8cac0234eb8e8c)。重打包保留 knn_cuda/__init__.py 与两份 C++、CUDA 源文件，使用本地版本标记 0.2+pf619617b。原安装程序在 import 时检测 CUDA 并触发 JIT。离线安装这一包不会预先编译，也无法证明它和失效的原 wheel 二进制等价。

## 恢复顺序

下述路径均指向一次性云端工作区。prepare_offline.py 需要支持 tarfile 数据过滤器的 Python 3.12+。它只展开已验资产，不还原或读入业务样本。下列为后续 GPU 复现建议。独立 CPU 会话验证的具体范围见 STATUS.md。

```bash
python3 prepare_offline.py "$R2_MOUNT" "$NEW_WORK"
export TORCH_HOME="$NEW_WORK/torch"
export PATH="$NEW_WORK/runtime/python/bin:$PATH"
python3 -m pip install --no-index --find-links "$NEW_WORK/wheels" --no-compile -r requirements-target.txt 'knn-cuda==0.2+pf619617b'
python3 -m pip check
```

在全新兼容 CUDA 11.8 开发环境中设置 CUDA_HOME、PATH、TORCH_CUDA_ARCH_LIST。若使用归档编译组件，先把三个不同子目录的 bin、include、lib 和 nvvm 组合到同一临时工具链根目录，验证 nvcc 与主机编译器兼容。运行时需 GPU 驱动。编译器未通过检查前，不把 Python 包安装视为 GPU 可运行。

```bash
python3 -m pip install --no-index --no-build-isolation --no-deps "$NEW_WORK/pointnet2/pointnet2_ops_lib"
cd "$NEW_WORK/ProjFusion"
(cd models/tools/csrc && python3 setup.py build_ext --inplace)
(cd models/pointgpt/chamfer_dist && python3 -m pip install --no-index --no-build-isolation --no-deps .)
python3 -c 'import chamfer, knn_cuda, pointnet2_ops, yaml_include'
```

保留 original.yml 原件。在配置副本中把 ViT 的 cache_dir 指向 TORCH_HOME/hub，把 path.pretrain 指向工程内 pretrained/model_nusc_r10_t0.5.pth，保持 PointGPT 原预加载文件和模型结构，确认所有使用的 dataroot、base_dir、点云配置与输入版本。作者命令要从工程根目录执行。先按 test.py 的构造顺序完成惰性初始化，并逐项核验 model.state_dict 与 checkpoint['model'] 的键和形状。保存差异，禁止静默覆盖点云编码器。只有具备相应数据和执行授权时，才运行 GPU 前向与后续评测。

## 数据隔离

官方表格复现使用 nuScenes v1.0-test。必须用授权的 test 元数据、地图以及 CAM_FRONT 和 LIDAR_TOP 原始观测。数据缺失时不能将 ABC 的样本改名或把同编号扰动直接套到不同场景。独立迁移可使用已授权的 ABC 开发资产，另行实现消息适配。先校验逐帧原生输入，区分训练样本交集与未映射样本，严禁访问项目 Historical Test。
