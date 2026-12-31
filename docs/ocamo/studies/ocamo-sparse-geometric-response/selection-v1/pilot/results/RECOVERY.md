# 复核与恢复

## 公开复算

使用 [试跑提交](https://github.com/Strange-Noah/Camera-LiDAR-backfire/commit/b3126edd098b2f630b97996c5c0d97db8a320096)、[逐件源码身份](source-manifest.json)及本目录的 [实测数据](timing.json)。`python forecast.py` 和 `python figure.py` 只需要标准库，分别重建预算和图。scale.json 是固定提交原件。本次控制端另外从 ABC-v1.1 注册表的配置按原 scale.py 复算过计数。

公开内容仅含技术汇总、按试跑顺序编号的逐帧开销、可见点数、历史可用性、校验结论、环境和内容哈希。原始传感器、内参、轨迹真实标识、候选排名、求解输出、私有日志、平台资源标识与账户信息不进入公开报告。输入清单按逻辑名和内容摘要标记，来源区间保留在已有受控注册表。本次授权没有改变访问许可。

## 受控复核

R2 实验入口为 `s3://ocamo-research/projects/ocamo/sparse-geometric-response/selection-v1/pilot/sgr-v1-72-b3126ed-01/`。版本为目录内 spec.json 的内容 SHA-256。原始对象、独立回读和释放回执详见 [registry.json](registry.json)。[recover.py](recover.py) 可在已有 `r2-ocamo`、`OCAMO_ENDPOINT` 和 boto3 的控制端执行。按原目录结构取本目录及 ops 子目录，在隔离临时目录中运行以下命令。

```bash
umask 077
python3 recover.py
```

该程序只读取本次前缀。逐件验证长度和 SHA-256，检查 R2 源包与原 Git blob，恢复合成与真实结果，执行固定版本的 readback.py，核对输出摘要、六帧覆盖、历史因果性、求解计数、1B 配对和数值残差。随后从原始证据重算时间统计和情景预算，并与已发布文件比对。无需重新租用实例或读取新的传感器数据。真实输入身份可由 ABC-v1.1/REGISTRATION_6ea8cb8933a1.json 和固定版本 inputs.py 在获准的云端单独复核。

## 控制与资源记录

- [控制程序](ops/driver.py)与[独立回收程序](ops/guard.py)记录本轮实际代码。原配置仅提取所需环境变量。临时私有目录中的 src 由 [source-manifest.json](source-manifest.json) 确定，original.py 拷在 check_design.py 同级。控制端通过 [control.py](ops/control.py) 校验已有注册与 13 个输入区间，生成输入摘要，禁止重用非空前缀。远端代码、工作节点程序和监测器在授权前编译和打包校验。
- 首次回收进程未能导入 boto3，未提交任何实例请求。修正为按需创建 R2 客户端。只为本次任务开启一次性的独立控制端进程，RunAtLoad 开启、KeepAlive 关闭。收到针对本次 UTC 租期的确认后才允许提交。独立路径按名称、唯一 ID、CPU 类型、创建时间和 stopAt 识别实例，并拒绝带挂载卷的目标。超时回收由控制端进程负责，依赖原控制机可用。容器另有自动退出销毁、禁重启和供应商 stopAt，不将 stopAt 单独视作终止证明。
- [引导](ops/boot.py)按摘要恢复单次包，工作进程只有本次指定输入的限时 GET 和本次结果的逐对象传输能力。结果对象写入时禁止覆盖，进度 state.json 单独更新。时间原点 t0 后 1,320 秒结束真实算例，1,460 秒为容器外层超时，1,490 秒为 stopAt，1,492 秒进入控制端强制回收，1,800 秒为总上限。Worker 从 R2 响应时钟测得差值约 0.058 秒，HTTP Date 精度为秒。账号凭证、签名 URL 和授权包未入归档。
- [Worker](ops/worker.py)独立完成安装、合成、故障测试、唯一一次真实运行及回传。CPU 亲和性在启动科学程序前固定。运行环境见 [environment.txt](environment.txt)，容器标签为 python:3.12-bookworm，未单独留存镜像层摘要。真实入口的附加计时由 [sitecustomize.py](ops/sitecustomize.py) 完成。原始参数及物理计算保持固定。
- [reduce.py](ops/reduce.py)保留独立归约过程。[check_release.py](ops/check_release.py)只针对本次实例核对名称、ID、账单和授权对象。本次工作节点已自退出，控制端再次核实终态，临时启动配置与回收进程均已清除。没有常驻的补跑任务。历史实例及其他调度不在本次控制范围。
