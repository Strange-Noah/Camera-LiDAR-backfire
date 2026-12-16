# LS-v1.1 · 阶段回收与复核

本次回收档案已独立读取并校验 27 个成员。仅适用于对应 Train 内部研究及既有 Validation 复核。控制器的工作结束与科学晋级单独记录。研究结论见 [阶段报告](REPORT.md)。

| OCaMo 私有 R2 对象 | 长度（字节） | SHA-256 |
|---|---:|---|
| `s3://ocamo-research/projects/ocamo/sparse-geometric-response/SGR_LS11_RESULTS_REVIEW_d452acf20305.json` | 1057877 | `d452acf203057f61d066d033944040304409f923c1df0a688393cf09bd3c16fa` |
| `s3://ocamo-research/projects/ocamo/sparse-geometric-response/SGR_LS11_CONTINUATION_7e357281ee79.json` | 153511 | `7e357281ee792a01a9200fd10bccd2f41f842e0aabf655cbcfc2ae7c6c0e0661` |

第一项是本次内容档案，第二项是当时的控制器快照。正式接续记录额外关联本次 Git 提交及远端逐件回读哈希。不要将旧快照直接交给提交器。

## 恢复

在已授权的私有计算环境用现有只读 R2 客户端调用 [restore.py](restore.py)。指定新目录。默认仅恢复审阅包。只有需要从原始结果重新核对时才在调用中指定 raw=True。该选项只取回本次 286 个结果对象及回执，不执行实验，不取原始数据集。禁止向公共环境复制私有回执。

```python
from restore import recover
review_ref = {'key': 'projects/ocamo/sparse-geometric-response/SGR_LS11_RESULTS_REVIEW_d452acf20305.json', 'bytes': 1057877, 'sha256': 'd452acf203057f61d066d033944040304409f923c1df0a688393cf09bd3c16fa'}
recover(client, review_ref, 'ls-review', raw=True)
```

```sh
python3 ls-review/end/accept.py ls-review ls-review/end
python3 ls-review/end/figures.py
```

接收程序需 Python 3.10 或以上，制图另需 Matplotlib。SVG 字形与布局可能随本地字体和版本变化。数值核验以 CSV 和归档哈希为准。[批次表](sessions.csv) 中 sha 是提交入口的 SHA-256。按 work 中的批次别名定位 entry，读取后用 sources 还原该批实际源码。status.objects 给出每件压缩结果的键、字节数和 SHA-256。失败批次不计作新的人口。早期版本、数值异常处理及补交记录保留。worker 目录是后期源码快照，不能覆盖逐批身份。私有归档内保留早期版本、全部优化明细和验收输出。

[按起点回放](holdout_rows.csv) 的每一行对应一个轨迹、起点、模型、映射组合，同一物理轨迹内的扰动重复不可视作独立场景。负一代表归档的原始初值。空白值为不适用或未取得见证。单独的 holdout.csv 按组报告。恢复时间以秒计，旋转误差以度计。历史数据、计分与决策分歧见[先行审查](../code_audit.md)。
