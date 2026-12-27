# PF-v1.0 · 来源核查记录

状态为 SOURCE_REVIEW。来源登记不等同于下载回执。仅完成上游静态核对，不据此声称已加载权重或复现精度。

检测了上游 30236d6b3cc339d2515a04357555633a231ae650 的完整 Git 树。981 个文件中，三个 JPG 均为论文说明图片。未发现 PCD.BIN 或 PTH。nuScenes GT 目录包含 150 项，测试扰动与传感器观测是不同资产。开发集使用既有轨迹，复现作者数值需另验 nuScenes 官方 test 的传感器和元数据。

在获准的云端执行器中调用 collect.py，运行环境通过内存注入 GRANTS，按 sources.json 中的每一个输出文件名及 assets.json 对应单对象、短时、私有 PUT/GET。不要记录或发布授权链接。该入口仅收取直接来源。独立执行器下载已验对象，按回执再次核对 SHA-256，再运行 inspect_assets.py。外部依赖与原始数据按独立清单核验。

R2 登记清单已回读，位置为 `s3://ocamo-research/projects/ocamo/projfusion/PF-transfer-v1/registration/SOURCES_33a8f932610b2221.json`，共 1779 字节，SHA-256 为 `33a8f932610b22217f651730fcea9fb5ad6591ef80b027bd7c824720f9119c8d`。仅为来源表。
