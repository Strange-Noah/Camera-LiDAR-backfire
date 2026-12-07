# Phase IV · 资源与部署

Kaggle 官方控制面已核验 15 个相关私有 Notebook 均为终态。临时授权 Dataset 列表为空。仅使用既有免费 CPU 资源，新增付费计算 USD 0。测量项覆盖数随回执版本变化，记录到的 Worker-hours 是各轨迹 wall time 之和，未记录时段不计入该测量值。

| 模块 | 轨迹 | 科研计算 P50 / P95 | 恢复 P50 / P95 | 有记录 Worker-hours | 模块存储 GB |
| --- | --- | --- | --- | --- | --- |
| I | 108 | 148.9 / 203.0 s（108） | 36.8 / 64.5 s（108） | 6.30 h（93） | 12.065 |
| II | 108 | 1197.6 / 1345.9 s（108） | 82.7 / 108.7 s（108） | 37.05 h（103） | 0.196 |
| III | 108 | 187.7 / 252.9 s（108） | 56.7 / 92.3 s（108） | 7.49 h（107） | 3.488 |

正式 R2 子树有 11,692 件对象。按当前 Standard 对象量保持 30 日的公开不扣免费额度存储估算为 USD 0.240。实际账户账单、请求费用及其他项目使用额度未通过当前 S3 权限核验。所有估计均与实付账单区分。价格依据 [Cloudflare R2 公开价格](https://developers.cloudflare.com/r2/pricing/)。

独立关停与费用证据 `s3://ocamo-research/projects/ocamo/phase-iv/formal/91c368e622ba63c91d0047201b3e3aa9f84b2003389f8f8377721ce022ba2bbf/closure-v1/FINAL_BILLING_READBACK_73b29193919d.json`，SHA-256 `73b29193919d1bd808b5be99015b8f219f4295b18e4d8bbc9493efb2f61406dc`。
