from pathlib import Path
import pandas as pd
P=Path(__file__).resolve().parent
def get(name,event=0):
 x=pd.read_csv(P/(name+'.csv'))
 return x[x.event==event].set_index('arm')
arms=['O','C2-Open']+['C%d-A%d'%(i,j) for i in [0,2] for j in range(4)]+['B1','B2','C-N']
a=get('results_overall');t=get('timing_overall')
u=pd.read_csv(P/'strata.csv');far=u[u.eligible].set_index('arm')
def table(rows):return '\n'.join('| '+' | '.join(row)+' |' for row in rows)
main=table([[m,f'{a.stable[m]:.1%}',f'{a.cap[m]:.3f}',f'{far.confirm[m]:.1%}',f'{far.held[m]:.1%}',f'{a.active[m]:.1%}',f'{a.A[m]:.3f}',f'{a.E[m]:.3f}',f'{a.fresh_rate[m]:.2%}',f'{a.move_rate[m]:.2%}'] for m in ['Hold']+arms]).replace('nan%','—')
time=table([[m,f'{t.p50[m]:.2f}',f'{t.p95[m]:.2f}',f'{t.maximum[m]:.2f}',f'{t.over[m]}/{t.frames[m]}',f'{t.rate[m]:.2%}',f'{t.calls[m]:.2f}',f'{t.preparation_ms[m]:.2f}'] for m in arms])
c=get('results_overall',1);x=get('results_overall',2);y=get('results_overall',3)
near=table([[m,f'{c.active[m]:.2%}',f'{c.fresh_rate[m]:.2%}',f'{c.move_rate[m]:.2%}',f'{x.active[m]:.2%}',f'{y.active[m]:.2%}'] for m in arms])
def draw(path,title,labels,columns,maxima):
 svg=['<svg xmlns="http://www.w3.org/2000/svg" width="970" height="562" font-family="Arial,sans-serif" fill="#182f42"><rect width="100%" height="100%" fill="#f7f9fa"/>',f'<text x="24" y="34" font-size="20" font-weight="bold">{title}</text>']
 for j,l in enumerate(labels):svg.append(f'<text x="{141+j*274}" y="72" font-size="15">{l}</text>')
 for i,m in enumerate(arms):
  h=103+34*i
  svg.append(f'<text x="24" y="{h}" font-size="15">{m}</text>')
  for j,b in enumerate(columns):
   q=b[m];z=141+j*274;w=q/maxima[j]*176;color=['#08756a','#355d96','#ad501b'][j]
   svg.append(f'<rect x="{z}" y="{h-13}" width="176" height="14" fill="#e1e6ec"/><rect x="{z}" y="{h-13}" width="{w:.3f}" height="14" fill="{color}"/><text x="{z+185}" y="{h}" font-size="14">{q:.2f}</text>')
 svg.append('<text x="24" y="549" font-size="13">Validation only · 24 tracks · 5 clock repeats · 5 seeds per learned method · O runs to completion</text></svg>')
 (P/path).write_text('\n'.join(svg)+'\n')
draw('stability.svg','Natural starts   /   Recovery and preservation',['Stable % (20 outside)','Active safe % (4 inside)','Fresh % (all 24)'],[a.stable*100,a.active*100,a.fresh_rate*100],[100,100,100])
draw('clock.svg','Natural starts   /   Accuracy and end-to-end time',['Final error (degrees)','P95 (ms)','Over 174.775165 ms (%)'],[a.E,t.p95,t.rate*100],[8,310,100])
report="""# ABC-v1.1 · Validation 原始初值完整结果及受控初值阶段验收

[冻结协议](../PROTOCOL.md) · [配置](../config.json) · [固定工作量](../C_review/REPORT.md) · [验收](audit.json) · [R2 资产索引](INDEX.json)

原始初值的 3,000 个实测事件、120,000 帧次和 24 个 Hold 已全量验收。受控初值已验收 66/936 个配对块。本页限于开发人口，Historical Test 封存。数据截止见 [snapshot](snapshot.json)。全部时钟重复和种子都进入结果，不选择最佳重复，不更改任务顺序。

## 四项事实

1. **恢复**。C2-A2 的动态搜索半径和限步在需恢复的 20 轨上取得 28.0% 最终稳定，五次分别为 5、8、3、5、7 条。相对 C2-A0 提高 19.0 个百分点，截尾时间缩短 3.207 秒。C0 主干也提高 15.0 个百分点。C2-Open 的首次确认率 35%，确认后保持 4%，最终稳定 6%。更大的搜索预算没有稳定地转化为更好结果。
2. **保持**。原始初始合格的 019、020、021、023 同属场景 3。B1/B2 主动无损分别为 48% 和 49%，C2-A1/A2 均为零。B1、B2 各自的 100 个近场轨次中，所有主动无损事件均未改变姿态。两者分别有 1,236、1,245 次新鲜决策，均只有 23 次移动，且这 23 次都造成越界。结果支持谨慎拒绝有益，无法证明主动纠偏可靠。该层只有四条独立轨迹。
3. **学习的增益与代价**。相对 C2-A1 固定限步，B1/B2 的 24 轨平均末误差分别减少 1.097°、1.130°，时间积分平均误差分别减少 0.671°、0.662°。五种子和四个场景中的末误差差值方向一致。最终稳定分别增加 3.6、1.4 个百分点，方向随场景变化，新鲜覆盖减少 4.50、5.23 个百分点。同权重 B2 相对 B1 末误差只减少 0.033°，稳定减少 2.2 个百分点，恢复时间增加 0.258 秒。B2 末误差优势主要不在需恢复层，该层 B1/B2 均约 2.886°。
4. **完整时钟**。没有限时方法实现零占用超限。原始初值下未见限时方法采纳迟到结果，仍有 10 帧先交付后超时返回。原生 O 自然完成，690 次移动中有 409 次晚于统一参照。C-N 共 24,000 帧，22,981 帧迟到、1,019 帧止于前端，没有帧在截止前完成可靠度判定。固定工作量下另有可靠点不足的独立证据，不据此放宽提交或时钟门槛。

## 原始初值主表

最终稳定、截尾秒、首次确认、确认后保持均以 20 条需恢复轨迹为分母，保持要求确认后不再出现越界的新鲜输出。主动无损以 4 条初始合格轨迹为分母。A 是全 24 轨按交付姿态分段常值积分的平均误差，E 是平均末误差，单位为度。覆盖和移动按所有到达帧计算。Hold 没有在线决策。五次重复先在轨内等权，学习方法再对五种子等权。20 轨的 28% 是 28/100 轨次的均值，并非 28 条轨迹。

| 方法 | 最终稳定 | 截尾秒 | 确认 | 确认后保持 | 主动无损 | A | E | 新鲜覆盖 | 移动 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
@M@

![原始初值恢复与保持](stability.svg)

**不稳定性。** C2-A2 在 20 轨中有 11 轨跨时钟重复翻转。006、012 五次全稳，002、003、008、010、011、018、022 五次均未稳定。四个场景分别有 6、6、6、2 条需恢复轨迹，C2-A2 最终稳定率为 23.33%、26.67%、43.33%、0%。相对 C2-A0，去掉任一场景后的场景等权改善为 11.11–21.11 个百分点。B1 相对 C2-A1 的对应范围为 −3.11 至 +7.56 个百分点。原始近场仅一个场景，不做跨场景推断。

[各副本与重复计数](counts.csv) · [逐轨](results_track_original.csv) · [按起点分层](strata.csv) · [场景](by_scene_stratum.csv) · [配对](delta_track_original.csv) · [敏感性](sensitivity_original.csv) · [翻转](clock_variability.csv) · [失败](failures.csv)

## 同机完整时钟

从内存中的 JPEG、点云和标定信息到同步提交。每配对块内同 Worker、固定单线程、方法顺序按登记种子随机化。所有批次报告 Xeon 2.20 GHz，同型号跨批次不代表同一物理机器。这里按同型号全部到达帧合并作描述，逐种子、重复及 Worker 保留分层，分位数由帧直接计算。前端为开始到建树检查结束的累计均值，含提前退出。O 的耗时不按预算截断。超限按返回时钟计，实际输出另核。

| 方法 | P50 ms | P95 ms | 最大 ms | 占用超限 | 超限率 | 平均请求 | 前端 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
@T@

![完整时钟及末误差](clock.svg)

[分种子和重复](timing.csv) · [分 Worker](timing_worker.csv) · [输出与超限](clock_outcomes.csv) · [逐帧原因计数](reason_counts.csv)

## 受控部分仅列已配对分母

重复 0 的零扰动和 0.5° 正 x 各 24 轨，0.5° 负 x 仅 000–017。不得用这两个方向代替完整六方向。当前尚无受控 5° 的正式验收值。零扰动的 B1/B2 均为 79/120 主动无损轨次，但移动率只约 1%。原始近场、零扰动、0.5° 各自独立计分。

| 方法 | 0° 主动无损 | 0° 覆盖 | 0° 移动 | 0.5° +x 主动无损 | 0.5° −x 主动无损 |
|---|---:|---:|---:|---:|---:|
@N@

## 验收与恢复

截至固定快照，登记的 30,768 个事件中 8,772 个已验收，21,996 个待验收，重复和意外事件均为零。Train-inner 已验收 4,032 个；Validation 计时 4,650 个、Hold 90 个。已提交在途的 6 块含 150 个计时实例及 6 个 Hold，尚未计入验收数。83 个历史尝试已回收临时授权，78 个正常结束、1 个旧失败、4 个经对账无运行证据。当前未核销运行中授权，账单未独立读取。无新增付费、训练或 Test。

[逐块验证](verified_blocks.csv)核对原始对象字节、SHA-256、任务键、代码版本、执行批次、输入身份、25 实例顺序、重复和 40 帧时序。独立从旋转重新计算 SO(3) 误差，核对初始姿态、交付、误差积分、确认、保持与最终稳定。原始大表和差集见私有 R2 索引。每个轨迹条件均可由事件表的 task、快照 accepted 对象和块哈希恢复。执行源码版本见 [注册回执](audit.json)，图表和分析不改变执行版本。

[实测批次](throughput.csv)中，11 个受控批次每批 6 块，每块平均 185.35 秒。相邻受控验收间隔均值 1,304.22 秒，包含恢复、上传、关停和接续。剩余 870 块折合约 44.8 小时块内时间，按实测单队列约 52.5 小时日历时间。以 2026-12-20 16:11 上海时间为起点，若吞吐不变预计 12 月 22 日 20:43 完成计时。将已观测周期 P05 和 P95 分别投射到全程，得到约 18:12–23:15 的情景范围。后续方向、硬件和配额可能改变吞吐。该范围不含最终汇总和交付，不是置信区间或关停期限。

复核需要已授权私有 OCaMo 读取环境和本目录上级的注册代码。将上级目录加入 PYTHONPATH，在独立临时工作区按顺序运行 audit.py、rescore.py、analyze.py、render.py。核对 snapshot.json 与 INDEX.json 后读取原对象，无须重放。audit.py 在上级临时目录生成私有批次映射，不将其交付至公开仓库。环境为 NumPy、SciPy 和 pandas。稳定率配对差为候选减参考，统计方向计数对小数点后第十二位以后的舍入残差归零，不改变任何事件判定。最终验收仍待受控矩阵、正式汇总与资源释放。
"""
(P/'REPORT.md').write_text(report.replace('@M@',main).replace('@T@',time).replace('@N@',near))
