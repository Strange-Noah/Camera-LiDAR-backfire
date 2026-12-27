"""Render the engineering report and the view coverage graphic from pressure.json."""
import json
from pathlib import Path
from prepare_v import CAM
def main():
    d=Path(__file__).parent
    z=json.loads((d/'pressure.json').read_text())
    a,b=z['scenes'];both=[a,b]
    names=['前','右前','左前','后','左后','右后']
    def num(k):return sum(x[k] for x in both)
    def aux(k):return sum(x['audit'][k] for x in both)
    def vol(k):return sum(x['volume'][k] for x in both)
    def pct(x,n=6720):return f'{x/n:.2%}'
    seconds=z['front_seconds']+num('wall')+z['verify_seconds']
    shadow=['V0','V1','V1G','V2','V3','NN-fixed','V3-current-pool']
    rows='';cams='';env=z['version'];history=num('V3_publish_history_only')
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="522" viewBox="0 0 1000 522" role="img" aria-label="New estimates in each camera stream">',
        '<rect width="1000" height="522" fill="#f7f9fc"/><g font-family="Arial, sans-serif" fill="#142d44">',
        '<text x="30" y="42" font-size="25" font-weight="bold">Accepted estimates by camera</text>',
        '<text x="30" y="69" font-size="16">Two fit scenes · 560 opportunities per camera per scene · Counts, without ground truth</text>']
    for idx,x in enumerate(both):
        left=150+idx*425
        svg.append(f'<text x="{left}" y="114" font-size="17" font-weight="bold">Scene {idx+1}</text>')
        for j,key in enumerate(CAM):
            y=140+52*j
            if not idx:svg.append(f'<text x="30" y="{y+17}" font-size="15">{key[4:].replace("_"," ").title()}</text>')
            for k,color in [('V2','#9b4c17'),('V3','#007675')]:
                t=y+(18 if k=='V3' else 0);n=x['camera'][key][k+'_new'];w=1.31*n
                svg.append(f'<rect x="{left}" y="{t}" width="328" height="12" fill="#e6ebf1"/><rect x="{left}" y="{t}" width="{w}" height="12" fill="{color}"/><text x="{left+335}" y="{t+11}" font-size="14">{n}</text>')
    svg.append('<rect x="150" y="477" width="18" height="12" fill="#9b4c17"/><text x="176" y="489" font-size="16">V2 · single frame</text><rect x="385" y="477" width="18" height="12" fill="#007675"/><text x="411" y="489" font-size="16">V3 · up to five frames</text></g></svg>')
    (d/'coverage.svg').write_text('\n'.join(svg)+'\n')
    for k in shadow:
        i,j=(r['reasons'].get(k+'.ok',0) for r in both)
        rows+=f'| {k} | {i} | {j} | {i+j} | {pct(i+j)} |\n'
    for key,n in zip(CAM,names):
        q,r=(v['camera'][key] for v in both)
        cams+=f"| {n} | {q['V2_new']} / {r['V2_new']} | {q['V3_new']} / {r['V3_new']} | {q['V3_publish_history_only']} / {r['V3_publish_history_only']} | {q['active_sources']['mean']:.2f} / {r['active_sources']['mean']:.2f} | {q['image_lines']['median']} / {r['image_lines']['median']} |\n"
    perf=''
    for title,y in [('整场计票会话秒',lambda r:r['wall']),('其中独立倒序读取秒',lambda r:r['reverse_read']),('轨次秒中位数',lambda r:r['trajectory_seconds']['median']),('轨次秒 P90',lambda r:r['trajectory_seconds']['p90']),('帧内计算毫秒中位数',lambda r:r['all_ms']['median']),('帧内计算毫秒 P90',lambda r:r['all_ms']['p90']),('写入与首次读回的进程累计秒',lambda r:r['stage_s']['write']+r['stage_s']['read']),('计票循环的进程累计秒',lambda r:r['stage_s']['compute']),('会话峰值内存 MiB',lambda r:r['peak_memory']/2**20),('票据 MiB',lambda r:r['bytes']/2**20)]:
        perf+=f'| {title} | {y(a):.2f} | {y(b):.2f} |\n'
    p=z['spec_to_last_heartbeat_seconds']
    s=p['v01-p0-1228a']
    scenario=[x['raw_wall']+x['wall']+z['verify_seconds']/2 for x in both]
    txt=f"""# OExCa V0.1 · 真实 nuScenes 的 CPU 压测

2026-12-28 · P0 和 P1 已验收 · 工程压力测试 · 未运行 P2、Inner、Validation 或 Test

**私有 Kaggle CPU 通过两场压测。六路单帧发布集中在右后相机，正式实验应保留全程未移动轨次。** 本报告检查能否运行和重算。没有解封真实误差、估计恢复率或利用测试表现修改规则。

## 覆盖与实验边界

从既有 ABC Train-fit 12 场按冻结顺序取两个不同采集日志的完整场景。每场 40 个有序时刻，每时刻 1 个五列单扫和 6 张原分辨率图。跨相机独立估计。原始初值与零扰动各一次，0.5° 与 5° 分别覆盖三轴正负。无平移注入，固定光心，按相机时戳做自车补偿。共 480 图、80 扫、168 条整轨、6,720 帧次、33,600 主状态、13,440 影子状态。没有丢帧、计时截断或仅挑出可解样本。输入属于开发子集，两个场景不能推断总体精度。

[设计原稿](PROTOCOL.md) 和 [起始参数](config.json) 保留立项时状态。执行依据为本次限定压测指令和下述版本。原始图像、点云、实际外参、候选与完整票据限私有云。注入端构造盲化初值，求解器只读初值和前端几何，不接收参考外参、扰动名称及真值评分。单会话负责调度多个盲化事件。不同轨次共用同一进程池，没有为每个初值单建安全沙箱。

## 哪些帧有解可发

发布表示算法通过内部判据，可能仍给出单位旋转或与上帧相同的解。保持沿用上一已发布姿态。两者均须留在未来的全轨误差分母内。每场分母 3,360。

| 输出流 | 场景一 | 场景二 | 合计 | 发布占比 |
|---|---:|---:|---:|---:|
{rows}
![按视角独立记录单帧与五帧发布数](coverage.svg)

下表每格依次列场景一和场景二。每个视角每场分母 560。源线数为锚点几何初筛后、逐候选裁剪前的原语均值，不能当作真实可见比例。图像线为 L 和 H 去重前数量中位数。

| 相机 | V2 发布 | V3 发布 | V3 发布中粗峰仅历史帧有票 | 源线均值 | 图像线中位数 |
|---|---:|---:|---:|---:|---:|
{cams}
按整轨统计，V2 至少一次发布的轨次有 {sum(x['tracks']['V2_any'] for x in both)}/168。V3 至少一次发布的轨次有 {sum(x['tracks']['V3_any'] for x in both)}/168，发生过实际姿态变化的轨次有 {sum(x['tracks']['V3_changed'] for x in both)}/168。两场分别有 {a['tracks']['V3_changed']} 和 {b['tracks']['V3_changed']} 条轨次发生移动。该分母含零扰动，不能把全程未移动一律判为失败。

只看已知注入条件，5° 层 V3 在 {sum(x['initial']['5']['tracks']['V3_changed'] for x in both)}/72 条轨次上发生移动，0.5° 层为 {sum(x['initial']['0.5']['tracks']['V3_changed'] for x in both)}/72，零扰动层为 {sum(x['initial']['zero']['tracks']['V3_changed'] for x in both)}/12。5° 初值下，未移动轨次不可能达到末五帧均 ≤1° 的目标。这只给出必要条件，移动本身不能证明恢复，零扰动下移动也不能证明越过破坏阈值。

V3 的 {num('V3_new')} 个可发布帧次中，{history} 次首选粗峰没有当前帧支持，{num('V3_new')-history} 次含当前帧支持。按实际输出变化计有 {aux('V3_moved')} 次移动。V2 相对 V1G 改变粗峰第一名 {aux('V2_reranked')} 次。V3 相对仅用当前候选、仍在窗口内评分的影子组改变粗峰第一名 {aux('V3_changed_leader')} 次。两个比较都没有指示改变的方向是否正确。

右后以外，V2 没有发布。V3 扩大了有解的视角，左前在两场仍为零。图像线段丰富与雷达源线充足并不总是同时出现。建议保留完整六路和所有 HOLD，先将 V3 与 V2 的实际纠偏、历史支持和近场破坏放在同一张表里，再判断要不要改前端。不要用本轮两个场景选择阈值。

## 性能与外推

| 度量 | 场景一 | 场景二 |
|---|---:|---:|
{perf}
共享前端会话 {z['front_seconds']:.1f} 秒，包含私有 R2 感测成员读取、解码、特征、分组、压缩与读回。两场各自计票、存档和本会话校验 {a['wall']:.1f} 和 {b['wall']:.1f} 秒。另起会话全量重放 {z['verify_seconds']:.1f} 秒。三类工作时长合计 **{seconds/60:.2f} 分钟**。进程累计量不能当墙钟相加。帧内只计提案、候选评分、匹配、计票、精修和内层编码，未计前端、构造视角、Parquet、上传和独立复核。实时部署需在目标平台另测。

五次任务从各自 R2 规格写入到最后心跳的区间合计约 {sum(p.values())/60:.2f} 分钟，其中元数据准备约 {s:.0f} 秒。区间包含部分排队、启动和网络，不能精确拆分冷启动和队列，也不包含会话之间的人工开发与间隔。首尾磁盘余量和 cgroup 内存高水位已记录，没有独立采集临时磁盘高水位。

按会话串行处理、两场前端和核验实际开销分摊，18 场按均值约 **{9*seconds/60:.1f} 分钟**，其余 16 场约 {8*seconds/60:.1f} 分钟。按两场各自速度推至 18 场为 {min(scenario)*18/60:.1f}–{max(scenario)*18/60:.1f} 分钟。范围只是场景情形，未计限流、准备更多输入、阶段间冻结、科学评分及控制器等待。只有冻结当前配置才可复用两场。其余 16 场输入尚未逐件核验。

当前全部测量产物与运行记录 {z['archived_bytes']/2**20:.1f} MiB，线性推算 18 场 {9*z['archived_bytes']/2**30:.2f} GiB。无新增付费算力，未申请 GPU 或 RunPod。R2 已有账户的存储及请求未单独核账。建议保留逐轨恢复粒度，合并同相机传输并限制并发，优先消除小对象往返。

## 回放与自查

- 初值坐标链对旧档的两场最大绝对差约 1.6×10⁻¹² 和 1.2×10⁻¹²。12 个正负轴初值、64 组双法向解与 SVD、固定光心、雅可比、空证据、退化平面、重复组、等高峰、首帧和 HOLD 均有测试。5 种损坏样本全部被拒。另以 SciPy 分配及独立 NumPy 检测检查 16,384 个密集配对，6,267 条过门槛，974 条进入分组指派。
- 记录 {vol('rotations'):,} 个逐帧窗口候选、{vol('observation_hypotheses'):,} 次候选与观测配对。只在同一路同一轨同一观测且旋转矩阵 float64 逐字相等时复用。实际独立评分 {vol('unique_evaluated'):,} 次，节省 {pct(vol('observation_hypotheses')-vol('unique_evaluated'),vol('observation_hypotheses'))}。展开后 {vol('admissible'):,} 条合格票和 {aux('retained_rejects'):,} 条备查落选记录含重复窗口引用。
- 写入后逐轨 GET，三进程复唱全部流。父进程倒序逐件重新读取、逐件核对 SHA-256，每场每相机各取一条做单进程直接复核。新私有 CPU 会话再以倒序整批取回 168 件票据，重算每一候选与观测的支持、目标、匹配信息矩阵和保留残差。独立统计每项候选目标计数、冲突与分组成员。{num('states'):,} 条状态逐字节相同，角差为零。{num('losers')} 条轨次另取一个至少三票的真实独立落选峰，核对保存票与原语重算的精修返回值。
- 以上复算使用同一几何实现，能检出漏票、缓存错误和非确定性。它不能排除实现共同偏差。未恢复真值关联，没有科学有效性结论。

## 存储和恢复

[机器可读统计](pressure.json) 包括每场、视角、初值层的中位数和 P90，含头四帧与末五帧。[清单](objects.tsv) 逐件给出 {z['objects']} 个已核验对象的相对键、字节数和 SHA-256。在有项目读权限的云端，从 `s3://ocamo-research/projects/ocamo/geometric-voting/V0.1/pressure/` 连接清单中的分片名和对象名。完整结果不存放在 Git 或个人设备。恢复和实施细节见 [执行说明](IMPLEMENTATION.md)。
"""
    (d/'README.md').write_text(txt)
if __name__=='__main__':main()
