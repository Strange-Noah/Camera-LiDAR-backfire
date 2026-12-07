"""Write Phase IV final scientific reports and a content-verified R2 closure index."""
from datetime import datetime, timezone
from pathlib import Path
import json
import sys

from botocore.exceptions import ClientError
import module_ii_final_reduce as r

work = Path(__file__).parent
root = f'projects/ocamo/phase-iv/formal/{r.freeze_hash}/closure-v1'

def ref(name):
    return json.loads((work/name).read_bytes())

def checked_bytes(item):
    with r.client.get_object(Bucket=r.bucket,Key=item['key'])['Body'] as stream:
        raw=stream.read()
    assert r.sha256(raw).hexdigest()==item['sha256']
    assert 'bytes' not in item or len(raw)==item['bytes']
    return raw

def save(name, value):
    if isinstance(value,str):
        raw=value.encode()
        media='text/markdown; charset=utf-8'
    else:
        raw=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
        media='application/json'
    digest=r.sha256(raw).hexdigest()
    stem,kind=name.rsplit('.',1)
    key=f'{root}/{stem}_{digest[:12]}.{kind}'
    try:
        r.client.put_object(Bucket=r.bucket,Key=key,Body=raw,IfNoneMatch='*',ContentType=media)
    except ClientError as error:
        if error.response['Error']['Code'] not in ('PreconditionFailed','412'):
            raise
    result={'key':key,'sha256':digest,'bytes':len(raw)}
    assert checked_bytes(result)==raw
    return result

def uri(item):
    return 's3://'+r.bucket+'/'+item['key']

def pct(x):
    return '缺失' if x is None else f'{100*x:.2f}%'

def number(x):
    return '缺失' if x is None else f'{x:.4g}'

def avg(record,field):
    return record.get(field,{}).get('mean')

def table(rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)

def transferable_witnesses(iii):
    transfers=[]
    for track in iii['per_track']:
        for frame, configurations in track['ceilings'].items():
            free=configurations['Free']['geometry']['0.5']
            if free['status']!='UNRESOLVED':
                continue
            representative=configurations['Xnew:approximate:8']
            while 'equivalent_constraints_to' in representative:
                representative=configurations[representative['equivalent_constraints_to']]
            constrained=representative['geometry']['0.5']
            if constrained['status']=='FEASIBLE':
                assert constrained['lower']>0 and constrained['near_candidate']==free['near_candidate']
                exact_alias=configurations['Xnew:exact'].get('equivalent_constraints_to')=='Free'
                transfers.append({'trajectory':track['trajectory'],'frame':int(frame),
                                  'witness':'Xnew:approximate:8','weight_array':constrained['weight_array'],
                                  'positive_lower_bound':constrained['lower'],'also_certifies_xnew_exact':exact_alias,
                                  'verified_archive':track['members'][f'III-ceiling-{int(frame):02}']})
    return transfers

def descriptor_report(iii, source):
    stats=iii['statistics']
    local=stats['local_certificates']
    geom=stats['finite_bank_certificates']
    ext=stats['independent_extension']
    response=stats['response_prediction']
    rows=[('权重约束','半径','可行','已排除','未决','下界均值','上界均值','保留 hard minimum'),
          ('---',)*8]
    for key, cell in geom.items():
        condition,ep=key.rsplit('/',1)
        rows.append((condition,ep,*[pct(avg(cell,k)) for k in ('FEASIBLE','RULED_OUT','UNRESOLVED')],
                     *[number(avg(cell,k)) for k in ('lower','upper','held_out_hard_min')]))
    local_rows=[('条件','LP 下界','LP 上界','QP 下界','QP 上界','QP gap','M 保留最弱响应','R 保留最弱响应','与 Free 完全等价'),
                ('---',)*9]
    for name,cell in local.items():
        local_rows.append((name,*[number(avg(cell,k)) for k in ('lp_lower','lp_upper','qp_lower','qp_upper','qp_gap',
                            'held_out_M','held_out_R')],pct(avg(cell,'equivalent_to_free'))))
    distances=[('描述子/近邻/分层','覆盖','归一化 RMSE','奇响应 RMSE','偶响应 RMSE','符号正确率','有符号冲突率','近邻半径中位数'),
               ('---',)*8]
    for name,cell in response.items():
        distances.append((name,pct(avg(cell,'coverage')),
                          *[number(avg(cell,k)) for k in ('normalized_rmse','odd_rmse','even_rmse')],
                          pct(avg(cell,'sign_accuracy')),pct(avg(cell,'signed_conflict_rate')),
                          number(avg(cell,'neighbor_radius_p50'))))
    exact={k:round(iii['banks']*avg(local[k+':exact'],'equivalent_to_free')) for k in ('X0','Xphysics','Xnew')}
    ext_rows=[('条件/半径/库','远井反转','原正见证失效','原正见证保留','扩展见证裕量均值','最差并列 SO(3) 均值'),
              ('---',)*6]
    for name,cell in ext.items():
        ext_rows.append((name,*[pct(avg(cell,k)) for k in ('near_to_far','positive_witness_failed','positive_witness_retained')],
                         number(avg(cell,'witness_margin')),number(avg(cell,'worst_tied_so3_deg'))))
    evaluations=sum(frame['physical_new_evaluations'] for track in iii['per_track'] for frame in track['extensions'].values())
    free=geom['Free/0.5']
    xnew=geom['Xnew:approximate:8/0.5']
    transfers=transferable_witnesses(iii)
    transfer_note=' '.join(
        f"轨迹 {t['trajectory']:03}、帧 {t['frame']:02} 的 Free 直接求解达到时限。"
        f"同库 Xnew 近似深度 8 的见证 {t['weight_array']} 下界为 {t['positive_lower_bound']:.3f}。"
        "约束可行域包含关系允许同一见证验证 Free。该帧 Xnew exact 与 Free 分区相同，也可复用该见证。"
        for t in transfers if t['also_certifies_xnew_exact'])
    return f'''# OCaMo Phase IV · 描述子与权重空间上限

108 条轨迹、18 个场景、4,320 帧的真实响应分层及 540 个有限候选库均已独立验收。每库比较自由权重、三个描述子的严格分组及每种四级近似分组，保留上下界、未决证书、QP 间隙和独立扩展复核。有限库外存在未知候选。下界来自已计算见证，上界来自放松后的约束，未决比例保留在分母中。

0.5° 自由权重的可行比例为 {pct(avg(free,'FEASIBLE'))}，未决比例为 {pct(avg(free,'UNRESOLVED'))}。Xnew 近似深度 8 的对应比例为 {pct(avg(xnew,'FEASIBLE'))} 和 {pct(avg(xnew,'UNRESOLVED'))}。独立候选库新增物理求值 {evaluations:,} 组帧内候选，覆盖 540 个库。

{transfer_note}

## 有限候选库证书

{table(rows)}

## 局部优化与保留响应

{table(local_rows)}

## 描述子信息

诊断采用跨场景 Train 近邻，按各 Test 轨迹报告总体、响应最高 10%、响应最高 1% 三层，再进行场景配对统计。覆盖率、逐轨迹指标及空间距离均在原始统计中保留。分层结果的平均值以轨迹为单位。近邻诊断给出经验响应可预测性证据。

{table(distances)}

对全帧标准化 float32 输入，严格分组与自由权重约束分区完全一致的有限库数为 X0 {exact['X0']}/540、Xphysics {exact['Xphysics']}/540、Xnew {exact['Xnew']}/540。等价意味着这些已检查帧每个特征各自成组。几何和局部结果保留实际复用链。正式回执没有逐碰撞组的响应差值及完整跨帧输入集合等价证书。有限样本和近似分组不足以证明模型全部输入上的通用信息论硬上限。

## 独立扩展验证

下表的原正见证保留及失效比例以对应条件下全部 540 个库为分母。自身扩展和公共扩展分开统计。

{table(ext_rows)}

## 原始数据

`{uri(source)}`  
SHA-256 `{source['sha256']}`。其中包含逐轨迹、逐帧证书成员的哈希、全部场景配对、区间和 R2 权重见证入口。
'''

def attribution(i,ii,iii,refs):
    geom=iii['statistics']['finite_bank_certificates']
    rstats=iii['statistics']['response_prediction']
    n2=i['per_method']['N2']
    oracle=i['per_method']['Numerical Oracle']
    pair=i['paired_by_reference']['Conditional v1']['N2']['final_so3']
    counts={arm:sum(v['classification']['S3'] for k,v in ii['offline']['matched'].items()
                    if k.endswith('/0.5/'+arm)) for arm in ('Q','T')}
    free=pct(avg(geom['Free/0.5'],'FEASIBLE'))
    exact=pct(avg(geom['Xnew:exact/0.5'],'FEASIBLE'))
    depth=pct(avg(geom['Xnew:approximate:8/0.5'],'FEASIBLE'))
    transfers=transferable_witnesses(iii)
    after_free=round(540*avg(geom['Free/0.5'],'FEASIBLE'))+len(transfers)
    after_exact=round(540*avg(geom['Xnew:exact/0.5'],'FEASIBLE'))+sum(t['also_certifies_xnew_exact'] for t in transfers)
    rmse=[number(avg(rstats[f'{name}/8/top_01'],'normalized_rmse')) for name in ('X0','Xphysics','Xnew')]
    links='\n'.join(f"- {name} `{uri(value)}`，SHA-256 `{value['sha256']}`。" for name,value in refs.items())
    lo,hi=pair['ci95']
    return f'''# OCaMo Phase IV · Final Ceiling Attribution

## 学习权重与实际标定

N2 的共享有限库 0.5° 成功为 {n2['fixed_bank']['success_0p5']}/540，Numerical Oracle 为 {oracle['fixed_bank']['success_0p5']}/540。N2 的原式在线最终误差均值为 {n2['online']['final_so3']:.3f}°，对 Conditional v1 的场景配对差值为 +{pair['difference']:.3f}°，95% CI [{lo:.3f}, {hi:.3f}]°。N2 的局部及离线有限库几何收益没有转化为在线收益。Numerical Oracle 使用特权权重，为参照解。

## 搜索与资源

0.5° 下 BOBYQA 与 Analytical Trust 匹配库的主要失败是局部和库解均失败且目标偏好远井，分别为 {counts['Q']}/540 和 {counts['T']}/540。离线充分搜索可挽救有限的一部分，且部分局部正确解受到更充分搜索的损害。匹配 Intel CPU 的 optimizer-only 结果显示 2% 资源下 Analytical Trust 可改善稳定恢复，但两种完整计时口径均没有有效新输出。现有结果支持保留局部优化器机制证据，广搜不重新准入部署。累计目标在末前缀可纠正 31/108 个 1° 偏好，另有 63/108 在两目标下仍偏远，未验证在线两阶段策略。

## 可行域与信息

同一有限库中，0.5° 各组在各自限时运行中找到正裕量见证的比例为 Free {free}、Xnew exact {exact}、Xnew approximate:8 {depth}。利用已验证的可行域包含关系和同库更严格见证，Free 覆盖 {after_free}/540，Xnew exact 覆盖 {after_exact}/540。N2 的实际成功率为 {pct(n2['fixed_bank']['success_0p5']/540)}。应结合各组未决比例、保留探针与扩展后的见证审计解释。8 近邻的强响应最高 1% 层，X0、Xphysics、Xnew 的轨迹平均归一化 RMSE 依次为 {', '.join(rmse)}。接近的描述子中仍可能出现响应冲突。严格结果只覆盖已检查的输入分区，现有有限证据无法证明完整上下文模型的通用信息论硬上限。

## 正式证据

{links}
'''

def main():
    raw=Path(sys.argv[1]).read_bytes()
    handoff=json.loads(raw)
    hash_=r.sha256(raw).hexdigest()
    freeze=handoff['pretest_freeze']
    assert freeze['sha256']==r.freeze_hash
    key=freeze['key'].rsplit('/',1)[0]+'/FORMAL_CONTINUATION_'+hash_[:12]+'.json'
    handoff_ref={'key':key,'sha256':hash_,'bytes':len(raw)}
    assert checked_bytes(handoff_ref)==raw
    assert all(row['count']==108 and not row['remaining'] for row in handoff['modules'].values())
    assert not handoff['active_provider_batches_and_auth_cleanup_scope']
    source_i=ref('module-i-aggregate-ref.json')
    source_ii=ref('module-ii-aggregate-ref.json')
    source_iii=ref('module-iii-aggregate-ref.json')
    i=r.read(r.read(source_i)['outputs']['FINAL_SCIENTIFIC_SUMMARY.json'])
    ii=r.read(source_ii)
    iii=r.read(source_iii)
    assert i['population']==ii['tracks']==iii['tracks']==108 and iii['banks']==ii['matched_frames']==540
    billing=ref('final_billing_readback-ref.json')
    bill=r.read(billing)
    assert bill['provider']['all_session_slots_released'] and not bill['provider']['listed_temporary_datasets']
    execution_tools=ref('phase-iv-tools-v3-ref.json')
    checked_bytes(execution_tools)
    i_report=ref('module-i-report-ref.json')
    ii_report=ref('module-ii-report-ref.json')
    for artifact in (i_report,ii_report):
        checked_bytes(artifact)
    figures={key:ref(file) for key,file in (('I_II','phase-iv-figures-i-ii-ref.json'),('III','phase-iv-figures-iii-ref.json'))}
    for index in figures.values():
        for item in r.read(index)['figures'].values():
            checked_bytes(item)
    iii_report=save('MODULE_III_DESCRIPTOR_CEILING.md',descriptor_report(iii,source_iii))
    reports={'Module I':i_report,'Module II':ii_report,'Module III':iii_report}
    metrics=bill['storage_and_billing']
    rows=[('模块','轨迹','科研计算 P50 / P95','恢复 P50 / P95','有记录 Worker-hours','模块存储 GB'),('---',)*6]
    for module,item in metrics['modules'].items():
        data=item['measurements']
        def times(field):
            x=data[field]
            return f"{x['p50']:.1f} / {x['p95']:.1f} s（{x['n']}）" if x else '无足够记录'
        worker=data['worker_seconds']
        rows.append((module,item['independent_tracks'],times('science_seconds'),times('restore_seconds'),
                     f"{worker['total']/3600:.2f} h（{worker['n']}）" if worker else '无足够记录',
                     f"{item['stored_bytes']/10**9:.3f}"))
    resource=save('RESOURCE_AND_DEPLOYMENT_REPORT.md',f'''# Phase IV · 资源与部署

Kaggle 官方控制面已核验 {len(bill['provider']['states'])} 个相关私有 Notebook 均为终态。临时授权 Dataset 列表为空。仅使用既有免费 CPU 资源，新增付费计算 USD 0。测量项覆盖数随回执版本变化，记录到的 Worker-hours 是各轨迹 wall time 之和，未记录时段不计入该测量值。

{table(rows)}

正式 R2 子树有 {metrics['objects']:,} 件对象。按当前 Standard 对象量保持 30 日的公开不扣免费额度存储估算为 USD {metrics['standard_storage_30_day_gross_list_price_usd']:.3f}。实际账户账单、请求费用及其他项目使用额度未通过当前 S3 权限核验。所有估计均与实付账单区分。价格依据 [Cloudflare R2 公开价格](https://developers.cloudflare.com/r2/pricing/)。

独立关停与费用证据 `{uri(billing)}`，SHA-256 `{billing['sha256']}`。
''')
    combined=save('FINAL_CEILING_ATTRIBUTION.md',attribution(i,ii,iii,{**reports,'资源账本':resource,
                      'I/II 图表索引':figures['I_II'],'III 图表索引':figures['III']}))
    acceptance={'status':'R2_SCIENTIFIC_ACCEPTANCE_COMPLETE',
                'completed_at':datetime.now(timezone.utc).isoformat(),
                'pretest_freeze':freeze,'historical_test':{'tracks_per_module':108,'scenes':18,'frames':4320,'banks':540,
                    'module_ii_online_replays':ii['online_replays'],'module_iii_independent_extensions':iii['banks']},
                'frozen_task_readbacks':handoff_ref,'execution_tools':execution_tools,'statistics':{'I':source_i,'II':source_ii,'III':source_iii},
                'reports':reports,'figures':figures,'final_attribution':combined,'resource_report':resource,
                'billing_and_release':billing,'finite_bank_subset_witness_transfer':transferable_witnesses(iii),
                'all_compute_released':True,'temporary_authorizations_left':0,
                'publication_scope':'R2_ONLY_GITHUB_READ_ONLY',
                'account_invoice_verified':False,
                'limitations':['No strict cross-frame full-input equivalence proof in accepted records',
                   'CPU model missing in 9 Module II tracks, reported separately',
                   'R2 account invoice outside current S3 access'],
                'continuation_needed_for_formal_run':False}
    accepted=save('FINAL_ACCEPTANCE.json',acceptance)
    (work/'final-acceptance-ref.json').write_text(json.dumps(accepted)+'\n')
    handoff.update(status='R2_ARCHIVED_AND_RESOURCES_RELEASED',final_acceptance=accepted,
                   batch_tools_v3=execution_tools,
                   operational_billing_scope='R2 invoice unavailable to S3 credential',
                   at_utc=datetime.now(timezone.utc).isoformat())
    successor=(json.dumps(handoff,sort_keys=True,indent=2)+'\n').encode()
    digest=r.sha256(successor).hexdigest()
    key=freeze['key'].rsplit('/',1)[0]+'/FORMAL_CONTINUATION_'+digest[:12]+'.json'
    try:
        r.client.put_object(Bucket=r.bucket,Key=key,Body=successor,IfNoneMatch='*')
    except ClientError as error:
        if error.response['Error']['Code'] not in ('PreconditionFailed','412'):
            raise
    successor_ref={'key':key,'sha256':digest,'bytes':len(successor)}
    assert checked_bytes(successor_ref)==successor
    pointer=work/'active-handoff.pending.json'
    pointer.write_bytes(successor)
    pointer.replace(work/'active-handoff.json')
    print(json.dumps({'final_acceptance':accepted,'authoritative_manifest':successor_ref}))

if __name__=='__main__':
    main()
