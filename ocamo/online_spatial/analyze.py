"""Render the five requested figures ONLY from a completed paired25-condition grid."""
import argparse,csv,gzip,json
from collections import defaultdict
from pathlib import Path
import numpy as np


def write_csv(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def metric(path):
    d=json.loads(Path(path).read_text());m=d.get('metrics',d)
    return d, float(m['mAP'] if 'mAP' in m else m['mean_ap']),float(m['NDS'] if 'NDS' in m else m['nd_score'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--completed-index',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    index=json.loads(a.completed_index.read_text());conditions=index['conditions']
    assert {(r['sigma'],r['seed']) for r in conditions}=={(s,k) for s in range(1,6) for k in range(5)} and len(conditions)==25
    clean_map,clean_nds=index['clean']['mAP'],index['clean']['NDS'];lidar_map,lidar_nds=index['lidar']['mAP'],index['lidar']['NDS']
    detection=[];periods=[];finals=[];temporal=defaultdict(list)
    for row in conditions:
        complete=json.loads(Path(row['corrected_completion']).read_text());assert complete['status']=='PREDICTIONS_COMPLETE' and len(complete['tokens'])==6019 and complete['original_condition_id']==row['original_condition_id']
        _,pm,pn=metric(row['perturbed_metrics']);_,cm,cn=metric(row['corrected_metrics'])
        detection.append({'sigma':row['sigma'],'seed':row['seed'],'perturbed_mAP':pm,'corrected_mAP':cm,'clean_mAP':clean_map,'lidar_mAP':lidar_map,'delta_mAP':cm-pm,'eta_mAP':(cm-pm)/(clean_map-pm) if clean_map-pm>1e-4 else None,'perturbed_NDS':pn,'corrected_NDS':cn,'clean_NDS':clean_nds,'lidar_NDS':lidar_nds,'delta_NDS':cn-pn,'eta_NDS':(cn-pn)/(clean_nds-pn) if clean_nds-pn>1e-4 else None})
        for period in ['early','late']:
            old,om,on=metric(row[period+'_perturbed_metrics']);new,nm,nn=metric(row[period+'_corrected_metrics'])
            assert old['sample_tokens']==new['sample_tokens'] and old['gt_boxes_after_official_filtering']==new['gt_boxes_after_official_filtering']
            periods.append({'sigma':row['sigma'],'seed':row['seed'],'period':period,'samples':len(old['sample_tokens']),'gt_boxes':old['gt_boxes_after_official_filtering'],'perturbed_mAP':om,'corrected_mAP':nm,'perturbed_NDS':on,'corrected_NDS':nn})
        chunks=list((a.calibration/row['name']).glob('*.json.gz'));assert len(chunks)==150
        for chunk in chunks:
            scene=json.loads(gzip.decompress(chunk.read_bytes()));assert scene['condition_id']==row['original_condition_id']
            records=scene['records'];start=next(iter(records[0]['states'].values()))['timestamp']
            for record in records:
                for camera,state in record['states'].items():
                    temporal[(row['sigma'],camera,state['observation_index'])].append((state['residual_error_degrees'],(state['timestamp']-start)/1e6,state['visible_lidar_corners']/max(1,state['lidar_corner_count'])))
            for camera,state in records[-1]['states'].items():
                finals.append({'sigma':row['sigma'],'seed':row['seed'],'scene':scene['scene'],'camera':camera,'initial':state['initial_error_degrees'],'final':state['residual_error_degrees'],'updates':state['updates'],'improved':state['updates']>0 and state['residual_error_degrees']<state['initial_error_degrees']-1e-8,'worsened':state['residual_error_degrees']>state['initial_error_degrees']+1e-8})
    assert len(finals)==22500
    a.output.mkdir(parents=True,exist_ok=False)
    write_csv(a.output/'paired-detection.csv',detection);write_csv(a.output/'period-detection.csv',periods);write_csv(a.output/'calibration-endpoints.csv',finals)
    curves=[{'sigma':key[0],'camera':key[1],'frame_index':key[2],'population':len(v),'mean_residual':float(np.mean([x[0] for x in v])),'mean_elapsed_seconds':float(np.mean([x[1] for x in v])),'mean_visible_fraction':float(np.mean([x[2] for x in v]))} for key,v in sorted(temporal.items())]
    write_csv(a.output/'calibration-curves.csv',curves)
    cameras=sorted({r['camera'] for r in finals});camera_rows=[]
    for camera in cameras:
        rows=[r for r in finals if r['camera']==camera]
        camera_rows.append({'camera':camera,'trajectories':len(rows),'mean_initial':float(np.mean([r['initial'] for r in rows])),'mean_final':float(np.mean([r['final'] for r in rows])),'improved_fraction':float(np.mean([r['improved'] for r in rows])),'worsened_fraction':float(np.mean([r['worsened'] for r in rows])),'total_updates':sum(r['updates'] for r in rows),'mean_updates':float(np.mean([r['updates'] for r in rows])),'zero_updates':sum(r['updates']==0 for r in rows)})
    write_csv(a.output/'camera-recovery.csv',camera_rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sigmas=list(range(1,6));aggregate=[]
    for s in sigmas:
        rows=[r for r in detection if r['sigma']==s]
        summary={'sigma':s,'paired_seeds':len(rows)}
        for key in ['perturbed_mAP','corrected_mAP','delta_mAP','eta_mAP','perturbed_NDS','corrected_NDS','delta_NDS','eta_NDS']:
            values=[r[key] for r in rows if r[key] is not None]
            summary[key+'_n']=len(values)
            summary[key+'_mean']=float(np.mean(values)) if values else None
            summary[key+'_sd']=float(np.std(values,ddof=1)) if len(values)>1 else None
        aggregate.append(summary)
    write_csv(a.output/'five-seed-detection.csv',aggregate)
    grouped=[]
    for s in sigmas:
        for camera in cameras:
            rows=[r for r in finals if r['sigma']==s and r['camera']==camera]
            grouped.append({'sigma':s,'camera':camera,'trajectories':len(rows),'mean_initial':float(np.mean([r['initial'] for r in rows])),'mean_final':float(np.mean([r['final'] for r in rows])),'median_final':float(np.median([r['final'] for r in rows])),'mean_reduction':float(np.mean([r['initial']-r['final'] for r in rows])),'improved_fraction':float(np.mean([r['improved'] for r in rows])),'worsened_fraction':float(np.mean([r['worsened'] for r in rows])),'total_updates':sum(r['updates'] for r in rows),'zero_updates':sum(r['updates']==0 for r in rows)})
    write_csv(a.output/'camera-by-sigma.csv',grouped)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,key,clean,lidar in zip(axes,['mAP','NDS'],[clean_map,clean_nds],[lidar_map,lidar_nds]):
        for prefix,label in [('perturbed','Spatial perturbed'),('corrected','OCaMo online corrected')]:
            values=[[100*r[prefix+'_'+key] for r in detection if r['sigma']==s] for s in sigmas]
            ax.errorbar(sigmas,[np.mean(v) for v in values],yerr=[np.std(v,ddof=1) for v in values],marker='o',capsize=3,label=label)
        ax.axhline(100*clean,label='Clean',linestyle='--');ax.axhline(100*lidar,label='LiDAR-only',linestyle=':');ax.set(xlabel='Injected sigma (degrees per axis)',ylabel=key+' (%)');ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(a.output/'figure1-detection.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for ax,s in zip(axes.flat,sigmas):
        for camera in cameras:
            points=sorted([r for r in curves if r['sigma']==s and r['camera']==camera],key=lambda r:r['frame_index']);ax.plot([r['frame_index'] for r in points],[r['mean_residual'] for r in points],label=camera)
        ax.set(title=f'sigma {s}°',xlabel='Observation index',ylabel='Mean residual SO(3) error (°)');ax.grid(alpha=.2)
    axes.flat[-1].axis('off');axes.flat[0].legend(fontsize=6);fig.tight_layout();fig.savefig(a.output/'figure2-online-calibration.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,6));maximum=max(max(r['initial'],r['final']) for r in finals)
    for s in sigmas:
        points=[r for r in finals if r['sigma']==s];ax.scatter([r['initial'] for r in points],[r['final'] for r in points],s=5,alpha=.2,label=f'{s}°',rasterized=True)
    ax.plot([0,maximum],[0,maximum],'k--');ax.set(xlabel='Initial SO(3) error (°)',ylabel='Final SO(3) error (°)');ax.legend();fig.tight_layout();fig.savefig(a.output/'figure3-before-after.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for i,period in enumerate(['early','late']):
        for j,key in enumerate(['mAP','NDS']):
            ax=axes[i,j]
            for prefix in ['perturbed','corrected']:
                values=[[100*r[prefix+'_'+key] for r in periods if r['period']==period and r['sigma']==s] for s in sigmas]
                ax.errorbar(sigmas,[np.mean(v) for v in values],yerr=[np.std(v,ddof=1) for v in values],marker='o',capsize=3,label=prefix)
            ax.set(title=period,xlabel='sigma (°)',ylabel=key+' (%)');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(a.output/'figure4-early-late.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,5));labels=[c.replace('CAM_','') for c in cameras]
    for ax,key,title in zip(axes,['mean_final','improved_fraction','mean_updates'],['Mean final residual (°)','Improved trajectory fraction','Mean valid updates']):
        ax.bar(labels,[r[key] for r in camera_rows]);ax.tick_params(axis='x',rotation=70);ax.set_title(title)
    fig.tight_layout();fig.savefig(a.output/'figure5-camera-recovery.png',dpi=180);plt.close(fig)
    report=['# Six-camera online Spatial recovery — completed paired grid','',
        'Timing: observe t → update six independent trackers → detect t. Preselection Off.',
        'Population: 25 paired conditions, 6,019 original samples each; 22,500 scene-camera trajectories, including worsening and zero-update cases.',
        f"Positive recovery: {sum(r['delta_mAP']>0 for r in detection)}/25 conditions for mAP; {sum(r['delta_NDS']>0 for r in detection)}/25 for NDS.",
        f"All-condition mean changes: {100*np.mean([r['delta_mAP'] for r in detection]):.4f} mAP percentage points; {100*np.mean([r['delta_NDS'] for r in detection]):.4f} NDS percentage points.",
        f"Calibration final mean/median: {np.mean([r['final'] for r in finals]):.6f}° / {np.median([r['final'] for r in finals]):.6f}°. Improved {sum(r['improved'] for r in finals)}/22500; worsened {sum(r['worsened'] for r in finals)}/22500; zero updates {sum(r['updates']==0 for r in finals)}/22500.",'',
        '| Sigma (°) | ΔmAP mean ± seed SD (pp) | ΔNDS mean ± seed SD (pp) | Mean calibration reduction (°) |',
        '|---|---:|---:|---:|']
    for r in aggregate:
        endpoints=[t for t in finals if t['sigma']==r['sigma']]
        report.append(f"| {r['sigma']} | {100*r['delta_mAP_mean']:.4f} ± {100*r['delta_mAP_sd']:.4f} | {100*r['delta_NDS_mean']:.4f} ± {100*r['delta_NDS_sd']:.4f} | {np.mean([t['initial']-t['final'] for t in endpoints]):.6f} |")
    report+=['','Methodology limitation: Corrected uses the B64 asynchronous path; Perturbed/Clean/LiDAR-only reuse historical outputs. Zero-replay geometry/sample alignment PASS, strict prediction identity FAIL, typical center/dimension/confidence differences comparable to historical A64/B64 but yaw tails larger. User explicitly chose corrected-only execution; small metric differences are not exclusively attributable to calibration. No new zero reference or reproducibility audit was run.','','Calibration and detection are distinct outcomes; the paired table permits comparison without asserting causation. Visibility is descriptive, not proof of a mechanism.',
        'Early = first10 chronological observations per scene; late = remaining observations. Exact sample and filtered-GT populations are in period-detection.csv. Per-view and frame-index behavior are in camera-by-sigma.csv and calibration-curves.csv.',
        'Five-seed variability is sample SD, not a confidence interval. Relative recovery is omitted for clean-minus-perturbed loss <=0.0001; raw differences remain reported.',
        'Figures1–5 and CSV files in this directory are the underlying completed numerical record. Source/manifest identities, commands, prediction receipts and resource records accompany the production job. Local/unpublished unless separately authorized.']
    (a.output/'RESULTS.md').write_text('\n'.join(report)+'\n')
    (a.output/'analysis-complete.json').write_text(json.dumps({'status':'COMPLETE','conditions':25,'camera_trajectories':22500,'variability':'Sample SD across five paired seeds, not frame replicates','eta_min_positive_loss':1e-4,'subsets':'first10 observations per scene vs all remaining observations; sample/GT populations in CSV'},indent=2)+'\n')

if __name__=='__main__':main()
