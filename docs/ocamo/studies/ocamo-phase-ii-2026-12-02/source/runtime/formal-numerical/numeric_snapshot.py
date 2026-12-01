from pathlib import Path
import json,sys
root=Path(sys.argv[1])
summary=json.loads((root/'a-numerical'/'summary.json').read_text())
for k,v in sorted(summary.items()):
 p=v['output']
 print(k,{'M_gap':p['M']['gap'],'M_lower':p['M']['lower'],'alpha0':p['alpha0'],
          'C':{a:{k:x.get(k) for k in ('lower','upper','gap','master_message','seconds','status')} for a,x in p['C'].items()}})
print('B1D ACK',sum(json.loads(p.read_bytes())['state']['status']=='accepted' for p in (root/'b1-d').glob('*/*/checkpoint.json')))
