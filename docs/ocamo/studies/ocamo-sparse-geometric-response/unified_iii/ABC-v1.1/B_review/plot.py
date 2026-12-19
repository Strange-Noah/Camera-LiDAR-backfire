from pathlib import Path
import csv
P=Path(__file__).parent
src={(r['method'],r['band']):r for r in csv.DictReader((P/'main.csv').open())}
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="990" height="390" viewBox="0 0 990 390" font-family="sans-serif" fill="#152f43"><rect width="990" height="390" fill="#fafbfe"/><text x="26" y="40" font-size="23" font-weight="bold">ABC v1.1   /   Recovery and preservation by starting error</text><text x="26" y="69" font-size="15">Train-inner, fixed work. 12 tracks in two scenes. B results average five paired seeds.</text>']
for c,(b,m,label) in enumerate([('original','stable','Original · stable'),('five','stable','5° · stable'),('zero','active','0° · preserved'),('half','active','0.5° · preserved')]):
 x=124+214*c
 svg.append(f'<text x="{x}" y="106" font-weight="bold">{label}</text>')
 for j,name in enumerate(['C2-A0','C2-A1','C2-A2','B1','B2']):
  y=141+39*j;v=float(src[name,b][m]);color='#006f67' if j>2 else '#526b8b'
  if not c:svg.append(f'<text x="25" y="{y+5}">{name}</text>')
  svg.append(f'<rect x="{x}" y="{y-10}" width="140" height="20" fill="#e2e9f1"/><rect x="{x}" y="{y-10}" width="{140*v}" height="20" fill="{color}"/><text x="{x+147}" y="{y+5}" font-size="14">{100*v:.1f}%</text>')
svg.append('<text x="26" y="354" font-size="14">Shared 0–100% scale. Fresh KEEP counts as a decision. A nonzero radius uses six directions per track.</text></svg>')
(P/'comparison.svg').write_text('\n'.join(svg))
