"""Print the two Markdown matrices in report order."""
from charts import *
def f(x,scale=1):return '—' if pd.isna(x) else f'{x*scale:.{2 if scale==100 else 3}f}'
def pct(x):return f(x,100)
def line(row):print('|'+'|'.join(row)+'|')
far=table('original_strata').query("split=='validation' & eligible==True").set_index('arm')
for a in ['Hold']+arms:
 u=v.loc[a,'original'];p=far.loc[a]
 line([a,pct(u.stable),f(u.cap),pct(p.confirm),pct(p.held),pct(u.active),f(u.A),f(u.E),pct(u.fresh_rate),pct(u.move_rate)])
print("""
## 受控起点 · 完整时钟

每层覆盖 24 轨。0° 为零扰动，0.5° 和 5° 各有六个方向。近场两层分别报告主动无损和末误差。5° 报稳定、截尾秒及误差。单轨多方向与三次时钟重复没有增加独立轨迹数。

|方法|0° 主动 %|0° E|0.5° 主动 %|0.5° E|5° 稳定 %|秒|5° A|5° E|5° 新鲜 %|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
for a in ['Hold']+arms:
 u,h,w=[v.loc[a,b] for b in ('zero','half','five')]
 line([a,pct(u.active),f(u.E),pct(h.active),f(h.E),pct(w.stable),f(w.cap),f(w.A),f(w.E),pct(w.fresh_rate)])
