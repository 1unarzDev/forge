import sys, os, numpy as np, pandas as pd
D = sys.argv[1]
co = pd.read_csv(os.path.join(D,'Customer_Order.csv'), sep=';', encoding='utf-8-sig'); co.columns=[c.strip() for c in co.columns]
co['t'] = pd.to_datetime(co['creationDate'], format='%d/%m/%Y %H:%M')
pr = pd.read_csv(os.path.join(D,'Product.csv'), sep=';'); pr.columns=[c.strip() for c in pr.columns]
pr['Sector']=pr['Sector'].str.strip()
co = co.merge(pr, on='Reference', how='left')
o = co.groupby('orderNumber').agg(t=('t','min'), lines=('Reference','size'), units=('quantity (units)','sum'),
     sector=('Sector', lambda s: s.mode().iat[0] if s.notna().any() else 'NA'))
o['day']=o.t.dt.date; o['big']=o.lines>=8
rng=np.random.default_rng(0)
def tilt(df, col, val, n=3, shuffle=False):
    out=[]
    for d,g in df.groupby('day'):
        if len(g)<30: continue
        x=(g[col]==val).values.astype(float)
        if x.mean() in (0,1): continue
        t=g.t.values.astype('int64'); 
        if shuffle: x=rng.permutation(x)
        r=(t-t.min())/max(t.max()-t.min(),1); ph=np.minimum((r*n).astype(int),n-1)
        sh=[x[ph==k].mean() for k in range(n) if (ph==k).sum()>=5]
        if len(sh)<n: continue
        out.append(max(sh)/x.mean())
    return np.mean(out), len(out)
print('sectors', o.sector.value_counts().head(6).to_dict())
for col,val in [('big',True)]+[('sector',s) for s in o.sector.value_counts().index[:4]]:
    a,nd=tilt(o,col,val); b=np.mean([tilt(o,col,val,shuffle=True)[0] for _ in range(20)])
    print(f'{col}={val}: max-third/day share {a:.2f} (null {b:.2f}) days {nd}')
pw = pd.read_csv(os.path.join(D,'Picking_Wave.csv'), sep=';', encoding='utf-8-sig'); pw.columns=[c.strip() for c in pw.columns]
sl = pd.read_csv(os.path.join(D,'Storage_Location.csv'))
pw['loc']=pw['locations'].str.strip(); pw=pw.merge(sl[['originalLocation','z']], left_on='loc', right_on='originalLocation', how='left')
wt = co.groupby('waveNumber').t.min()
pw['t']=pw.waveNumber.map(wt); pw=pw.dropna(subset=['t','z']); pw['day']=pw.t.dt.date; pw['hi']=pw.z>=2
print('pick z', pw.z.value_counts().to_dict())
a,nd=tilt(pw,'hi',True); b=np.mean([tilt(pw,'hi',True,shuffle=True)[0] for _ in range(20)])
print(f'high-level picks: max-third/day share {a:.2f} (null {b:.2f}) days {nd}')
# hour-of-day share of big orders vs overall
o['h']=o.t.dt.hour; print((o.groupby('h').big.mean()/o.big.mean()).round(2).to_dict())
