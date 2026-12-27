"""Cross City repeat-sale indices. Run with python -m viz.cross_city."""
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from viz.skyline import LINES
from viz.warm import ROOT, OUT, TO_ITM, sales

STOPS = [s.split('|')[0] for s in LINES['luas_green'][3][:11]] + ['Trinity','Marlborough']
PERIODS = [f'{y}–{str(y+1)[2:]}' for y in range(2010,2026,2)]


def index(homes):
    # One first-to-last pair per home. Estimate log price differences relative to 2016–17.
    a = homes.drop_duplicates('pid').set_index('pid')
    b = homes.drop_duplicates('pid',keep='last').set_index('pid').loc[a.index]
    keep = a.period != b.period
    a,b = a[keep],b[keep]
    design = np.eye(8)[b.period] - np.eye(8)[a.period]
    x = np.delete(design,3,axis=1)
    y = np.log(b.paid.to_numpy()/a.paid.to_numpy())
    inv = np.linalg.inv(x.T @ x)
    beta = inv @ x.T @ y
    # HC1 robust covariance for independent homes.
    scores = x * (y-x@beta)[:,None]
    cov = inv @ scores.T @ scores @ inv * len(x)/(len(x)-7)
    return np.insert(beta,3,0),np.insert(cov.diagonal(),3,0),len(x),abs(design).sum(axis=0).astype(int)


def analyse(d):
    pos = json.loads((ROOT/'assets/data/stations.json').read_text())['tram']
    stops = [TO_ITM.transform(*pos[n][::-1]) for n in STOPS]
    d = d[d.geo_level.isin(['house','street','neighbour','estate'])] if 'geo_level' in d else d
    d = d[~((d.year==2017) & (d.date_of_sale.dt.month==12))].sort_values('date_of_sale').copy()
    d['period'] = (d.year-2010)//2
    distance,station = cKDTree(stops).query(d[['x','y']])
    d['distance'],d['station'] = distance,station
    rows = []
    for label,cut,outer,north in [('All stops',800,1600,False),('Northwest',800,1600,True),('Short walk',500,1500,False)]:
        area = d[d.distance.lt(outer) & (d.station.lt(5) if north else True)].copy()
        area['near'] = area.distance < cut
        area = area[area.groupby('pid').near.transform('nunique')==1]
        a,v,n,na = index(area[area.near])
        b,w,m,nb = index(area[~area.near])
        margin = 1.96*np.sqrt(v+w)
        rows.append(pd.DataFrame(dict(sample=label,period=PERIODS,near_index=100*np.exp(a),
            farther_index=100*np.exp(b),relative_pct=100*np.expm1(a-b),
            low95=100*np.expm1(a-b-margin),high95=100*np.expm1(a-b+margin),
            near_homes=n,farther_homes=m,near_endpoints=na,farther_endpoints=nb)))
    result = pd.concat(rows).round(2)
    result.to_csv(OUT/'cross_city.csv',index=False)
    return result


def poster(result):
    from PIL import Image, ImageDraw
    from viz.warm import PAPER, INK, MUTED, RULE, writer
    im = Image.new('RGB',(2400,1680),PAPER)
    dr = ImageDraw.Draw(im)
    t = writer(dr)
    data = result[result['sample']=='All stops']
    green, blue = '#00734B','#465785'
    t(114,65,'Did the Luas lift prices?',145,800,True)
    t(120,248,'Cross City  /  Repeat sales near the 13 new stops from Broombridge to Dawson',49,500)
    for x,c,s in [(120,green,'Within 800 m'),(712,blue,'800 m to 1.6 km')]:
        dr.line((x,395,x+95,395),c,13)
        t(x+120,361,s,48,700,fill=c)
    t(2270,365,'Price index  /  2016–17 = 100',42,500,an='ra',fill=MUTED)
    X = lambda i: 230+265*i
    Y = lambda v: 1280-(v-40)*5.7
    for v in range(40,181,20):
        y = Y(v)
        dr.line((200,y,2260,y),RULE,3 if v==100 else 1)
        t(166,y,str(v),39,500,fill=MUTED,an='rm')
    x = X(3.5)
    for y in range(518,1280,24):
        dr.line((x,y,x,y+12),MUTED,3)
    t(x+24,507,'Opened 9 Dec 2017',39,650)
    for i,p in enumerate(PERIODS):
        t(X(i),1320,p,40,550,an='ma')
    for col,c,offset in [('farther_index',blue,36),('near_index',green,-36)]:
        pts = [(X(i),Y(v)) for i,v in enumerate(data[col])]
        dr.line(pts,c,10,joint='curve')
        for x,y in pts:
            dr.ellipse((x-14,y-14,x+14,y+14),c)
        t(x+25,y+offset,f'{data[col].iloc[-1]-100:+.1f}%',45,750,fill=c,an='lm')
    t(120,1430,'The two groups grew at similar rates after opening. Homes closer to stops had already been gaining faster.',43,650)
    t(120,1520,'Property Price Register  /  2,747 homes  /  Straight-line distance to the nearest new stop. December 2017 excluded.',37,450,fill=MUTED)
    t(120,1580,'Data through November 2025. The estimated relative difference in 2024–25 was +1.0% (95% interval −6.0% to +8.4%).',37,450,fill=MUTED)
    im.save(OUT/'cross_city.png')


if __name__ == '__main__':
    poster(analyse(sales()[0]))
