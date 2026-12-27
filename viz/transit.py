"""Run with python -m viz.transit."""
import json
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from viz.skyline import LINES, poster
from viz.style import ramp
from viz.warm import ROOT, OUT, TO_ITM, PAPER, INK, MUTED, sales, writer

red = LINES['luas_red']
LINES['luas_saggart'] = (*red[:3], red[3][:-3] + [
    'Fettercairn', 'Cheeverstown', 'Citywest Campus', 'Fortunestown', 'Saggart'])
colors = {'DART':'#125087', 'Green':'#007345', 'Red':'#b11e42'}


def routes():
    pos = json.loads((ROOT/'assets/data/stations.json').read_text())
    for line, key, stops in [
        ('DART','dart',None), ('DART','dart_howth',LINES['dart_howth'][3][:4]),
        ('Green','luas_green',None), ('Green','luas_green',['Dawson','Trinity','Marlborough','Parnell']),
        ('Red','luas_red',None), ('Red','luas_saggart',LINES['luas_saggart'][3][-6:]),
        ('Red','luas_red',['Busáras','Connolly'])]:
        kind, _, _, names = LINES[key]
        yield line, {n.split('|')[-1]: TO_ITM.transform(*pos[kind][n.split('|')[0]][::-1])
                     for n in stops or names}


def compare(d):
    stations = {(line,n):p for line,path in routes() for n,p in path.items()}
    distance, idx = cKDTree(list(stations.values())).query(d[['x','y']])
    d = d.assign(line=np.array(list(stations))[:,0][idx], near=distance < 1000)
    d = d[distance < 2000]
    rows = []
    for (line,near), group in d.groupby(['line','near']):
        old = group[group.year <= 2020]
        new = group[group.year >= 2024]
        matched = pd.concat([s.groupby('pid').paid.median() for s in (old,new)],axis=1,keys=['a','b']).dropna()
        rows.append(dict(line=line, within_km='0–1' if near else '1–2',
                         before_n=len(old), before=old.paid.median(), after_n=len(new),
                         after=new.paid.median(), change_pct=100*(new.paid.median()/old.paid.median()-1),
                         repeat_n=len(matched), repeat_pct=100*((matched.b/matched.a).median()-1)))
    stats = pd.DataFrame(rows).round(2)
    print(stats.to_string(index=False))
    stats.to_csv(OUT/'transit_prices.csv',index=False)



def relief(d):
    left, top = 699000, 749000
    y,x = np.mgrid[:400,:400]
    grid = np.column_stack((left+x.ravel()*100,top-y.ravel()*100))
    tree = cKDTree(d[['x','y']])
    paid = d.paid.to_numpy()
    z = np.array([np.median(paid[i]) if len(i)>=30 else 0
                  for i in tree.query_ball_point(grid,800)]).reshape(x.shape)
    weight = gaussian_filter((z>0).astype(float),2)
    height = gaussian_filter(z,2)/np.maximum(weight,1e-8)
    dy,dx = np.gradient(height/28000)
    light = (.85+.43*(dx+dy))/np.sqrt(1+dx**2+dy**2)
    rgb = ramp(height)*(.61+.48*light[:,:,None])
    terrain = Image.fromarray(np.uint8(np.clip(rgb*255,0,255)))
    mask = Image.fromarray(np.uint8(255*np.clip((weight-.35)*4,0,1)))
    im = Image.new('RGB',(2400,3100),PAPER)
    im.paste(terrain.resize((2400,2400)),(0,390),mask.resize((2400,2400)))
    dr = ImageDraw.Draw(im)
    T = writer(dr)
    T(105,55,'Dublin’s price peaks',168,800,True)
    T(110,265,'Median sale price  /  January 2024 to November 2025',54,500)
    for i,(name,col) in enumerate(colors.items()):
        a=110+i*380
        dr.line((a,401,a+80,401),col,14)
        T(a+100,371,('Luas ' if i else '')+name,43,700)
    for i,p in enumerate([250,350,450,575,725,900,1150]):
        a=110+i*310
        dr.rectangle((a,2810,a+310,2855),tuple(np.uint8(255*ramp(p*1000))))
        T(a,2870,'€1.15m+' if i==6 else f'€{p}k',40,650)
    labels = {}
    for line,path in routes():
        pts = {n:((x-left)*.06,390+(top-y)*.06) for n,(x,y) in path.items()}
        labels.update(pts)
        for col,w in [(PAPER,20),(colors[line],11)]:
            dr.line(list(pts.values()),col,w,joint='curve')
        for a,b in pts.values():
            dr.ellipse((a-8,b-8,a+8,b+8),PAPER,colors[line],4)
    for n in ['Malahide','Howth','Dalkey','Bray','Greystones','The Point','Blackrock',
              'Saggart','Tallaght','Broombridge','Dundrum',"Bride's Glen",'Ranelagh']:
        a,b=labels[n]
        west=n in ['Saggart','Broombridge','Dundrum',"Bride's Glen",'Ranelagh']
        T(a+(-20 if west else 20),b+ (28 if n=='Tallaght' else 0),n,42,750,
          an='rm' if west else 'lm',stroke_width=5,stroke_fill=PAPER)
    T(110,2960,'Shaded relief of local medians within 800 m, smoothed over 200 m. At least 30 sales per estimate.',39,500)
    T(110,3020,'Property Price Register  /  Full market sales including VAT  /  OpenStreetMap stops joined schematically',37,450,fill=MUTED)
    im.save(OUT/'transit_relief.png')

if __name__ == '__main__':
    data,_ = sales(2019)
    data = data[data.geo_level.isin(['house','street','neighbour','estate']) & ~(data.year.isin([2020,2025]) & (data.date_of_sale.dt.month == 12))]
    compare(data)
    recent = data[data.year >= 2024]
    poster('luas_saggart',recent)
    relief(recent)
