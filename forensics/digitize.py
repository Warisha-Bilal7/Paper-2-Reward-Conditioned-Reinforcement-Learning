import pymupdf,re,json,numpy as np
GREEN=(0.0078,0.6196,0.4510); BLUE=(0.0039,0.4510,0.6980)
def close(c,t): return c is not None and all(abs(a-b)<0.02 for a,b in zip(c,t))
def spans(p):
    o=[]
    for b in p.get_text('dict')['blocks']:
        for l in b.get('lines',[]):
            t=''.join(s['text'] for s in l['spans']).strip(); x0,y0,x1,y1=l['bbox']; o.append((t,(x0+x1)/2,(y0+y1)/2))
    return o
def poly(d):
    pts=[]
    for it in d['items']:
        if it[0]=='l':
            for q in it[1:3]:
                if not pts or (abs(pts[-1][0]-q.x)+abs(pts[-1][1]-q.y))>1e-6: pts.append((q.x,q.y))
    return np.array(pts)
def run(f,gridcheck=True):
    p=pymupdf.open(f)[0]; D=p.get_drawings(); T=spans(p); out={}
    bgs=[d['rect'] for d in D if d['type']=='f' and d.get('fill')==(1,1,1) and 300<d['rect'].width<1200]
    for r in bgs:
        title=[t for t,x,y in T if r.x0<x<r.x1 and r.y0-60<y<r.y0+5 and re.search(r'[a-z]',t)]
        hg=sorted({round(d['rect'].y0,3) for d in D if d['type']=='s' and d['rect'].height<.01 and abs(d['rect'].x0-r.x0)<1 and d['rect'].width>.95*r.width and r.y0-1<=d['rect'].y0<=r.y1+1})
        vg=sorted({round(d['rect'].x0,3) for d in D if d['type']=='s' and d['rect'].width<.01 and d['rect'].height>.95*r.height and r.x0+1<d['rect'].x0<=r.x1+1})
        yl=[(float(t),y) for t,x,y in T if re.fullmatch(r'-?\d+(\.\d+)?',t) and r.x0-130<x<r.x0 and r.y0-15<y<r.y1+15]
        xl=[(float(t),x) for t,x,y in T if re.fullmatch(r'\d+(\.\d+)?',t) and r.y1<y<r.y1+70 and r.x0-30<x<r.x1+30]
        # snap labels to gridlines
        Y=[(v,min(hg,key=lambda g:abs(g-y))) for v,y in yl]; X=[(v,min(vg,key=lambda g:abs(g-x))) for v,x in xl]
        ay=np.polyfit([b for a,b in Y],[a for a,b in Y],1); ax=np.polyfit([b for a,b in X],[a for a,b in X],1)
        res=dict(yres=float(np.abs(np.polyval(ay,[b for a,b in Y])-[a for a,b in Y]).max()))
        for d in D:
            if d['type']=='s' and len(d['items'])>5 and r.x0-2<=d['rect'].x0 and d['rect'].x1<=r.x1+2 and r.y0-2<=d['rect'].y0 and d['rect'].y1<=r.y1+2:
                P=poly(d); n='rcrl' if close(d['color'],GREEN) else 'simba' if close(d['color'],BLUE) else str(d['color'])
                res[n]=[[round(float(np.polyval(ax,a)),4) for a in P[:,0]],[float(np.polyval(ay,b)) for b in P[:,1]]]
            if d['type'] in('f','fs') and len(d['items'])>20 and r.contains(d['rect']+(1,1,-1,-1)):
                P=poly(d); n=('rcrl' if close(d['fill'],GREEN) else 'simba')+'_band'
                xs=np.round(np.polyval(ax,P[:,0]),3); ys=np.polyval(ay,P[:,1]); u=sorted(set(xs))
                res[n]=[[float(v) for v in u],[float(ys[xs==v].min()) for v in u],[float(ys[xs==v].max()) for v in u]]
        out[' '.join(title) or str(r)]=res
    return out
if __name__=='__main__':
    A={}
    for k in('dmc','gym','hb'): A.update(run(f'src/figures/appendix/singletask_{k}_tasks.pdf'))
    json.dump(A,open('curves.json','w'))
    for k,v in A.items(): print(k,{n:(len(s[0]),round(s[1][-1],1)) if isinstance(s,list) else s for n,s in v.items()})
