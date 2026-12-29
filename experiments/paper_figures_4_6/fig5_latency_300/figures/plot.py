"""Render the five-method 128-channel comparison."""
from pathlib import Path
import csv,shutil,subprocess,math,json
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
ROOT=Path(__file__).resolve().parent
font='Times-Roman'
for path in (Path('C:/Windows/Fonts/times.ttf'),Path('/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf')):
    if path.is_file():
        pdfmetrics.registerFont(TTFont('PlotTimes',str(path)))
        font='PlotTimes'
        break
labels={'optimum':'Optimal solution','pdd':'PDD','du_pdd':'DU-PDD',
        'mdu_pdd':'Proposed algorithm','tns_csi':'TNS-Net(adapted)'}
colors=dict(optimum='#DC8100',pdd='#EB2024',du_pdd='#182FE1',mdu_pdd='#216748',tns_csi='#842BAC')
def render(mode):
    compare=mode=="comparison"
    paper=mode=="paper"
    keys=dict(labels)
    if compare:
        keys={'prior_du':'DU-PDD, previous','du_pdd':'DU-PDD, new',
              'pdd':'PDD','mdu_pdd':'MDU-PDD'}
        colors.update(prior_pdd='#d98783',prior_du='#7895e7')
    pop='mean128'
    with (ROOT/'curves.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    assert [int(r['iteration']) for r in rows]==list(range(1,301))
    if compare:
        with (ROOT/'prior'/'curves.csv').open(encoding='utf-8-sig') as f:
            old=list(csv.DictReader(f))
        for row,r in zip(rows,old):
            for orig,key in [('prior_du','du_pdd'),]:
                row['mean128_'+orig+'_s']=row['mean128_'+orig+'_display_s']=r['mean128_'+key+'_s']
    filename=ROOT/('fig5_speed_'+mode+'.pdf')
    c=Canvas(str(filename),pagesize=(530,367))
    c.setAuthor('Wireless resource optimization')
    c.setTitle('DU-PDD learning rate sensitivity | 128 test channels | 5x small-model workload | '+mode)
    x0,x1=57,510
    y0,y1=51,351
    def X(i):return x0+(i-1)*(x1-x0)/299
    top=max(float(row[pop+'_'+m+'_s']) for row in rows for m in keys)
    ymax=20 if paper else (16 if compare else 2*math.ceil((top+.3)/2))
    def Y(v):return y0+v*(y1-y0)/ymax
    def line(a,b,u,v,color,width):
        c.setLineWidth(width);c.setStrokeColor(HexColor(color));c.line(a,b,u,v)
    def text(a,b,value,size,align='center'):
        c.setFont(font,size);c.setFillColor(HexColor('#080808'))
        {'center':c.drawCentredString,'end':c.drawRightString,'left':c.drawString}[align](a,b,str(value))
    def marker(x,y):
        c.saveState()
        c.setStrokeColor(HexColor(colors['tns_csi']));c.setFillColor(HexColor('#FFFFFF'))
        c.setLineWidth(1.12);c.setLineJoin(0)
        p=c.beginPath();p.moveTo(x-2.56,y);p.lineTo(x,y+2.56);p.lineTo(x+2.56,y);p.lineTo(x,y-2.56);p.close()
        c.drawPath(p,stroke=1,fill=1)
        c.restoreState()
    for i in (1,50,100,150,200,250,300):
        line(X(i),y0,X(i),y1,'#DCDCDC',.55)
        text(X(i),y0-17,i,14.2)
    for i in range(0,ymax+1,5 if paper else 2):
        line(x0,Y(i),x1,Y(i),'#DCDCDC',.55)
        text(x0-6,Y(i)-4.6,i,14.2,'end')
    c.setLineWidth(.72);c.setStrokeColor(HexColor('#111111'));c.rect(x0,y0,x1-x0,y1-y0)
    for i in (1,50,100,150,200,250,300):
        for a,b in ((y0,4),(y1,-4)):line(X(i),a,X(i),a+b,'#161616',.62)
    for i in range(0,ymax+1,5 if paper else 2):
        for a,b in ((x0,4),(x1,-4)):line(a,Y(i),a+b,Y(i),'#161616',.62)
    text((x0+x1)/2,10,'Iterations',16)
    c.saveState();c.translate(19,(y0+y1)/2);c.rotate(90)
    text(0,0,'Mean single-round latency (s)',16)
    c.restoreState()
    def series(m,display=False):
        key=pop+'_'+m+('_display_s' if display else '_s')
        return [float(item[key]) for item in rows]
    ref=series('optimum')
    assert len(set(ref))==1
    if not compare:line(x0,Y(ref[0]),x1,Y(ref[0]),colors['optimum'],1.95)
    c.saveState()
    a=c.beginPath();a.rect(x0,y0,x1-x0,y1-y0);c.clipPath(a,stroke=0)
    c.setLineJoin(1);c.setLineCap(1)
    for m in (list(keys) if compare else list(keys)[1:]):
        raw,trend=series(m),series(m,True)
        assert min(raw)>0 and max(raw)<ymax and raw[0]==trend[0] and raw[-1]==trend[-1]
        def path(y,width,alpha,mark):
            c.saveState()
            c.setLineWidth(width);c.setStrokeColor(HexColor(colors[m]));c.setStrokeAlpha(alpha)
            if m.startswith('prior_'):c.setDash(5,4);c.setLineCap(0)
            if mark:c.setDash(4.9,3.65);c.setLineCap(0)
            p=c.beginPath();p.moveTo(x0,Y(y[0]))
            for idx,v in enumerate(y[1:],2):p.lineTo(X(idx),Y(v))
            c.drawPath(p);c.restoreState()
            if mark:
                for i in range(15,301,30):marker(X(i),Y(y[i-1]))
        path(raw if mode not in ('smooth','paper') else trend,1.48 if m=='tns_csi' else (1.4 if m in ('pdd','mdu_pdd') and not compare else 1.85),1,m=='tns_csi')
    c.restoreState()
    # Legend order is independent of the draw order of the curves.
    legend_order = tuple(keys) if compare else ('optimum','pdd','du_pdd','tns_csi','mdu_pdd')
    font_size = 13.5
    legend_width = math.ceil(44 + max(pdfmetrics.stringWidth(s,font,font_size) for s in keys.values()))
    lx,ly = x1-15-legend_width,243.6
    first = max(0, math.floor((lx-x0-4)*299/(x1-x0)))
    assert max(Y(v) for k in keys for v in series(k,mode in ('smooth','paper'))[first:])<ly-4
    c.setStrokeColor(HexColor('#202020'));c.setFillColor(HexColor('#FFFFFF'));c.setLineWidth(.63)
    c.rect(lx,ly+16.4 if compare else ly,legend_width,74 if compare else 90.4,fill=1)
    c.setLineCap(1)
    for j,m in enumerate(legend_order):
        y=ly+78.4-16.4*j
        if m.startswith('prior_'):
            c.saveState();c.setDash(5,4);c.setLineCap(0)
            line(lx+6,y,lx+30,y,colors[m],2);c.restoreState()
        elif m=='tns_csi':
            c.saveState();c.setDash(4.9,3.65);c.setLineCap(0)
            line(lx+6,y,lx+30,y,colors[m],1.56);c.restoreState()
            marker(lx+18,y)
        else:line(lx+6,y,lx+30,y,colors[m],2.0)
        text(lx+36,y-4.4,keys[m],font_size,'left')
    c.showPage();c.save()
    if shutil.which('pdftoppm'):
        subprocess.run(['pdftoppm','-scale-to','2650','-singlefile','-png',filename.name,filename.with_suffix('').name],check=True,cwd=ROOT)
    if shutil.which('pdftocairo'):
        subprocess.run(['pdftocairo','-svg',filename.name,filename.with_suffix('.svg').name],check=True,cwd=ROOT)

if __name__=='__main__':
    for mode in ('smooth','raw','paper'):
        render(mode)
