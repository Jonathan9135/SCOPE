"""Build one 240 bp column of vector typesetting from the placement records."""
import csv,json
from pathlib import Path
import reportlab
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor as col
from statistics import median
HERE=Path(__file__).resolve().parent
def render(d,labels=None):
    src=HERE/'data/application'
    tr={}if not labels else labels
    ink='#142F4A'; grey='#3E5971'; blue='#116AA5'; pale='#DFEEFA';teal='#007364';mint='#DCF3EB';amber='#9B4818';sand='#FCE9D4';line='#B7CEDC'
    for font,file in [('Reg','Vera.ttf'),('Bold','VeraBd.ttf')]:
        fm.registerFont(TTFont(font,str(Path(reportlab.__file__).parent/'fonts'/file)))
    if tr:
        for font,file in [('HReg','STHeiti Light.ttc'),('HBold','STHeiti Medium.ttc')]:
            fm.registerFont(TTFont(font,str(Path('/System/Library/Fonts')/file),subfontIndex=1))
    W,H=240,163
    v=Canvas(str(d/'placement.pdf'),pagesize=(W,H),initialFontName='Reg',invariant=1,pageCompression=1)
    v.setTitle('GPU optimization and placement time')
    v.setAuthor('Anonymous')
    v.setCreator('SCOPE')
    def word(x,y,s,c=ink,b=False,align='l',limit=239,size=9.4):
        s=tr.get(s,s)
        f=('H' if tr and not s.isascii() else '')+('Bold' if b else 'Reg')
        w=fm.stringWidth(s,f,size)
        x=x-w*{'c':.5,'r':1,'l':0}[align]
        assert x>=-.01 and x+w<=240.01 and w<=limit+.01 and y<=H-1,(s,w,limit,x,y)
        v.setFont(f,size)
        v.setFillColor(col(c));v.drawString(x,H-y,s)
    def rect(x,y,w,h,c):
        v.setFillColor(col(c));v.rect(x,H-y-h,w,h,fill=1,stroke=0)
    def rule(x,y,xx,yy,c=line,w=.65):
        v.setLineWidth(w);v.setStrokeColor(col(c));v.line(x,H-y,xx,H-yy)
    def arrow(x,xx,y):
        rule(x,y,xx,y,grey,.85);rule(xx-3,y-2,xx,y,grey,.85);rule(xx-3,y+2,xx,y,grey,.85)
    rows={r['arm']:r for r in csv.DictReader((src/'placement.csv').open())}
    assert all(rows[j]['legal']=='true' and int(rows[j]['legal_hpwl_dbu'])==618480104 for j in ('ext-cpu','fold','graph'))
    raw=list(csv.DictReader((src/'offline.csv').open()))
    med=lambda r,s:median(float(r[s+str(i)])for i in range(3))
    ratio=median(med(r,'original')/med(r,'fused')for r in raw)
    assert len(raw)==10 and round(ratio,3)==1.959
    word(.5,9,'(a)  Offline PCG',b=True,size=9.65)
    word(239,9,'One graph, eight steps',grey,align='r',limit=140)
    for x,w,a,b,c,fg in [(0,66,'SpMV','+ dot',pale,blue),(78,76,'Update','+ two dots',mint,teal),(166,74,'Direction','+ stop test',sand,amber)]:
        rect(x,15,w,30,c)
        word(x+w/2,27,a,fg,True,'c',w-1)
        word(x+w/2,39,b,fg,False,'c',w-1)
    arrow(67,77,30);arrow(155,165,30)
    word(.5,58,'GPU checks every step',grey,limit=123)
    word(239,58,'Host polls every eight',grey,False,'r',115)
    rule(0,65,240,65)
    word(.5,78,'(b)  Integrated placement',b=True,size=9.65)
    word(239,78,'Wall time (s)',grey,False,'r',84)
    rect(1,85,9,8,blue);word(14,93,'Global placement',grey,limit=112)
    rect(131,85,9,8,'#F4CEA2');word(144,93,'Other stages',grey,limit=95)
    for i,(key,label)in enumerate([('ext-cpu','CPU'),('fold','CUDA'),('graph','+ Graph')]):
        r=rows[key];t=float(r['wall_s']);g=float(r['global_stage_s'])
        y=101+21*i;x=55;k=11.25
        rect(x,y,g*k,15,blue);rect(x+g*k,y,(t-g)*k,15,'#F4CEA2')
        word(1,y+11,label,ink,False,'l',53)
        word(x+g*k/2,y+11,f'{g:.2f}','#FFFFFF',True,'c',g*k)
        word(239,y+11,f'{t:.2f}',ink,True,'r',33)
    v.showPage();v.save()
if __name__=='__main__':render(HERE/'figures')
