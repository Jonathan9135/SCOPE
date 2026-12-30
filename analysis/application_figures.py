"""Rebuild all three vector drawings from the archived image results, using ReportLab."""
import argparse,json
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import reportlab
HERE=Path(__file__).resolve().parent
INK='#142F4A'; DARK='#38526A'; BLUE='#1467A2'; PALE='#E2F0FB'
AMBER='#A34811'; SAND='#FBE8D6'; GREEN='#007564'; MINT='#DFF3ED'; LINE='#AEC3D4'; LIGHT='#E2EAF1'
def make(out,source,locale=None):
    out.mkdir(exist_ok=True,parents=True)
    s=json.loads(source.read_bytes())
    z=json.loads(locale.read_bytes()) if locale else {}
    for name,base in [('Scp','Vera.ttf'),('ScpB','VeraBd.ttf')]:
        fm.registerFont(TTFont(name,str(Path(reportlab.__file__).parent/'fonts'/base)))
    if z:
        for name,base in [('Cjk','STHeiti Light.ttc'),('CjkB','STHeiti Medium.ttc')]:
            fm.registerFont(TTFont(name,str(Path('/System/Library/Fonts')/base),subfontIndex=1))
    width=240
    def canvas(name,height,title):
        v=Canvas(str(out/name),pagesize=(width,height),pageCompression=1,invariant=1,initialFontName='Scp')
        v.setTitle(title)
        v.setCreator("SCOPE")
        v.setAuthor('Anonymous')
        return v
    def word(x,t,english,size=9.6,em=False,color=INK,align='left',limit=240):
        v=z.get(english,english)
        f=('Scp'if not z or v.isascii() or v.endswith('×') else'Cjk')+('B'if em else '')
        dx=fm.stringWidth(v,f,size)
        assert dx<=limit+.05,(v,dx,limit)
        x-=dx*{'left':0,'right':1,'center':.5}[align]
        assert x>=-.02 and x+dx<=width+.02 and 0<t<=height-1,(x,dx,t)
        c.setFont(f,size);c.setFillColor(HexColor(color));c.drawString(x,height-t,v)
    def rect(x,t,w,h,color):
        c.setFillColor(HexColor(color))
        c.rect(x,height-t-h,w,h,stroke=0,fill=1)
    def line(x,t,xx,tt,color=LINE,w=.8,dash=None):
        c.setLineWidth(w);c.setStrokeColor(HexColor(color))
        if dash:c.setDash(*dash)
        c.line(x,height-t,xx,height-tt)
        c.setDash()
    # Aggregate tick ratios within three disjoint or explicitly inclusive rows.
    import csv
    with (source.parent/'site_patterns.csv').open() as inp:
        rows=list(csv.DictReader(inp))
    faster=[r for r in rows if int(r['fixed'])<int(r['muted'])]
    good=sum(int(r['sites'])for r in faster)
    total=s['matched_sites']
    def ticks(k):return sum(int(r[k])*int(r['sites'])for r in faster)
    assert total==240000 and good==20106
    assert ticks('muted')-ticks('fixed')==s['arms']['muted']['ticks']-s['arms']['fixed']['ticks']
    assert all(int(r['fixed'])<=int(r['muted'])for r in rows)
    height=74
    pair=json.loads((source.parent/'sevens.json').read_bytes())
    height=88
    c=canvas('slack.pdf',height,'Equal local penalties and different image budgets')
    def point(v):return 52+(v-5390)*139/1950
    mark=point(6656)
    word(1,9,'Test ID',9.4,True,INK)
    word(mark,9,'Extra cost 6,656',9.45,True,INK,'center')
    word(239,9,'Result',9.4,True,INK,'right')
    line(1,14,239,14)
    for j,row in enumerate(pair):
        assert row['extra']==6656 and row['image']==(111,124)[j]
        x0,x1=(point(row[k]) for k in ('allowance_lo','allowance_hi'))
        h=20+j*35
        pass0=row['verdict']=='pass'
        col=BLUE if pass0 else AMBER
        assert (x0>mark)==(x1>mark)==pass0
        # Original test intensities as vector cells in a 28 by 28 plot.
        for k,pix in enumerate(row['values']):
            if not pix:continue
            c.setFillColorRGB(*(1-pix/255*(1-v)for v in (.073,.173,.26)))
            c.rect(.5+1.01*(k%28),height-h-1.01*(k//28+1),1.035,1.035,stroke=0,fill=1)
        word(29,h+17,str(row['image']),9.8,True,INK,limit=22)
        line(53,h+19,192,h+19,LINE,1)
        line(x0,h+19,x1,h+19,col,3)
        for x in (x0,x1):line(x,h+15,x,h+23,col,1.25)
        label=f"{row['allowance_lo']:,}\u2013{row['allowance_hi']:,}"
        label_x=(x0+x1)/2+(3 if j else 0)
        font='Scp'
        size=9.45
        z0=fm.stringWidth(label,font,size)
        assert (label_x-z0/2>mark+1 if j else label_x+z0/2<mark-1)
        c.setFont(font,size);c.setFillColor(HexColor(col));c.drawString(label_x-z0/2,height-h-10,label)
        word(239,h+17,'Pass'if pass0 else 'Miss',9.8,True,col,'right')
    line(mark,16,mark,85,INK,1.05,(2,1.5))
    c.showPage();c.save()
    height=118
    c=canvas('schedule.pdf',height,'Scheduling classifier loads and convolution')
    def job(x,y,w,name,fill,ink):
        rect(x,y,w,17,fill)
        word(x+w/2,y+12,name,9.4,True,ink,'center',w-3)
    for y,serial in [(0,True),(60,False)]:
        word(1,9+y,'Serial' if serial else 'Overlap',9.65,True)
        word(1,26+y,'W9',9.4,False,DARK,limit=32)
        word(1,49+y,'W0-8',9.4,False,DARK,limit=32)
        start=36
        job(start,y+14,71,'Weights',PALE,BLUE)
        conv=112 if serial else start
        join=conv+85
        job(conv,y+37,82,'Conv. + pool',MINT,GREEN)
        line(join,y+13,join,y+55,INK,.9)
        word(join,y+9,'Join',9.4,False,INK,'center',40)
        job(join+3,y+25.5,38,'FC',SAND,AMBER)
        if serial:
            line(109.5,y+13,109.5,y+55,INK,.9)
            word(109.5,y+9,'Barrier',9.4,False,INK,'center',54)
            line(111,y+22,join-2,y+22,LINE,.8,(2.3,2))
        else:
            line(107,y+22,join-2,y+22,LINE,.8,(2.3,2))
            line(join+41,y+34,238,y+34,LINE,.8,(2.3,2))
        if serial:line(1,58,239,58,LIGHT,.65)
    c.showPage();c.save()
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=HERE/'figures')
    parser.add_argument('--locale',type=Path)
    v=parser.parse_args()
    make(v.out,HERE/'data/application/statistics.json',v.locale)
