#!/usr/bin/env python3
"""MNIST test images 5156 and 6764 at site 4. Timings come from whole/digit_service/slices.csv."""
from pathlib import Path
import csv,hashlib
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import reportlab
for n,file in [('Regular','Vera.ttf'),('Bold','VeraBd.ttf')]:
    pdfmetrics.registerFont(TTFont(n,str(Path(reportlab.__file__).parent/'fonts'/file)))
P=Path(__file__).resolve().parent
src=P/'data/service.csv'
assert hashlib.sha256(src.read_bytes()).hexdigest()=='fa9c0f50a1ce45d73e98dca9eaf74c3b0aee2313445a6550c6f1ef13d27459f2'
rows=list(csv.DictReader(src.open()))
assert len(rows)==205
ink='#172838';gray='#4B6274';edges='#C8D5DD';sea='#006D72';warm='#AE4528'
c=canvas.Canvas(str(P/'figures/service.pdf'),pagesize=(255,141),invariant=True,initialFontName='Regular')
c.setTitle('MNIST site 4 - cost of postponing the last active warp')
c.setAuthor('Authors')
def label(x,y,v,size=7,align='c',color=ink,bold=False):
    c.setFillColor(HexColor(color));c.setFont('Bold' if bold else 'Regular',max(9.8,size*1.27))
    {'c':c.drawCentredString,'l':c.drawString,'r':c.drawRightString}[align](x,y,str(v))
def line(x,y,u,v,color=edges,w=.45):
    c.setStrokeColor(HexColor(color));c.setLineWidth(w);c.line(x,y,u,v)
def dot(x,y,color):
    c.setFillColor(HexColor(color));c.circle(x,y,1.45,stroke=0,fill=1)
label(1,130,'Penalty for a late active warp (RTL ticks)',8,'l',ink,True)
def yy(z):return 29+z*71/1700
for i,(left,axis,other,fixed,clr) in enumerate([(34,'x','y',544,warm),(150,'y','x',2592,sea)]):
    x=lambda v:left+90*(v-544)/2048
    sub=sorted((int(r[axis]),int(r['gap']))for r in rows if int(r[other])==fixed and (int(r[axis])-544)%128==0)
    assert len(sub)==17
    label(left+45,110,('(a) Fifth at 544','(b) Fourth at 2,592')[i],7.2,'c',ink,True)
    for y in (0,800,1600):
        line(left,yy(y),left+90,yy(y))
        if not i:label(left-4,yy(y)-2.3,format(y,','),6.7,'r',gray)
    for v in (544,1568,2592):
        label(x(v),17,format(v,','),6.6,'c',gray)
        line(x(v),yy(0),x(v),yy(0)-2.5,gray)
    label(left+45,4,('Fourth burst (ticks)','Fifth burst (ticks)')[i],7.1)
    for (a,v),(b,w)in zip(sub,sub[1:]):line(x(a),yy(v),x(b),yy(w),clr,1.3)
    for a,v in sub:dot(x(a),yy(v),clr)
    if i==0:
        label(x(1420),86,'+1,664',7.5,'c',clr,True)
        line(x(1910),88,x(2464),yy(1664)-2,clr,.7)
        label(x(901),40,'0',7.3,'c',clr,True)
    else:
        label(x(2280),51,'+1',7.4,'c',clr,True)
        line(x(2318),48,x(2560),yy(1)+3,clr,.7)
c.save()
