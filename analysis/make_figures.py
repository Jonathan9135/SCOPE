#!/usr/bin/env python3
"""Typeset the article's quantitative vector figures from data/figures.json."""
from pathlib import Path
import json,math
import reportlab
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
for name,file in [('Regular','Vera.ttf'),('Bold','VeraBd.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(Path(reportlab.__file__).parent/'fonts'/file)))
from reportlab.lib.colors import HexColor, Color
P=Path(__file__).resolve().parent
D=json.loads((P/'data/figures.json').read_text())
F=P/'figures'; F.mkdir(exist_ok=True)
ink='#172838'; gray='#4B6274'; edges='#C8D5DD'; sea='#006D72'; warm='#AE4528'; deep='#214E80'
def start(file,w,h):
    global c,artw
    artw=w
    c=canvas.Canvas(str(F/(file+'.pdf')),pagesize=(w,h),invariant=True,initialFontName='Regular',pageCompression=1)
    c.setTitle(file.capitalize());c.setAuthor('Authors')
    c.setLineCap(1);c.setLineJoin(1)
def text(x,y,v,size=8,clr=ink,font='Helvetica',side='l'):
    c.setFillColor(HexColor(clr));c.setFont('Regular' if font=='Helvetica'else 'Bold',max(9.6, size*1.22) if artw<500 else max(9.4,size*1.19))
    {'l':c.drawString,'c':c.drawCentredString,'r':c.drawRightString}[side](x,y,str(v))
def bold(x,y,v,size=8,clr=ink,side='l'):
    text(x,y,v,size,clr,'Helvetica-Bold',side)
def rule(x,y,a,b,cl=edges,w=.5):
    c.setStrokeColor(HexColor(cl));c.setLineWidth(w);c.line(x,y,a,b)
def block(x,y,w,h,col,border=None,sz=.5):
    if border:c.setStrokeColor(HexColor(border));c.setLineWidth(sz)
    if col:c.setFillColor(HexColor(col)if isinstance(col,str)else col)
    c.rect(x,y,w,h,stroke=int(bool(border)),fill=int(bool(col)))
def circle(x,y,r,col,out=None,w=.5):
    c.setFillColor(HexColor(col));c.setStrokeColor(HexColor(out or col));c.setLineWidth(w)
    c.circle(x,y,r,fill=1,stroke=int(bool(out)))
def raster(a,x,y,w,h,step,amplify=False):
    block(x,y,w*step,h*step,'#F4F7F8')
    for j,v in enumerate(a):
        if v:
            k=(.38+.62*v/255)if amplify else v/255
            tone=Color(1-k*.94,1-k*.88,1-k*.76)
            block(x+step*(j%w),y+step*(h-1-j//w),step+.01,step+.01,tone)
    block(x,y,w*step,h*step,None,edges,.4)
def geometry():
    start('geometry',250,146)
    bold(1,132,'Warp');bold(40,132,'Local column')
    for j in range(15):
        x=40+14*j
        text(x+7,119,j,7.6,gray,side='c')
        rule(x,29.5,x,115,edges,.32)
    rule(249.4,29.5,249.4,115,edges,.32)
    for i in range(6):
        y=103-14.5*i
        anc=i in (0,2,4,5)
        x=40+28*i
        bold(10,y+1.7,i,8,sea if anc else gray,'c')
        if anc:bold(22,y+1.7,'A',7,sea)
        block(x+.45,y,69.1,10.6,sea if anc else '#D8E3EE')
        for j in range(1,5):rule(x+j*14,y+.2,x+j*14,y+10.4,'#FFFFFF',.52)
    for j in (1,5,9,14):
        x=47+14*j
        rule(x,22,x,115,warm,.88)
        for i in range(6):
            if 2*i<=j<2*i+5:circle(x,108.3-14.5*i,3.5,warm,'#FFFFFF',.9)
        bold(x,12,j,7.45,warm,'c')
    block(1,2.1,8,6.2,sea);text(12,1.7,'Anchor',7.6)
    block(65,2.1,8,6.2,'#D8E3EE');text(76,1.7,'Other warp',7.6)
    circle(157,5.2,3.4,warm);text(164,1.7,'Witness column',7.6)
    c.save()
SHIFT=json.loads((P/'data/shift.json').read_text())
def two_shifts():
    start('shift',252,162)
    bold(2,149,'Shift');bold(72,149,'Site 4, enlarged')
    bold(211,149,'Claims',8,ink,'c')
    for j,d in enumerate(SHIFT['examples']):
        q=6+(-1 if j==0 else 1)
        y=104-44*j
        rule(1,y+39.5,251,y+39.5)
        text(1.4,y+15,d['direction'].capitalize(),8.15,ink)
        s=1.21
        raster(d['image'],30,y+1,28,28,s)
        block(30,y+1+19*s,15*s,5*s,None,warm,1)
        dx=6.44;ox=72;oy=y+2
        raster(d['strip'],ox,oy,15,5,dx,True)
        for h in range(1,15):rule(ox+h*dx,oy,ox+h*dx,oy+5*dx,'#C5D5DB',.21)
        for h in range(1,5):rule(ox,oy+h*dx,ox+15*dx,oy+h*dx,'#C5D5DB',.21)
        block(ox+dx*4,oy,dx*3,dx*5,None,sea,1.08)
        block(ox+dx*q+.57,oy+.57,dx-1.14,dx-1.14,warm)
        for t,k in enumerate(d['order'][:3]):
            x=188+t*23
            if t:rule(x-16,y+21,x-7,y+21,gray,.66)
            circle(x,y+21,7,(sea if t==2 else '#EBF0F4'))
            bold(x,y+17.6,k,8.7,'#FFFFFF' if t==2 else ink,'c')
        text(211,y+3.5,'Mask  '+d['mask'],7.5,gray,side='c')
    rule(1,54.5,251,54.5,ink,.65)
    for x,t in ((2,'Third ID'),(130,'Left shift'),(244,'Right shift')):
        bold(x,42.8,t,8.1,ink,'l' if x==2 else 'r')
    rule(1,38,251,38)
    for t,(word,idx)in enumerate([('hit',1),('miss',3)]):
        y=25-t*17
        text(2,y,'Warp '+str(idx),8.5,ink)
        for j,d in enumerate(SHIFT['examples']):
            x=130+114*j
            label=format(d[word],',')
            if d[word]<d['miss'if t==0 else 'hit']:
                block(x-48,y-3.7,52,13.8,'#E5F4F0')
                bold(x,y,label,8.8,sea,'r')
            else:text(x,y,label,8.6,ink,side='r')
    rule(1,1.3,251,1.3)
    c.save()

geometry()
two_shifts()
