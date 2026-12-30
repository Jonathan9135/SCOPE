#!/usr/bin/env python3
"""Generate SCOPE manuscript figures from checked image crops and tables."""
from pathlib import Path
from reportlab.graphics.shapes import Drawing,Rect,Line,Polygon,String,Circle,Path as VPath
from reportlab.graphics import renderPDF,renderSVG
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.lib.colors import HexColor as C
import argparse,math,csv,json,hashlib,re

import reportlab
from xml.sax.saxutils import escape
P=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('out',type=Path,nargs='?',default=P/'figures')
parser.add_argument('--locale',type=Path)
parser.add_argument('--preview',action='store_true')
args=parser.parse_args()
args.out.mkdir(exist_ok=True,parents=True)
lang=json.loads(args.locale.read_text()) if args.locale else {}
for n,f,alt in [('Scope','Arial.ttf','Vera.ttf'),('ScopeB','Arial Bold.ttf','VeraBd.ttf')]:
    font=Path('/System/Library/Fonts/Supplemental')/f
    if not font.exists():font=Path(reportlab.__file__).parent/'fonts'/alt
    fm.registerFont(TTFont(n,str(font)))
if lang:
    for n,f in [('Han','STHeiti Light.ttc'),('HanB','STHeiti Medium.ttc')]:
        fm.registerFont(TTFont(n,str(Path('/System/Library/Fonts')/f)))
ink='#142F4A';sub='#4B647D';blue='#1467A2';pale='#E2F0FB';orange='#BA561A';sand='#FBE8D6'
teal='#007564';mint='#DFF3ED';gray='#EAF0F5';edge='#B7CADD';white='#FFFFFF';fog='#F6F9FC'
digits=P/'data/digits.json'
assert hashlib.sha256(digits.read_bytes()).hexdigest()=='7145ebe5f3c056272e5040adaa9463efde95d930b3dc0cebaa56545d54ad6a0b'
mnist=json.loads(digits.read_bytes())
assert mnist['site']==4
labels=set()
def start(w,h):
    global W,H,g
    W,H=w,h
    g=Drawing(w,h)
    r(0,0,W,H)
def r(x,y,w,h,fill=white,stroke=None,rad=0,sw=1.3):
    g.add(Rect(x,H-y-h,w,h,rx=rad,ry=rad,fillColor=C(fill)if fill else None,strokeColor=C(stroke)if stroke else None,strokeWidth=sw))
def t(x,y,s,size=18,k=ink,b=0,a='middle',limit=None):
    s=str(s)
    if re.search('[a-zA-Z]{2,}',s):labels.add(s)
    s=lang.get(s,s)
    font=('Han' if any(ord(i)>1024 for i in s) and lang else 'Scope')+('B' if b else '')
    floor=29.2 if W==760 else 23.1 if W==1260 else 22.3
    z=max(size,floor)
    if limit and fm.stringWidth(s,font,z)>limit+.1:print('check label',s,int(fm.stringWidth(s,font,z)),limit)
    width=fm.stringWidth(s,font,z)
    left=x-{'middle':.5,'start':0,'end':1}[a]*width
    assert left>=-.1 and left+width<=W+.1 and y-z*.65>=0 and y+z*.5<H,(s,x,y,z)
    g.add(String(x,H-y-z*.34,s,fontName=font,fontSize=z,textAnchor=a,fillColor=C(k)))
def line(x,y,x2,y2,k=sub,w=1.6,dash=False):
    g.add(Line(x,H-y,x2,H-y2,strokeColor=C(k),strokeWidth=w,strokeDashArray=[6,4]if dash else None))
def arrow(x,y,u,v,k=sub,dash=False):
    a=math.atan2(v-y,u-x);c=math.cos(a);s=math.sin(a)
    X=u-9*c;Y=v-9*s
    line(x,y,X,Y,k,1.85,dash)
    g.add(Polygon([u,H-v,X-4*s,H-Y-4*c,X+4*s,H-Y+4*c],fillColor=C(k),strokeColor=None))
def circle(x,y,radius,k):
    g.add(Circle(x,H-y,radius,fillColor=C(k),strokeColor=None))
def box(x,y,w,h,s,fill=pale,k=blue,size=19):
    r(x,y,w,h,fill,k,1.8,1.45)
    t(x+w/2,y+h/2,s,size,k,1,limit=w-12)
def header(x,xend,title):
    t(x,25,title,24,ink,1,'start',xend-x)
    line(x,51,xend,51,ink,1.65)
def save(name):
    f=args.out/name
    # Select an embedded default in the short-lived drawing context too.
    old_font=renderPDF.STATE_DEFAULTS['fontName']
    try:
        renderPDF.STATE_DEFAULTS['fontName']='Scope'
        renderPDF.drawToFile(g,str(f)+'.pdf',invariant=True,initialFontName='Scope')
    finally:
        renderPDF.STATE_DEFAULTS['fontName']=old_font
    if args.preview:
        renderSVG.drawToFile(g,str(f)+'.svg')
        p=f.with_suffix('.svg')
        s=p.read_text()
        title,desc={
            'SCOPE-7':('SCOPE on a handwritten seven',
                       'The numeral and windows are schematic. At site 19 of MNIST test image 0, four of 15 pixels are nonzero. Promoting W1 over W3 reduces the launch from 13,573 to 11,909 RTL ticks. The image meets its target in both cases.'),
            'MNIST':('The same hint on two handwritten digits',
                     'The same hint 111 starts both MNIST examples with W2 at site 4. For digit 1, the two nonzero pixels are outside the overlap. Reply 0 gives W2, W5, W3, W0, W1, W4. For digit 6, both pixels are inside. Reply 1 gives W2, W1, W5, W3, W0, W4. The first three warps are active in each row.'),
            'Validation':('Three receiver implementations',
                          'SCOPE and four-bit static scheduling pass all 3,068 comparisons. Muting the reply causes 511 violations, including 426 on 1,120 selected original sites.')
        }[name]
        s=s.replace('<title>...</title>', '<title>'+escape(lang.get(title,title))+'</title>')
        s=s.replace('<desc>...</desc>', '<desc>'+escape(lang.get(desc,desc))+'</desc>')
        s=s.replace(' transform=""','')
        for n in ['HanB','Han','ScopeB','Scope']:
            family='PingFang SC, Microsoft YaHei, sans-serif'if n.startswith('Han')else 'Arial, sans-serif'
            s=s.replace('font-family: '+n+';', 'font-family: '+family+';'+(' font-weight: bold;' if n.endswith('B') else ''))
        p.write_text(s)
        import pypdfium2 as pdf
        doc=pdf.PdfDocument(str(f)+'.pdf')
        for size,tag in [(3840,'-4K'),(1200,'-preview')]:
            doc[0].render(scale=size/W).to_pil().save(str(f)+tag+'.png')
        print(name,'PDF / SVG / PNG')
def chip(x,y,v,fg,bg,w=33,h=33):
    r(x,y,w,h,bg,fg,1,1.3)
    t(x+w/2,y+h/2,v,19,fg,1)

def stroke(points,colour,weight):
    """Draw a polyline with optional cubic segments in top-down coordinates."""
    path=VPath(fillColor=None,strokeColor=C(colour),strokeWidth=weight,
               strokeLineCap=1,strokeLineJoin=1)
    x,y=points[0]
    path.moveTo(x,H-y)
    for pt in points[1:]:
        if len(pt)==6:
            a,b,c,d,x,y=pt
            path.curveTo(a,H-b,c,H-d,x,H-y)
        else:
            path.lineTo(pt[0],H-pt[1])
    g.add(path)

def fill_shape(points,colour):
    coords=[v for x,y in points for v in (x,H-y)]
    g.add(Polygon(coords,strokeColor=None,fillColor=C(colour)))

def sample_pair(q,cy):
    """Locate the 5-by-5 record on the original 28-by-28 grid and enlarge it at left."""
    pixels=q['image']
    assert len(pixels)==784
    col,row=12*(mnist['site']%2)+4,2*(mnist['site']//2)
    assert (col,row)==(4,4)
    size=128
    step=size/28
    left,top=153,cy-size/2
    x0,y0=left+step*col,top+step*row
    a,b=10,cy-55
    cell=22
    width=5*cell
    bg='#F9FBFD'
    border='#BDCEDC'
    grid='#E8EEF4'
    r(left,top,size,size,bg,border,0,1.1)
    for i in range(1,28):
        line(left,top+step*i,left+size,top+step*i,grid,.5)
        line(left+step*i,top,left+step*i,top+size,grid,.5)
    # Keep every occupied pixel at its source location. Use a blue intensity scale
    # outside W2 and the same binary encoding as the inset inside W2.
    for i,value in enumerate(pixels):
        y,x=divmod(i,28)
        if not value or (col<=x<col+5 and row<=y<row+5):
            continue
        alpha=.14+.86*value/255
        tone='#'+''.join('%02X'%round((1-alpha)*int(bg[n:n+2],16)+alpha*int(ink[n:n+2],16))
                         for n in (1,3,5))
        r(left+step*x,top+step*y,step+.02,step+.02,tone)
    fill_shape([(a+width,b),(x0,y0),(x0,y0+step*5),(a+width,b+width)],'#F1F5F9')
    line(a+width,b,x0,y0,'#93AABD',1.1)
    line(a+width,b+width,x0,y0+step*5,'#93AABD',1.1)
    r(a,b,5*cell,5*cell,'#EBF1F7')
    r(a,b,3*cell,5*cell,'#FDEDD8')
    occupied=[(x,y) for y in range(5) for x in range(5) if pixels[28*(row+y)+col+x]]
    assert len(occupied)==2 and sum(x<3 for x,y in occupied)==2*q['response']
    for x,y in occupied:
        colour=teal if x<3 else blue
        r(a+cell*x,b+cell*y,cell,cell,colour)
        r(x0+step*x,y0+step*y,step,step,colour)
    for i in range(1,5):
        line(a+i*cell,b,a+i*cell,b+5*cell,white,1.7)
        line(a,b+i*cell,a+5*cell,b+i*cell,white,1.7)
    r(x0,y0,5*step,5*step,None,'#BC641F',0,1.4)
    r(a,b,5*cell,5*cell,None,'#B1C6D9',0,1.25)
    r(a,b,3*cell,5*cell,None,'#BC641F',0,1.7)

def digit_pair():
    """One fixed W2 test, two observed replies and the complete measured grant orders."""
    start(760,348)
    assert [im['idx'] for im in mnist['images']]==[5156,6764]
    for a,b,title in [(8,282,'(a)  W2 and W1'),(315,752,'(b)  Warp IDs for hint 111')]:
        t(a,20,title,24,ink,1,'start',b-a)
        line(a,43,b,43,sub,1.5)
    for j,q in enumerate(mnist['images']):
        order=q['order']
        assert q['word']==7 and q['response']==j and order[0]=='2'
        assert sorted(order)==list('012345')
        active=[int(q['mask'][int(w)]) for w in order]
        assert active==[1,1,1,0,0,0]
        y=(120,270)[j]
        sample_pair(q,y)
        k=(blue,teal)[j]
        stroke([(354,195),(420,195,391,y,449,y),(492,y)],k,2.5)
        fill_shape([(487,y-5),(499,y),(487,y+5)],k)
        circle(449,y,20,k)
        t(449,y,q['response'],23,white,1)
        t(438,y+(-43 if j==0 else 43),('Miss','Hit')[j],22,k,1)
        for n,w in enumerate(order[1:]):
            x=509+49*n
            live=active[n+1]
            fill=(teal if w=='1' else blue) if live else '#F0F3F6'
            r(x,y-23,45,46,fill,None,1.3)
            t(x+22.5,y,w,22,white if live else sub,live)
    for a,b,label in [(509,599,'Active'),(611,750,'Blank')]:
        for y,d in [(156,6),(234,-6)]:
            stroke([(a,y),(a,y+d),(b,y+d),(b,y)],'#A7BDCE',1.2)
        t((a+b)/2,195,label,22,sub)
    circle(350,195,31,ink)
    t(350,195,'W2',29.3,white,1)
    save('MNIST')
digit_pair()

def seven():
    path=P/'data/seven.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='a7d346f90a25d4dff00b9b0bafc1c3aba29627aed004839be97c10bad5b85fce'
    d=json.loads(path.read_bytes())
    assert d['site']=='19' and d['mask']=='111000'and d['word']=='6' and d['reply']=='1'
    assert sum(d['strip'][15*j+4+i] for j in range(5) for i in range(3)) == 4
    assert (d['fixed_order'],d['muted_order'],d['static_order'])==('021345','023145','012345')
    assert int(d['fixed']) == int(d['static']) == 11909 and int(d['muted']) - int(d['fixed']) == 1664
    start(1260,448)
    header(12,344,'(a)  MNIST convolution')
    header(386,867,'(b)  SCOPE warp scheduler')
    header(908,1246,'(c)  Launch time in ticks')
    # The numeral is the schematic from the earlier architecture overview.
    r(21,82,140,140,fog,edge)
    for i in range(1,28):
        line(21+i*5,82,21+i*5,222,'#CDDBE9',.7)
        line(21,82+5*i,161,82+5*i,'#CDDBE9',.7)
    pattern=['11111111','11111111','00000111','00000110','00001100','00011100','00011000','00111000','00110000','01110000','01100000']
    for j,row in enumerate(pattern):
        for i,v in enumerate(row):
            if v=='1':r(51+10*i,97+10*j,10.2,10.2,ink)
    # Highlight the window without cutting a gap in the schematic stroke.
    for j in range(5):
        for i in range(5):
            occupied=pattern[(15+j)//2][(6+i)//2]=='1'
            r(81+5*i,172+5*j,5.05,5.05,orange if occupied else sand)
    r(81,172,25,25,None,orange,0,2)
    arrow(168,153,209,153,blue)
    for a in range(3):
        x=213+a*18;y=129-a*15
        r(x,y,90,90,white,blue,0,1.1)
        for j in range(5):
            for i in range(5):
                r(x+18*i+.7,y+j*18+.7,16.7,16.7,pale if a!=2 or i>2 else sand)
        for i in range(1,5):
            line(x+18*i,y,x+18*i,y+90,blue,1)
            line(x,y+18*i,x+90,y+18*i,blue,1)
    t(93,246,'28 × 28',19,ink,1,limit=162)
    t(275,246,'5 × 5',19,ink,1,limit=148)
    line(13,272,344,272,edge,1.2)
    t(178,298,'Active warps at site 19',19,ink,1,limit=326)
    for i,a in enumerate(d['mask']):
        x=17+i*55
        r(x,321,49,40,blue if a=='1'else gray,None,1.3)
        t(x+24.5,341,'W'+str(i),18,white if a=='1'else sub,1)
    arrow(348,341,382,341,blue,True)
    r(386,72,481,304,fog,blue,4,1.5)
    t(400,105,'Hint',18,ink,1,'start',56)
    for i,v in enumerate(format(int(d['word']),'03b')):chip(461+i*31,90,v,blue,pale,27,30)
    arrow(556,105,587,105,blue)
    box(590,86,90,38,'Row 6',white,blue,18)
    arrow(683,105,714,105,blue)
    box(716,86,132,38,'W0, W2',pale,blue,18)
    line(404,140,849,140,edge,1.2)
    # The highlighted 5 x 5 record comes from test index 0, not the icon.
    x=406;y=158
    for j in range(5):
        for i in range(5):
            val=d['strip'][15*j+4+i]
            r(x+17*i,y+17*j,17,17,(orange if val else sand) if i<3 else (blue if val else gray),white,0,1.65)
    r(x,y,51,85,None,orange,0,1.4)
    arrow(499,201,534,201,orange)
    t(599,175,'15 pixels',17.5,orange,1,limit=145)
    box(538,187,122,37,'Any hit?',sand,orange,17.5)
    arrow(666,205,701,205,teal)
    box(703,185,145,41,'W1 active',mint,teal,19)
    t(456,262,'W2 data',17,sub,1,limit=108)
    t(775,260,'Reply 1',17,teal,1,limit=144)
    line(405,281,849,281,edge,1.2)
    t(406,329,'Order',18,ink,1,'start',108)
    for i,v in enumerate(d['fixed_order']):
        px=529+i*54
        c=teal if i==2 else blue if i<2 else sub
        r(px,308,48,42,c if i<3 else gray,None,1.3)
        t(px+24,329,'W'+v,18,white if i<3 else sub,1)
    arrow(871,205,903,205,teal,True)
    startx=913;width=320
    maxcost=15000
    bound=int(d['lo'])*102//100
    limit=startx+width*bound/maxcost
    assert bound==12147 and d['lo']==d['hi']
    for j,(label,arm,color)in enumerate([('3 bits, muted','muted',orange),('3 bits, SCOPE','fixed',teal),('4 bits, static','static',blue)]):
        y=94+85*j
        t(912,y,label,19,ink,1,'start',220)
        t(1240,y,format(int(d[arm]),','),21,color,1,'end')
        r(startx,y+21,width,21,gray)
        r(startx,y+21,width*int(d[arm])/maxcost,21,color)
        line(limit,y+13,limit,y+51,ink,1.6,True)
    line(limit,314,limit,331,ink,1.6)
    t(1075,350,'2% limit = 12,147 ticks',19,sub,1,limit=336)
    line(13,393,1246,393,edge,1.6)
    t(177,422,'Three-bit launch hint',21,blue,1,limit=325)
    arrow(356,422,427,422,sub,True)
    t(628,422,'One fixed overlap test',21,ink,1,limit=391)
    arrow(830,422,901,422,teal,True)
    t(1077,422,'1,664 fewer than muted',21,teal,1,limit=342)
    save('SCOPE-7')
seven()
