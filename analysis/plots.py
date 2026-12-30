"""Regenerate the two single-column vector plots from the bundled RTL measurements.

Usage: python3 -B plots.py [output_directory]
Requires ReportLab with its bundled Bitstream Vera fonts. No network access.
"""
from pathlib import Path
import csv
import gzip
import sys
import reportlab
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

assert __debug__, 'Run with assertions enabled'
root = Path(__file__).resolve().parent
data = root / 'data'
fonts = Path(reportlab.__file__).parent / 'fonts'
for face, file in [('Reg', 'Vera.ttf'), ('Bold', 'VeraBd.ttf')]:
    fm.registerFont(TTFont(face, str(fonts / file)))

W = 240
ink, gray, rule = '#142F4A', '#3E5971', '#B7CEDC'
blue, ice, teal, mint = '#116AA5', '#DFEEFA', '#007364', '#DCF3EB'
amber, sand, white = '#9B4818', '#FCE9D4', '#FFFFFF'

class Plot:
    """Draw in PostScript points from the top left, at final column width."""
    def __init__(self, path, height, title):
        self.H = height
        self.c = Canvas(str(path), pagesize=(W, height), initialFontName='Reg',
                        pageCompression=1, invariant=1)
        self.c.setTitle(title)
        self.c.setAuthor('Anonymous')
        self.c.setCreator('SCOPE')
        self.c.setLineCap(0)
        self.boxes = []

    def line(self, x, y, u, v, color=rule, width=.6, dash=None):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(width)
        self.c.setDash(dash or [])
        self.c.line(x, self.H-y, u, self.H-v)

    def rect(self, x, y, width, height, color):
        assert x >= 0 and width > 0 and x+width <= W+.001
        assert y >= 0 and height > 0 and y+height <= self.H
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, self.H-y-height, width, height, fill=1, stroke=0)

    def label(self, x, y, s, color=ink, bold=False, align='l', size=9.4):
        face = 'Bold' if bold else 'Reg'
        assert size >= 9.2
        assert all(fm.getFont(face).face.charToGlyph.get(ord(k)) for k in s), s
        n = fm.stringWidth(s, face, size)
        left = x - n * dict(l=0, c=.5, r=1)[align]
        top, bottom = y-.77*size, y+.21*size
        assert -.001 <= left and left+n <= W+.001 and 0 <= top <= bottom <= self.H, s
        for l, t, r, b, word in self.boxes:
            assert left >= r or left+n <= l or top >= b or bottom <= t, (word, s)
        self.boxes.append((left, top, left+n, bottom, s))
        self.c.setFillColor(HexColor(color))
        self.c.setFont(face, size)
        self.c.drawString(left, self.H-y, s)

    def head(self, y, name, metric, color=teal):
        self.label(.5, y, name, ink, True, size=9.65)
        self.label(W-1, y, metric, color, True, 'r', 9.65)

    def save(self):
        self.c.showPage()
        self.c.save()

def application(dest):
    # Keep paired site totals, image counts and the analytic bound distinct.
    p = data/'application'
    by_image = [[0, 0, 0] for i in range(10000)]
    n = muted = feedback = 0
    with gzip.open(p/'sites.csv.gz', 'rt', newline='') as f:
        for i, row in enumerate(csv.DictReader(f)):
            image, site = int(row['image']), int(row['site'])
            assert (image, site) == divmod(i, 24)
            m, a, lo = [int(row[k]) for k in ('muted', 'fixed', 'lo')]
            assert m >= a >= lo and int(row['static']) == a
            for j, val in enumerate([m, a, lo]):
                by_image[image][j] += val
            if m > a:
                n += 1
                muted += m
                feedback += a
    assert (i+1, n, muted, feedback) == (240000, 20106, 273175065, 239440639)
    counts, wins = [0]*10, [0]*10
    with (p/'images.csv').open(newline='') as f:
        for i, row in enumerate(csv.DictReader(f)):
            assert i == int(row['image'])
            assert by_image[i] == [int(row[k]) for k in ('muted', 'fixed', 'lo')]
            d = int(row['label'])
            counts[d] += 1
            wins[d] += by_image[i][0] > by_image[i][1]
    assert counts == [980,1135,1032,1010,982,892,958,1028,974,1009]
    assert wins == [616,1078,632,730,707,593,600,922,665,872]
    M, F, L = map(sum, zip(*by_image))
    saving, bound = M-F, M-L
    assert saving == muted-feedback == 33734426 and bound == 34918300
    pooled = sum(wins) / sum(counts)
    # Round the certified lower bound downward.
    floor_percent = 10000*saving//bound
    assert (sum(wins), floor_percent) == (7415, 9660)
    assert (f'{muted/feedback:.4f}', f'{M/F:.4f}') == ('1.1409', '1.0096')

    g = Plot(dest/'application.pdf', 167, 'SCOPE on the MNIST test set')
    g.head(8.5, f'(a)  {n:,} faster sites', f'{muted/feedback:.4f}×')
    start = 41
    for y, name, value, color in [(14, 'Muted', muted, blue), (31, 'SCOPE', feedback, teal)]:
        width = (W-start)*value/muted
        g.label(.5, y+10.6, name)
        g.rect(start, y, width, 14.5, color)
        g.label(start+width-5, y+10.6, f'{value/1e6:.2f} M ticks', white, True, 'r')
    g.line(0, 51, W, 51)
    g.head(64, '(b)  Faster images by digit', f'{pooled:.2%} overall')
    top, base, start = 73, 113, 34
    yval = lambda fraction: base-(base-top)*fraction
    for frac in [1, .5, 0]:
        y = yval(frac)
        g.label(start-4, y+3.1, f'{frac:.0%}', gray, align='r', size=9.2)
        g.line(start, y, W, y, rule if frac == 0 else '#D6E3ED', .55)
    pitch = (W-start)/10
    for d in range(10):
        x = start+pitch*(d+.5)
        y = yval(wins[d]/counts[d])
        g.rect(x-6.6, y, 13.2, base-y, teal)
        g.label(x, base+10.5, str(d), gray, align='c')
    for color, width in [(white, 1.95), (ink, 1.05)]:
        g.line(start, yval(pooled), W, yval(pooled), color, width, [4, 2.65])
    g.line(0, 129, W, 129)
    g.head(142, '(c)  Savings captured', f'≥{floor_percent/100:.2f}%')
    g.rect(0, 148, W, 16, '#E2EBF1')
    w = W*saving/bound
    g.rect(0, 148, w, 16, teal)
    g.label(w/2, 159.4, f'{saving:,} of at most {bound:,} ticks', white, True, 'c')
    g.save()
    print(f'Figure 5: {n} faster sites, {sum(wins)} faster images, {saving}/{bound} ticks.')

def slots(dest):
    # Each input is replayed with both schedules. Use only the designated site
    # in each input. 'best' is the minimum grid time over the 720 no-wait orders.
    f = data/'slot-replay.csv'
    with f.open(newline='') as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 256
    pairs = {(int(r['target']), int(r['variant'])): r for r in rows}
    misses = [0, 0]
    for j in range(128):
        a, b = pairs[j, 0], pairs[j, 1]
        for k in ['support', 'best', 'word', 'answer'] + [f'y{i}' for i in range(6)]:
            assert a[k] == b[k]
        for v, r in enumerate([a, b]):
            assert int(r['signature']) == j and int(r['pos']) == 10*24+21
            assert r['order'] == ''.join(sorted('012345', key=lambda i: int(r['grant'+i])))
            assert all(int(r['grant'+i]) < int(r['done'+i]) for i in r['order'])
            missed = 100*int(r['grid']) > 102*int(r['best'])
            assert missed == (v == 0 and int(r['word']) in (0, 3, 7))
            misses[v] += missed
        if int(b['answer']) >= 0:
            assert b['order'][1] == '2' and int(b['grant2']) == 732
            assert int(b['paid']) == 2762 and int(b['next_grant']) == 3158
            assert int(b['grant'+b['order'][2]]) == int(b['next_grant'])
    assert misses == [76, 0]
    # Signature 4 is the first row-0 hit. The same W1 is promoted in each trace.
    example = min(i for i in range(128) if pairs[i, 0]['word'] == '0'
                  and pairs[i, 0]['answer'] == '1')
    assert example == 4
    old, new = pairs[example, 0], pairs[example, 1]
    assert [r['order'] for r in (old, new)] == ['213405', '321405']
    assert [int(r['grid']) for r in (old, new)] == [10853, 9004]
    assert int(old['paid']) == 2586 and int(old['next_grant']) == int(old['grant1']) == 2590
    lead = int(new['grant1']) - int(new['paid'])
    assert lead == 396
    g = Plot(dest/'slots.pdf', 169, 'Two load slots on the same MnasNet input')
    x = lambda tick: 33 + 193*tick/4000
    colors = {'2': (blue, white), '1': (teal, white), '3': (ice, ink), '4': (ice, ink)}
    for v, r in enumerate([old, new]):
        y0 = 68*v
        head = ['(a)  W2 first', '(b)  W2 second'][v]
        g.head(y0+8.5, head, f"Grid: {int(r['grid']):,} ticks", [amber, teal][v])
        first, second = y0+30, y0+46.5
        for tick in range(0, 4001, 1000):
            g.line(x(tick), first, x(tick), second+14, '#CDDEE9', .55)
        for i, y in enumerate([first, second]):
            g.label(.5, y+10.3, f'Slot {i+1}')
            g.line(x(0), y+7, x(4000), y+7, '#B7CEDC', .55, [2, 2])
            # In this prefix the next grant occupies the first freed slot.
            lane = r['order'][i::2]
            for u, w in zip(lane, lane[1:]):
                assert int(r['done'+u]) < int(r['grant'+w])
            for w in lane:
                start, end = int(r['grant'+w]), int(r['done'+w])
                if start >= 4000:
                    continue
                l, h = x(start), x(min(end, 4000))
                bg, fg = colors[w]
                g.rect(l, y, h-l, 14, bg)
                g.label((l+h)/2, y+10.4, 'W'+w, fg, True, 'c', 9.4)
        paid = int(r['paid'])
        reply_x = x(paid)
        g.label(reply_x-4, y0+23, f'Feedback at {paid:,}', gray, align='r')
        if not v:
            # Mark only the gap between the measured second grants.
            left, right = x(int(new['grant2'])), x(int(old['grant1']))
            g.rect(left, second, right-left, 14, sand)
            g.label((left+right)/2, second+10.4, 'Wait for W2', amber, True, 'c')
            g.line(reply_x, y0+19.5, reply_x, first, amber, 1.1)
            g.line(reply_x, first, reply_x, second-2, white, .95, [2.3, 1.3])
            g.line(reply_x, second-2, reply_x, second+14, amber, 1.1)
        else:
            x3 = x(int(new['grant1']))
            g.line(reply_x, y0+17, reply_x, second, teal, 1.05)
            g.line(reply_x, first, reply_x, first+14, ink, .9, [2.3, 1.5])
            g.line(reply_x, second, reply_x, second+14, white, 1, [2.3, 1.4])
            g.line(x3, y0+17, x3, first, teal, 1.05)
            g.line(reply_x, y0+20, x3, y0+20, teal, 1.05)
            g.label(x3+3.4, y0+23.2, f'{lead} ticks', teal, True, size=9.25)
    g.line(0, 65, W, 65)
    g.label(.5, 142.5, 'Ticks', gray)
    g.line(x(0), 131, x(4000), 131, gray, .6)
    for tick in range(0, 4001, 1000):
        g.line(x(tick), 131, x(tick), 133.6, gray, .6)
        g.label(x(tick), 142.5, f'{tick:,}', gray, align='c', size=9.2)
    g.line(0, 149, W, 149)
    g.label(.5, 162.7, 'Deadline misses in 128 pairs', ink, True, size=9.6)
    g.label(197, 162.9, str(misses[0]), amber, True, 'r', 10.2)
    g.line(202, 159.4, 221, 159.4, gray, 1)
    for y in (156.6, 162.2):
        g.line(217, y, 221, 159.4, gray, 1)
    g.label(W-2, 162.9, str(misses[1]), teal, True, 'r', 10.2)
    g.save()
    print(f'Figure 8: signature {example}, feedback {lead} ticks early, paired misses {misses}.')

if __name__ == '__main__':
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else root/'figures'
    out.mkdir(parents=True, exist_ok=True)
    application(out)
    slots(out)
