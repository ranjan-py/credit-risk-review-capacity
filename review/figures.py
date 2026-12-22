"""Render the two manuscript figures from the archived and new numerical tables."""
import csv
from pathlib import Path
import pypdfium2 as pdfium
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

ROOT=Path(__file__).resolve().parent
DEST=ROOT/'figures'
INK='#1a3646'
BLUE='#28738a'
LIGHT='#bdd4dc'
GRID='#d9e2e4'
MUTED='#4d6066'

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def label(c,x,y,s,size=10,color=INK,bold=False,align='left'):
    c.setFillColor(HexColor(color))
    c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
    {'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[align](x,y,str(s))

def line(c,x1,y1,x2,y2,color=GRID,weight=.6):
    c.setStrokeColor(HexColor(color)); c.setLineWidth(weight); c.line(x1,y1,x2,y2)

def finish(c,name):
    c.save()
    pdf=pdfium.PdfDocument(str(DEST/(name+'.pdf')))
    pdf[0].render(scale=3).to_pil().save(DEST/(name+'.png'))
    pdf.close()

def main():
    DEST.mkdir(exist_ok=True)
    baseline=read(ROOT/'original/results/test_metrics.csv')
    primary=[r for r in read(ROOT/'results/policy_metrics.csv') if r['policy']=='test_exact_quota' and r['rate']=='20']
    rows=[('Forest, original',baseline[0]),('Logistic, original',baseline[2]),
          ('Forest, 40 slots',primary[0]),('Logistic, 40 slots',primary[1])]
    c=Canvas(str(DEST/'review_queues.pdf'),pagesize=(510,151))
    for i,(name,r) in enumerate(rows):
        pos=106-i*22
        a,b=int(r['tp']),int(r['fp'])
        label(c,110,pos+3,name,10,align='right')
        for offset,value,color in [(0,a,BLUE),(a,b,LIGHT)]:
            c.setFillColor(HexColor(color));c.rect(120+offset*2.2,pos,2.2*value,13,fill=1,stroke=0)
        label(c,128+(a+b)*2.2,pos+3,f'{a} bad / {a+b} reviewed',9)
    for x,s,col in [(120,'Bad credit',BLUE),(222,'Good credit',LIGHT)]:
        c.setFillColor(HexColor(col));c.rect(x,132,10,8,fill=1,stroke=0);label(c,x+15,132,s,9)
    line(c,120,34,120+2.2*140,34)
    for n in [0,20,40,60,80,100,120,140]:
        xx=120+2.2*n;line(c,xx,31,xx,34);label(c,xx,18,n,9,align='center')
    label(c,274,3,'Applications selected for review',9,MUTED,align='center')
    finish(c,'review_queues')
    intervals=[r for r in read(ROOT/'results/paired_intervals.csv') if r['metric']=='tp']
    c=Canvas(str(DEST/'capacity_intervals.pdf'),pagesize=(510,166))
    axis=lambda v: 100+(v+8)*21
    for k in range(-6,9,2):
        line(c,axis(k),31,axis(k),147,INK if k==0 else GRID,.9 if k==0 else .5)
        label(c,axis(k),18,k,10,align='center')
    for i,r in enumerate(intervals):
        y=137-i*23; lo,hi,est=[float(r[k]) for k in ('lo','hi','estimate')]
        emph=r['rate']=='20'; color=BLUE if emph else MUTED
        label(c,87,y-4,r['rate']+'% reviewed',10,color,emph,align='right')
        line(c,axis(lo),y,axis(hi),y,color,2)
        for v in (lo,hi):line(c,axis(v),y-4,axis(v),y+4,color,1)
        c.setFillColor(HexColor(color));c.circle(axis(est),y,4,fill=1,stroke=0)
    label(c,266,2,'Additional bad-credit cases found by the forest (RF minus LR)',10,align='center')
    finish(c,'capacity_intervals')

if __name__=='__main__':
    main()
