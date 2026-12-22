"""Draw six observed-versus-predicted reliability panels from the saved bin summaries."""
import math
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from figures import ROOT, DEST, label, line, finish, read, INK, BLUE, GRID, MUTED

def main():
    bins=[r for r in read(ROOT/'results/reliability.csv') if r['count']=='10']
    c=Canvas(str(DEST/'reliability.pdf'),pagesize=(470,248))
    for j,name in enumerate(['Raw','Platt','Isotonic']):
        x=53+j*140
        label(c,x+43,232,name,10,INK,True,align='center')
        for i,model in enumerate(['RF','LR']):
            y=130-i*102
            if j==0:
                label(c,15,y+43,model,10,INK,True)
            for tick in [0,.5,1]:
                pos=tick*82
                line(c,x,y+pos,x+82,y+pos,GRID)
                if j==0:
                    label(c,x-5,y+pos-2,f'{tick:g}',7,MUTED,align='right')
                if i==1:
                    label(c,x+pos,y-10,f'{tick:g}',7,MUTED,align='center')
            line(c,x,y,x,y+82,INK)
            line(c,x,y,x+82,y,INK)
            c.setDash(3,2);line(c,x,y,x+82,y+82,MUTED);c.setDash()
            points=[(x+82*float(r['mean_score']),y+82*float(r['observed']),int(r['n']))
                    for r in bins if r['model']==model and r['method']==name]
            for a,b in zip(points,points[1:]):line(c,a[0],a[1],b[0],b[1],BLUE,.9)
            for xx,yy,n in points:
                c.setFillColor(HexColor(BLUE));c.circle(xx,yy,1.2+math.sqrt(n)*.26,fill=1,stroke=0)
    label(c,232,3,'Mean predicted probability in bin',9,INK,align='center')
    c.saveState();c.translate(8,118);c.rotate(90);label(c,0,0,'Observed event rate',8,INK,align='center');c.restoreState()
    finish(c,'reliability')

if __name__=='__main__':
    main()

