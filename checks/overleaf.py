"""Export publication figures in the order of main_v01. Leave the historical plots intact."""
import shutil,sys,tempfile,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
src=Path(sys.argv[1]).resolve()
dest=Path(sys.argv[2]).resolve()
dest.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory() as td:
    t=Path(td)
    shutil.copytree(src/'results',t/'results')
    shutil.copytree(root/'review/original/results',t/'original/results')
    script=(root/'review/figures.py').read_text()
    assert script.count('pagesize=(510,151)')==1
    (t/'figures.py').write_text(script.replace('pagesize=(510,151)','pagesize=(526,151)'))
    subprocess.run([sys.executable,'-B',str(t/'figures.py')],check=True)
    shutil.copyfile(t/'figures/review_queues.pdf',dest/'Figure_1_review_queues.pdf')
for n,name in [(2,'reliability'),(3,'capacity_intervals')]:
    shutil.copyfile(src/'figures'/(name+'.pdf'),dest/f'Figure_{n}_{name}.pdf')
