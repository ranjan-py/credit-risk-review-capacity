"""Run the five unmodified Python cells in the supplied companion notebook, in order."""
from pathlib import Path
import json,os
from threadpoolctl import threadpool_limits
os.chdir(Path(__file__).resolve().parents[1]/'review/original')
def display(obj):
    assert obj._repr_png_().startswith(b'\x89PNG')
    print('Read',obj.path.name)
env={'display':display,'__name__':'__main__'}
nb=json.loads(Path('Credit_Risk_Reproducibility.ipynb').read_text())
with threadpool_limits(1):
    for j,c in enumerate(nb['cells']):
        if c['cell_type']=='code':
            exec(compile(''.join(c['source']),f'cell {j}','exec'),env)
