"""Run all experiments behind main_v01 or recheck the exported validation snapshot."""
import argparse, csv, hashlib, importlib.metadata as md, json, os, platform
from pathlib import Path
import shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path,default=Path('run'),help='A new output directory')
parser.add_argument('--quick',action='store_true',help='Recheck the shipped fresh scores and tables without fitting')
parser.add_argument('--figure-python',default=sys.executable,help='Optional second interpreter for ReportLab, Pillow and PDFium')
parser.add_argument('--appendix-python',default=sys.executable,help='Optional second interpreter for the historical NumPy-only script')
parser.add_argument('--jobs',type=int,choices=[1,2,3,4],default=1)
args=parser.parse_args()
if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
    sys.exit('Run with assertions enabled.')
env=os.environ.copy()
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    env[name]='1'
env['PYTHONDONTWRITEBYTECODE']='1'
out=args.out.absolute()
if out.exists():sys.exit('Use a new --out directory. Existing outputs are preserved.')
out.mkdir(parents=True)
diag=out/'diagnostics';diag.mkdir()
def run(script,*extras,python=sys.executable):
    print('Running',script.name,flush=True)
    p=subprocess.run([python,'-B',str(script),*map(str,extras)],env=env,stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    if p.returncode:print(p.stdout);raise RuntimeError(script.name)
    return p.stdout

def regenerate():
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)/'review'
        shutil.copytree(ROOT/'review',base,ignore=shutil.ignore_patterns('__pycache__'))
        # Preserve historical inputs under original/. Empty only the new run's output folders.
        for name in ['results','figures']:
            shutil.rmtree(base/name)
            (base/name).mkdir()
        def chain(names):
            for name in names:
                run(base/(name+'.py'))
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(chain,[['capacity','validation'],['external'],['training_bootstrap'],['resampling','legacy_inference']]))
        for name in ['verify','verify_revision']:
            print(run(base/(name+'.py')).strip())
        for name in ['figures','plot_calibration']:
            run(base/(name+'.py'),python=args.figure_python)
        for name in ['results','figures']:
            shutil.copytree(base/name,out/name)
        p=Path(tmp)/'appendix'
        p.mkdir()
        shutil.copyfile(ROOT/'appendix/taiwan_capacity.py',p/'taiwan_capacity.py')
        shutil.copyfile(base/'results/external_queues.csv',p/'external_queues.csv')
        run(p/'taiwan_capacity.py',python=args.appendix_python)
        (out/'appendix').mkdir()
        shutil.copyfile(p/'taiwan_capacity.csv',out/'appendix/taiwan_capacity.csv')
    (diag/'notebook.log').write_text(run(ROOT/'checks/notebook.py'))
    print(run(ROOT/'checks/folds.py',out).strip())

print(run(ROOT/'checks/sources.py',out).strip())
if args.quick:
    for sub in ['results','appendix','figures']:
        shutil.copytree(ROOT/'verified'/sub,out/sub)
else:
    regenerate()
print(run(ROOT/'checks/independent.py',out).strip())
print(run(ROOT/'checks/tables.py',out).strip())
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
report=[]
for sub in ['results','figures','appendix']:
    for f in sorted((out/sub).rglob('*')):
        if not f.is_file():continue
        rel=f.relative_to(out)
        old=(ROOT if sub=='appendix' else ROOT/'review')/rel
        report.append([str(rel),digest(old),digest(f),digest(old)==digest(f)])
with (diag/'file_comparison.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['relative_path','archive_sha256','run_sha256','byte_identical']);w.writerows(report)
def version_info(python,libraries):
    command='import importlib.metadata as m, json,platform; print(json.dumps(dict(python=platform.python_version(), **{s:m.version(s) for s in '+repr(libraries)+'})))'
    return json.loads(subprocess.check_output([python,'-c',command],text=True))
info={'mode':'quick' if args.quick else 'full','platform':platform.system()+' '+platform.machine(),
      'analysis':version_info(sys.executable,['numpy','pandas','scipy','scikit-learn','threadpoolctl','joblib','narwhals','cloudpickle','python-dateutil','tzdata','six'])}
if not args.quick:
    info['figures']=version_info(args.figure_python,['reportlab','pillow','pypdfium2'])
    info['taiwan_budget_script']=version_info(args.appendix_python,['numpy'])
(diag/'runtime.json').write_text(json.dumps(info,indent=2)+'\n')
print('All numeric table checks passed. File-level differences to inspect:')
print([a[0] for a in report if not a[3]])
