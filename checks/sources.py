"""Verify local input bytes, mirror Git objects and raw missingness without the training loaders."""
import csv,hashlib,sys,json,re,math
from pathlib import Path
root=Path(__file__).resolve().parents[1]
diag=Path(sys.argv[1])/'diagnostics'
diag.mkdir(exist_ok=True,parents=True)
rows=list(csv.DictReader((root/'provenance/sources.csv').open()))
for row in rows:
    b=(root/row['file']).read_bytes()
    assert hashlib.sha256(b).hexdigest()==row['sha256'],row['file']
    if row['mirror_blob']:
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==row['mirror_blob']
data=root/'review/public_data'
lines=[s.split() for s in (data/'australian.dat').read_text().splitlines() if s.strip()]
assert len(lines)==690 and all(len(v)==15 for v in lines)
assert all(math.isfinite(float(cell)) for r in lines for cell in r)
assert [sum(int(row[-1])==k for row in lines) for k in [0,1]]==[383,307]
doc=(root/'provenance/australian.doc').read_text()
assert doc.strip()==(root/'review/source_notes/australian.txt').read_text().strip()
assert '37 cases' in doc and 'MODE OF THE ATTRIBUTE' in doc and 'MEAN OF THE ATTRIBUTE' in doc
s=re.sub(r';[^\n]*','',(data/'credit.lisp').read_text()).casefold().split('(def-rule',1)[0]
blocks={part.split()[0]:part for part in re.split(r'\(def-pred\s+',s)[1:]}
people=set(int(i) for i in re.findall(r'\(s(\d+)\)',blocks['credit_screening']))
assert people==set(range(1,126))
facts=re.findall(r'\(s(\d+)\s+([0-9]+)\)',blocks['numb_of_years_in_company'])
have={int(i) for i,v in facts}
assert len(facts)==len(have)==124 and people-have=={15}
audit={'Australia':{'n':690,'fields_including_label':15,'incomplete_rows':0,'label_0':383,'label_1':307,'upstream_affected_rows_per_doc':37},
       'Japan':{'n':len(people),'tenure_facts':len(facts),'missing_tenure':['s15'],'explicit_zero_tenure':sum(int(v)==0 for i,v in facts)},
       'hashes_checked':len(rows),'matched_mirror_objects':sum(bool(row['mirror_blob']) for row in rows)}
(diag/'source_check.json').write_text(json.dumps(audit,indent=2)+'\n')
print(audit)
