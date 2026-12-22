"""Run with Python 3.12 and NumPy 2.3.5 beside external_queues.csv."""
import csv
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
with (root / 'external_queues.csv').open() as file:
    rows = [r for r in csv.DictReader(file) if r['dataset'] == 'Taiwan']
ids = np.array([int(r['source_row']) for r in rows])
truth = np.array([int(r['positive']) for r in rows])
assert len(set(ids)) == 6000 and truth.sum() == 1327
rates = np.array([5, 10, 20, 30, 40])
slots = rates * len(rows) // 100
orders = {}
for name in ['RF', 'LR']:
    scores = np.array([float(r[name]) for r in rows])
    orders[name] = np.lexsort((ids, -scores))
    saved = {i for i,r in enumerate(rows) if r[name+'_queue']=='True'}
    assert saved == set(orders[name][:1200])

# Rerank bootstrap copies in the original score order, retaining the source-row tie rule.
def event_counts(order, weights):
    totals = weights[order].cumsum()
    events = (weights[order] * truth[order]).cumsum()
    last = np.searchsorted(totals, slots)
    return events[last] - (totals[last] - slots) * truth[order[last]]

rng = np.random.default_rng(6021)
strata = [np.flatnonzero(truth == c) for c in (0, 1)]
draws = []
for _ in range(2000):
    sample = np.concatenate([rng.choice(group, len(group), replace=True) for group in strata])
    weights = np.bincount(sample, minlength=len(rows))
    draws.append(event_counts(orders['RF'],weights) - event_counts(orders['LR'],weights))
low, high = np.quantile(draws,[.025,.975],axis=0,method='inverted_cdf')
with (root/'taiwan_capacity.csv').open('w',newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['percent','slots','shared','RF','LR','difference','lower','upper'])
    for i,k in enumerate(slots):
        a,b = [order[:k] for order in orders.values()]
        rf,lr = truth[a].sum(),truth[b].sum()
        writer.writerow([rates[i],k,len(set(a)&set(b)),rf,lr,rf-lr,low[i],high[i]])
print((root/'taiwan_capacity.csv').read_text())
