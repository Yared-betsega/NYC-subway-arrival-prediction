"""Average the transformer seeds, score by band, and blend with the M1 five-seed ensemble.
Blend weight is fitted on Nov 8-11 and checked on Nov 12-14 (validation week only)."""
import glob, sys, numpy as np, pandas as pd

D = 'countdown/data/models'
files = sorted(glob.glob(f'{D}/m2/m2_transformer_s*_val_pred.parquet'))
base = pd.read_parquet(files[0])
y, lead, p = base['y'].to_numpy('float64'), base['lead'].to_numpy(), base['p'].to_numpy()
seeds = {}
for f in files:
    d = pd.read_parquet(f, columns=['y', 'yhat'])
    assert np.array_equal(d['y'].to_numpy('float64'), y), f
    seeds[f.split('_s')[-1].split('_')[0]] = d['yhat'].to_numpy('float64')
m1 = np.load(f'{D}/m1_val_pred.npy').astype('float64').ravel()
assert len(m1) == len(y)
mae = lambda e, m=slice(None): float(np.abs(e[m]).mean())

print('seeds:', {k: round(mae(v - y), 2) for k, v in seeds.items()})
m2 = np.mean(list(seeds.values()), axis=0)
print(f'M2 transformer x{len(seeds)}: {mae(m2 - y):.2f}   M1 x5: {mae(m1 - y):.2f}')

cut = pd.Timestamp('2026-11-12 00:00', tz='America/New_York').timestamp()
early, late = p < cut, p >= cut
print(f'rows early {early.sum():,}  late {late.sum():,}')
ws = np.round(np.arange(0, 1.0001, 0.05), 2)
fit = [mae(w * m1 + (1 - w) * m2 - y, early) for w in ws]
w = float(ws[int(np.argmin(fit))])
bl = w * m1 + (1 - w) * m2
print(f'weight on M1 fitted on Nov 8-11: {w}')
for name, m in [('Nov 8-11', early), ('Nov 12-14', late), ('all week', slice(None))]:
    print(f'{name:10s}  M1 {mae(m1 - y, m):.2f}  M2 {mae(m2 - y, m):.2f}  blend {mae(bl - y, m):.2f}  equal-weight {mae((m1 + m2) / 2 - y, m):.2f}')

rows = []
for lo, hi in [(0, 2), (2, 5), (5, 10), (10, 20), (20, 30), (0, 30)]:
    m = (lead >= lo * 60) & (lead < hi * 60)
    r = {'band': f'{lo}-{hi}' if hi - lo < 30 else 'all', 'n': int(m.sum())}
    for name, e in [('M1x5', m1 - y), (f'M2x{len(seeds)}', m2 - y), ('blend', bl - y)]:
        r[f'{name} MAE'] = round(mae(e, m), 1); r[f'{name} <=60s'] = round(float((np.abs(e[m]) <= 60).mean()), 3); r[f'{name} bias'] = round(float(e[m].mean()), 1)
    rows.append(r)
t = pd.DataFrame(rows); print(t.to_string(index=False))
t.to_csv(f'{D}/m2/m2_transformer_ensemble_blend_table.csv', index=False)
np.save(f'{D}/m2/m2_transformer_ensemble_val_pred.npy', m2.astype('float32'))
np.save(f'{D}/m2/blend_m1_m2_val_pred.npy', bl.astype('float32'))
