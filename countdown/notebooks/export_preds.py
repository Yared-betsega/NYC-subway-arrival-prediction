"""Write model predictions in the team scoring format, one file per model:
    trip, p, stop_id_b, pred      (pred = predicted arrival in Unix seconds = t + base + y_hat)

  python3 countdown/notebooks/export_preds.py --split val
  python3 countdown/notebooks/export_preds.py --split test

Both splits use the same weights: trained through Nov 7, early-stopped on the validation week (team decision, Nov 26).

Reads the files written by m1_lstm.ipynb (M1_PREDICT=<split>), m2_seq.py and m2a_bilstm.py (--predict <split>).
Checks every file against the rows file: same row keys, no duplicates, no missing values.
On the validation week it also prints the MAE as a sanity check; official numbers come from score.py.
On the test week it reads the row keys only, never the answer.
"""
import argparse, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--split', default='val', choices=['val', 'test'])
ap.add_argument('--models', default='countdown/data/models')
ap.add_argument('--rows', default='countdown/data/rows')
ap.add_argument('--out', default='countdown/data/drive_upload/preds')
args = ap.parse_args()

KEY = ['trip', 'p', 'stop_id_b']
SOURCES = {   # output name -> prediction file under --models
    'val':  {'M1': 'm1_val_pred.parquet',
             'M1_stop': 'm1stop_val_pred.parquet',
             'M1_transformer': 'm2/m2_transformer_finetune_val_pred.parquet',      # per-train transformer (extra comparison)
             'M2a': 'm2a/m2a_val_pred.parquet'},                                   # line-wide BiLSTM (m2a_bilstm.py)
    'test': {'M1': 'm1_test_pred.parquet',
             'M1_stop': 'm1stop_test_pred.parquet',
             'M1_transformer': 'm2/m2_transformer_finetune_test_pred.parquet',
             'M2a': 'm2a/m2a_test_pred.parquet'},
}[args.split]

rows = pd.read_parquet(os.path.join(args.rows, f'{args.split}.parquet'),
                       columns=KEY + (['t_b'] if args.split == 'val' else []))
assert not rows.duplicated(KEY).any(), 'rows file has duplicate keys'
out_dir = os.path.join(args.out, args.split)
os.makedirs(out_dir, exist_ok=True)

for name, src in SOURCES.items():
    path = os.path.join(args.models, src)
    if not os.path.exists(path):
        print(f'{name:8s} skipped: {path} not found')
        continue
    d = pd.read_parquet(path, columns=KEY + ['pred_arrival']).rename(columns={'pred_arrival': 'pred'})
    assert len(d) == len(rows), f'{name}: {len(d):,} predictions for {len(rows):,} rows'
    assert not d.duplicated(KEY).any(), f'{name}: duplicate keys'
    assert np.isfinite(d['pred']).all(), f'{name}: missing predictions'
    m = rows.merge(d, on=KEY, how='left', validate='one_to_one')
    assert m['pred'].notna().all(), f'{name}: some rows have no prediction'
    out = m[KEY + ['pred']]                                   # same row order as the rows file
    out.to_parquet(os.path.join(out_dir, f'{name}.parquet'), index=False)
    note = f" | MAE {np.abs(m['pred'] - m['t_b']).mean():.2f} s (sanity check)" if 't_b' in m else ''
    print(f'{name:8s} {len(out):,} rows -> {out_dir}/{name}.parquet{note}')
