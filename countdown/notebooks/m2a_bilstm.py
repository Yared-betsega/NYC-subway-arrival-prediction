"""M2a: line-wide BiLSTM (Alefew). Same rows, target and scoring as M1; the new input is the whole line.

For every row the model also sees the line table (README, "Line tables"): every train of the same line and direction
at the row's moment p, ordered along the route. A bidirectional LSTM reads those trains in both directions. Its output
at the row's own train (the "query" train) is a summary of the line as seen from that train: one half comes from the
trains on one side of it, the other half from the trains on the other side. That vector is joined to the inputs M1
already uses (sd8…sd1 through an LSTM, the other row columns, route / direction / hour / target-stop embeddings) and
an MLP predicts y, one row at a time.

A batch is a set of (train, moment) pairs. The line is encoded once per pair and shared by that pair's rows (about 10
target stops). Each row is still predicted on its own: the model never sees which other target stops a train has, so
the length of a train's stop list cannot leak the outcome.

    python3 countdown/notebooks/m2a_bilstm.py --seed 8                  # pretrain on history, fine-tune on the training week
    python3 countdown/notebooks/m2a_bilstm.py --seed 8 --no-line        # ablation: the same network without the line
    python3 countdown/notebooks/m2a_bilstm.py --predict val  --seeds 8 101 102 103 104    # average of five seeds
    python3 countdown/notebooks/m2a_bilstm.py --predict test --seeds 8 101 102 103 104    # once, after the freeze
    python3 countdown/notebooks/m2a_bilstm.py --seed 8 --final-fit      # a second copy trained through Nov 14 (kept as a record, not scored)

Pretraining and fine-tuning early-stop on the validation week; the validation week is never trained on.
Never inputs: y, t_b, lead, mta_pred. Course techniques: Adam, dropout, batch norm, Xavier initialization.
"""
import argparse, glob, json, os, random, time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument('--rows', default='countdown/data/rows', help='folder with {history,train,val}.parquet and line_{history,train,val}.parquet')
ap.add_argument('--out', default='countdown/data/models/m2a')
ap.add_argument('--seed', type=int, default=8)
ap.add_argument('--no-line', action='store_true', help='ablation: the same network, the line vector replaced by zeros')
ap.add_argument('--predict', default='', help="write predictions for <split>.parquet with saved weights (no training): 'val' or 'test'")
ap.add_argument('--seeds', type=int, nargs='+', default=None, help='with --predict: the seeds to average (default: --seed)')
ap.add_argument('--max-pairs', type=int, default=0, help='subsample (train, moment) pairs per split (quick trials)')
ap.add_argument('--epochs', type=int, default=0, help='cap the epochs of both stages (quick trials)')
ap.add_argument('--final-fit', action='store_true', help='fine-tune on training + validation weeks for a fixed number of epochs, from the pretrained weights of the same seed. A record only: the team scores the test week with the weights trained through Nov 7')
ap.add_argument('--final-epochs', type=int, default=6, help='epochs of the final fit: about the number of weight updates at which the validated runs stopped (8-12 epochs on one week)')
ap.add_argument('--weights', choices=['finetune', 'final'], default='finetune', help='with --predict: weights trained through Nov 7 (default, the team rule) or the final fit')
ap.add_argument('--device', default='')
args = ap.parse_args()

NY = ZoneInfo('America/New_York')
TEST_WEEK_START = datetime(2026, 11, 15, tzinfo=NY).timestamp()
Y_SCALE = 60.0                                   # the net predicts y / 60 (minutes); all reporting is in seconds
LSTM_UNITS, ROUTE_EMB, STOP_EMB, HIDDEN, DROPOUT = 128, 16, 8, (512, 256, 128), 0.1     # the row part: the same sizes as M1
TOK_D, LINE_H = 32, 64                           # the line part: numbers per train going in, BiLSTM units per direction
POS_SCALE = 600.0                                # distance along the line is given in units of 10 minutes of typical travel
PAIRS = 512                                      # (train, moment) pairs per batch, about 5,000 rows
L_TOK = 40                                       # trains per line fed to the BiLSTM (the most seen is 35); a longer line keeps the L_TOK trains around the query train
ROW_STEP = 512                                   # a batch is padded to a multiple of this many rows: few distinct batch shapes, which the Mac GPU needs to be fast
PRETRAIN, FINETUNE = dict(lr=1e-3, epochs=20, patience=4), dict(lr=2e-4, epochs=30, patience=6)
if args.epochs: PRETRAIN['epochs'] = FINETUNE['epochs'] = args.epochs
BANDS = [(0, 2), (2, 5), (5, 10), (10, 20), (20, 30)]

SEQ = [f'sd{i}' for i in range(8, 0, -1)]                        # oldest → newest
NUM = ['base', 'n_stops', 'weekend', 'elapsed', 'overdue', 'dev1', 'dev3', 'gap', 'ahead_dev', 'ahead_pace', 'ahead_frac', 'ahead_since']
CAT = ['route', 'direction', 'hour', 'stop_id_b']
TOK = ['elapsed', 'overdue', 'dev1', 'dev3', 'gap'] + [f'sd{i}' for i in range(1, 9)]     # one train of the line, as known at p
SNAP = ['route', 'direction', 'p']                               # one snapshot = one line, one direction, one moment
ID_COLS = ['trip', 'p', 'stop_id_b', 't']                        # what identifies a row in a prediction file
NEVER_INPUT = {'y', 't_b', 'lead', 'mta_pred'}
assert not (set(SEQ + NUM + CAT + TOK) & NEVER_INPUT)

DEVICE = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'))
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
os.makedirs(args.out, exist_ok=True)
NAME = 'm2a_noline' if args.no_line else 'm2a'
TAG = f'{NAME}_s{args.seed}'
print(f'{TAG} | device {DEVICE} | torch {torch.__version__}', flush=True)


# ------------------------------------------------------------------ loading
def load(name, for_predict=False):
    """The rows of one split, sorted so the rows of one (train, moment) pair are together, plus that split's line table.
    `name` may be several splits joined by '+', e.g. 'train+val'."""
    names = name.split('+')
    files = [f for n in names for f in sorted(glob.glob(os.path.join(args.rows, f'{n}*.parquet')))]
    assert files, f'no rows file for {name} in {args.rows}'
    feats = list(dict.fromkeys(['trip', 'p'] + CAT + SEQ + NUM))
    if for_predict:                                   # features only: no label, no lead, no MTA prediction
        df = pd.concat([pd.read_parquet(f, columns=list(dict.fromkeys(ID_COLS + feats))) for f in files], ignore_index=True)
        if df['p'].max() >= TEST_WEEK_START:
            assert datetime.now(NY) >= datetime(2026, 11, 22, tzinfo=NY), 'the test week is sealed until Nov 22'
        df['y'] = 0.0                                 # placeholder so the tensors build; never used
    else:
        labels = ['y', 'lead', 't_b'] + (['mta_pred'] if name != 'history' else [])
        df = pd.concat([pd.read_parquet(f, columns=feats + labels) for f in files], ignore_index=True)
        assert df['p'].max() < TEST_WEEK_START, f'{name}: contains rows from the test week. Refusing.'
    df['row'] = np.arange(len(df))                    # position in the file: predictions are written back in this order
    df['g'] = df.groupby(['trip', 'p'], sort=False).ngroup()
    if args.max_pairs and df['g'].max() >= args.max_pairs:
        keep = np.random.default_rng(args.seed).choice(df['g'].max() + 1, args.max_pairs, replace=False)
        df = df[df['g'].isin(keep)]
        df['g'] = df.groupby('g', sort=False).ngroup()
    df = df.sort_values('g', kind='stable').reset_index(drop=True)

    line = pd.concat([pd.read_parquet(os.path.join(args.rows, f'line_{n}.parquet'), columns=['trip'] + SNAP + ['pos'] + TOK) for n in names], ignore_index=True)
    line = line.drop_duplicates(SNAP + ['trip'])      # about 400 trip ids recur across two history days (README)
    line = line.merge(df[SNAP].drop_duplicates(), on=SNAP)                      # only the snapshots these rows need
    line = line.sort_values(SNAP + ['pos', 'trip'], kind='stable').reset_index(drop=True)   # trains in order along the route
    line['ti'] = np.arange(len(line))
    line['s0'] = line.groupby(SNAP, sort=False)['ti'].transform('min')
    line['slen'] = line.groupby(SNAP, sort=False)['ti'].transform('size')
    return df, line


class Pre:
    """Scaling and vocabularies, fitted on the history rows and the history line table only."""
    def fit(self, df, line):
        cs = lambda c: self.cat_str(df, c)
        self.vocab = {c: {v: i + 1 for i, v in enumerate(sorted(cs(c).unique()))} for c in CAT}
        self.vocab['hour'] = {str(h): h + 1 for h in range(24)}
        num = df[NUM].astype('float64')
        self.num_mean, self.num_std = num.mean().fillna(0).to_dict(), num.std().replace(0, 1).fillna(1).to_dict()
        self.nan_cols = [c for c in NUM if num[c].isna().any()]
        seq = df[SEQ].to_numpy('float64')
        self.seq_mean, self.seq_std = float(np.nanmean(seq)), float(np.nanstd(seq) or 1.0)
        tok = line[TOK].astype('float64')
        self.tok_mean, self.tok_std = tok.mean().fillna(0).to_dict(), tok.std().replace(0, 1).fillna(1).to_dict()
        self.tok_nan = [c for c in TOK if tok[c].isna().any()]
        return self

    @staticmethod
    def cat_str(df, c):                               # `hour` is fractional in the rows: the embedding uses the whole hour
        if c == 'hour': return np.floor(df[c].astype('float64')).clip(0, 23).astype('int64').astype(str)
        return df[c].astype(str)

    @property
    def n_num(self): return len(NUM) + len(self.nan_cols)
    @property
    def n_tok(self): return len(TOK) + len(self.tok_nan) + 2          # + distance to the query train, + "this is the query train"

    def tensors(self, df, line):
        d = {}
        seq = (df[SEQ].to_numpy('float32') - self.seq_mean) / self.seq_std
        d['x_seq'] = torch.from_numpy(np.stack([np.nan_to_num(np.clip(seq, -10, 10)), (~np.isnan(seq)).astype('float32')], -1))
        num = ((df[NUM].astype('float64') - pd.Series(self.num_mean)) / pd.Series(self.num_std)).to_numpy('float32')
        d['x_num'] = torch.from_numpy(np.concatenate([np.nan_to_num(np.clip(num, -10, 10)), df[self.nan_cols].isna().to_numpy('float32')], 1))
        for c, k in zip(CAT, ('x_route', 'x_dir', 'x_hour', 'x_stop')):          # a value not in the history rows → 0
            d[k] = torch.from_numpy(self.cat_str(df, c).map(self.vocab[c]).fillna(0).astype('int64').to_numpy())
        d['y'] = torch.from_numpy(df['y'].to_numpy('float32') / Y_SCALE)

        # one extra all-zero train at the end: the padding, and the "line" of a pair that has no snapshot
        tok = ((line[TOK].astype('float64') - pd.Series(self.tok_mean)) / pd.Series(self.tok_std)).to_numpy('float32')
        tok = np.concatenate([np.nan_to_num(np.clip(tok, -10, 10)), line[self.tok_nan].isna().to_numpy('float32')], 1)
        d['tok'] = torch.from_numpy(np.concatenate([tok, np.zeros((1, tok.shape[1]), 'float32')]))
        d['tok_pos'] = torch.from_numpy(np.append(np.nan_to_num(line['pos'].to_numpy('float32')), 0).astype('float32'))
        pad = len(line)

        # one entry per (train, moment) pair: where its rows are, where its snapshot is, which train in it is the query
        _, r0, rn = np.unique(df['g'].to_numpy(), return_index=True, return_counts=True)       # rows are sorted by pair
        first = df.iloc[r0][['trip'] + SNAP].reset_index(drop=True).assign(r0=r0, rn=rn)
        first = first.merge(line[SNAP + ['trip', 'ti', 's0', 'slen']], on=SNAP + ['trip'], how='left', validate='one_to_one')
        miss = first['ti'].isna().to_numpy()
        self.last_missing = float(miss.mean())
        s0 = np.where(miss, pad, first['s0'].fillna(0)).astype('int64')
        slen = np.where(miss, 1, first['slen'].fillna(1)).astype('int64')
        qpos = np.where(miss, 0, first['ti'].fillna(0) - first['s0'].fillna(0)).astype('int64')
        shift = np.clip(qpos - L_TOK // 2, 0, np.maximum(slen - L_TOK, 0))        # a line longer than L_TOK: a window around the query
        d['s0'], d['slen'], d['qpos'] = (torch.from_numpy(a) for a in (s0 + shift, np.minimum(slen, L_TOK), qpos - shift))
        d['r0'], d['rn'] = torch.from_numpy(first['r0'].to_numpy('int64')), torch.from_numpy(first['rn'].to_numpy('int64'))
        d['pad'] = pad
        return {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in d.items()}

    def to_json(self): return json.dumps({k: v for k, v in self.__dict__.items() if k != 'last_missing'})
    @classmethod
    def from_json(cls, s):
        o = cls(); o.__dict__.update(json.loads(s)); return o


ROW_KEYS = ('x_seq', 'x_num', 'x_route', 'x_dir', 'x_hour', 'x_stop', 'y')

def batches(d, n_pairs, shuffle):
    """Batches of (train, moment) pairs: the line of each pair in both reading orders, and all rows of those pairs.

    Shapes are kept to a few fixed sizes: lines are padded to L_TOK trains, and the rows to a multiple of ROW_STEP
    by repeating some rows of the batch with weight 0 (`w`), so they count in neither the loss nor the predictions.
    """
    P, dev = len(d['s0']), d['s0'].device
    order = torch.randperm(P, device=dev) if shuffle else torch.arange(P, device=dev)
    ar = torch.arange(L_TOK, device=dev)[None, :]
    for i in range(0, P, n_pairs):
        j = order[i:i + n_pairs]
        cnt = d['rn'][j]
        pair_of_row = torch.repeat_interleave(torch.arange(len(j), device=dev), cnt)
        first = torch.cumsum(cnt, 0) - cnt
        rows = d['r0'][j][pair_of_row] + torch.arange(len(pair_of_row), device=dev) - first[pair_of_row]
        n_real = len(rows)
        extra = -n_real % ROW_STEP
        if extra:
            again = torch.randint(0, n_real, (extra,), device=dev)
            rows, pair_of_row = torch.cat([rows, rows[again]]), torch.cat([pair_of_row, pair_of_row[again]])
        b = {k: d[k][rows] for k in ROW_KEYS}
        b.update(rows=rows, pair_of_row=pair_of_row, n_pairs=len(j), n_real=n_real,
                 w=(torch.arange(len(rows), device=dev) < n_real).float())
        if not args.no_line:
            ln, q, s0 = d['slen'][j][:, None], d['qpos'][j][:, None], d['s0'][j][:, None]
            is_pad = ar >= ln
            for key, order_in_line in (('x_fwd', ar), ('x_bwd', (ln - 1 - ar).clamp(min=0))):     # first → last train, last → first
                idx = (s0 + order_in_line).masked_fill(is_pad, d['pad'])                          # the padding is at the end both times
                pos = d['tok_pos'][idx]
                rel = ((pos - d['tok_pos'][s0 + q]) / POS_SCALE).clamp(-10, 10)                   # along the route, from the query train
                x = torch.cat([d['tok'][idx], rel[..., None], (order_in_line == q).float()[..., None]], -1)
                b[key] = x.masked_fill(is_pad[..., None], 0.0)
            b.update(q_fwd=q[:, 0], q_bwd=(ln - 1 - q)[:, 0])                                     # where the query train is in each order
        yield b


# ------------------------------------------------------------------ model
class M2a(nn.Module):
    def __init__(self, pre, use_line=True):
        super().__init__()
        self.use_line = use_line
        self.lstm = nn.LSTM(2, LSTM_UNITS, batch_first=True)                         # the query train's own sd8…sd1, as in M1
        self.emb_route = nn.Embedding(len(pre.vocab['route']) + 1, ROUTE_EMB, padding_idx=0)
        self.emb_dir = nn.Embedding(len(pre.vocab['direction']) + 1, 2, padding_idx=0)
        self.emb_hour = nn.Embedding(25, 4, padding_idx=0)
        self.emb_stop = nn.Embedding(len(pre.vocab['stop_id_b']) + 1, STOP_EMB, padding_idx=0)
        self.tok_in = nn.Linear(pre.n_tok, TOK_D)                                    # one train of the line → TOK_D numbers
        # The bidirectional LSTM over the trains of the line, written as its two halves: one LSTM reads the trains from the
        # line's first stop onward, the other reads them the opposite way. (PyTorch's own bidirectional LSTM needs packed
        # sequences to skip the padding, and those are about 15 times slower on the Mac GPU.)
        self.line_fwd = nn.LSTM(TOK_D, LINE_H, batch_first=True)
        self.line_bwd = nn.LSTM(TOK_D, LINE_H, batch_first=True)
        self.line_drop = nn.Dropout(DROPOUT)
        layers, d = [], LSTM_UNITS + ROUTE_EMB + 2 + 4 + STOP_EMB + pre.n_num + 2 * LINE_H
        for h in HIDDEN:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(DROPOUT)]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))
        self.apply(self._init)

    @staticmethod
    def _init(m):                                     # Xavier initialization
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.xavier_uniform_(m.weight)
        elif isinstance(m, nn.LSTM):
            for name, p in m.named_parameters():
                if 'weight' in name: nn.init.xavier_uniform_(p)
                else:
                    nn.init.zeros_(p)
                    if name.startswith('bias_ih'): p.data[m.hidden_size:2 * m.hidden_size] = 1.0     # forget-gate bias = 1

    def line_vector(self, b):
        """The BiLSTM output at the query train, (pairs, 2 * LINE_H): what one direction has read up to that train, joined
        with what the other direction has read up to it. The padding sits after the last train, so it is never read."""
        if not self.use_line:
            return torch.zeros(b['n_pairs'], 2 * LINE_H, device=b['y'].device)
        pair = torch.arange(b['n_pairs'], device=b['y'].device)
        f, _ = self.line_fwd(torch.relu(self.tok_in(b['x_fwd'])))
        r, _ = self.line_bwd(torch.relu(self.tok_in(b['x_bwd'])))
        return self.line_drop(torch.cat([f[pair, b['q_fwd']], r[pair, b['q_bwd']]], 1))

    def forward(self, b):
        _, (h, _) = self.lstm(b['x_seq'])
        z = torch.cat([h[-1], self.emb_route(b['x_route']), self.emb_dir(b['x_dir']), self.emb_hour(b['x_hour']),
                       self.emb_stop(b['x_stop']), b['x_num'], self.line_vector(b)[b['pair_of_row']]], 1)
        return self.mlp(z).squeeze(1)


def new_model(pre, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    return M2a(pre, use_line=not args.no_line).to(DEVICE)


@torch.no_grad()
def predict(model, d):
    """ŷ in seconds, one per row, in the row order of `d` (rows sorted by pair)."""
    model.eval()
    out = torch.empty(len(d['y']))
    for b in batches(d, 4 * PAIRS, shuffle=False):
        out[b['rows'][:b['n_real']].cpu()] = model(b)[:b['n_real']].cpu() * Y_SCALE
    return out


def band_table(errors, horizon):
    rows = []
    for lo, hi in BANDS + [(0, 30)]:
        m = (horizon >= lo * 60) & (horizon < hi * 60)
        row = {'band (min)': f'{lo}–{hi}' if (lo, hi) != (0, 30) else 'all', 'n': int(m.sum())}
        for name, e in errors.items():
            e = e[m]; e = e[~np.isnan(e)]
            row[f'{name} MAE'] = float(np.abs(e).mean()) if len(e) else float('nan')
            row[f'{name} ≤60s'] = float((np.abs(e) <= 60).mean()) if len(e) else float('nan')
            row[f'{name} bias'] = float(e.mean()) if len(e) else float('nan')
        rows.append(row)
    return pd.DataFrame(rows).round(2)


# ------------------------------------------------------------------ predictions with saved weights (no training)
if args.predict:
    seeds = args.seeds or [args.seed]
    ckpts = [torch.load(os.path.join(args.out, f'{NAME}_s{s}_{args.weights}.pt'), map_location=DEVICE, weights_only=False) for s in seeds]
    pre = Pre.from_json(ckpts[0]['preproc'])
    df, line = load(args.predict, for_predict=True)
    d = pre.tensors(df, line)
    print(f'{args.predict}: {len(df):,} rows, {len(d["s0"]):,} (train, moment) pairs, {len(line):,} line tokens | '
          f'pairs with no snapshot: {pre.last_missing:.4%}', flush=True)
    yhat = torch.zeros(len(df))
    for s, c in zip(seeds, ckpts):
        m = new_model(pre, s); m.load_state_dict(c['model'])
        yhat += predict(m, d) / len(seeds)
    out = df[ID_COLS + ['base', 'row']].copy()
    out['yhat'] = yhat.numpy().astype('float32')
    assert out['yhat'].notna().all()
    out['pred_arrival'] = out['t'] + out['base'] + out['yhat'].astype('float64')
    out = out.sort_values('row').drop(columns='row').reset_index(drop=True)          # the row order of the rows file
    path = os.path.join(args.out, f'{NAME}{"_final" if args.weights == "final" else ""}_{args.predict}_pred.parquet')
    out.to_parquet(path, index=False)
    print(f'wrote {path}: {len(out):,} rows | {NAME}, seeds {seeds}, weights: {args.weights}')
    raise SystemExit


# ------------------------------------------------------------------ final fit: training + validation weeks, fixed epochs
if args.final_fit:
    ck = torch.load(os.path.join(args.out, f'{TAG}_pretrain.pt'), map_location=DEVICE, weights_only=False)
    pre = Pre.from_json(ck['preproc'])
    df, line = load('train+val')
    d = pre.tensors(df, line)
    model = new_model(pre, args.seed); model.load_state_dict(ck['model'])
    print(f'FINAL FIT from {TAG}_pretrain.pt: {len(df):,} rows (training + validation weeks), {args.final_epochs} epochs, no validation', flush=True)
    opt, log = torch.optim.Adam(model.parameters(), lr=FINETUNE['lr']), []
    for ep in range(1, args.final_epochs + 1):
        model.train(); t0 = time.time(); tot = n = 0
        for b in batches(d, PAIRS, shuffle=True):
            opt.zero_grad(set_to_none=True)
            loss = ((model(b) - b['y']).abs() * b['w']).sum() / b['n_real']
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * b['n_real']; n += b['n_real']
        log.append(dict(stage='final', epoch=ep, train_mae_s=tot / n * Y_SCALE, lr=FINETUNE['lr']))
        print(f'[final] epoch {ep:2d}  train MAE {tot / n * Y_SCALE:6.2f}s  (no validation: final fit)  {time.time() - t0:.0f}s', flush=True)
    torch.save({'model': model.state_dict(), 'stage': 'final', 'val_mae_s': None, 'preproc': pre.to_json(), 'no_line': args.no_line,
                'final_epochs': args.final_epochs}, os.path.join(args.out, f'{TAG}_final.pt'))
    pd.DataFrame(log).to_csv(os.path.join(args.out, f'{TAG}_final_train_log.csv'), index=False)
    raise SystemExit


# ------------------------------------------------------------------ training
t0 = time.time()
frames = {k: load(k) for k in ('history', 'train', 'val')}
pre = Pre().fit(*frames['history'])
T = {}
for k, (df, line) in frames.items():
    T[k] = pre.tensors(df, line)
    print(f'{k:8s} {len(df):>10,d} rows | {len(T[k]["s0"]):>9,d} pairs | {len(line):>10,d} line tokens | '
          f'trains per line: median {int(line.groupby(SNAP, sort=False).size().median())} | pairs with no snapshot: {pre.last_missing:.4%}', flush=True)
vdf = frames['val'][0]
y_val, horizon = vdf['y'].to_numpy('float64'), vdf['lead'].to_numpy('float64')
del frames
print(f'data ready in {time.time() - t0:.0f}s', flush=True)


def val_mae(model):
    return float(np.abs(predict(model, T['val']).numpy() - y_val).mean())


def train_stage(model, train_t, stage, lr, epochs, patience, ckpt):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(1, patience // 2))
    best, bad, log = float('inf'), 0, []
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); tot = n = 0
        for b in batches(train_t, PAIRS, shuffle=True):
            if b['n_real'] < 2: continue
            opt.zero_grad(set_to_none=True)
            loss = ((model(b) - b['y']).abs() * b['w']).sum() / b['n_real']          # mean absolute error over the real rows
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * b['n_real']; n += b['n_real']
        v = val_mae(model); sched.step(v)
        log.append(dict(stage=stage, epoch=ep, train_mae_s=tot / n * Y_SCALE, val_mae_s=v, lr=opt.param_groups[0]['lr']))
        print(f'[{stage}] epoch {ep:2d}  train MAE {tot / n * Y_SCALE:6.2f}s  val MAE {v:6.2f}s  lr {opt.param_groups[0]["lr"]:.1e}  {time.time() - t0:.0f}s', flush=True)
        if v < best - 0.05:
            best, bad = v, 0
            torch.save({'model': model.state_dict(), 'stage': stage, 'val_mae_s': v, 'preproc': pre.to_json(), 'no_line': args.no_line,
                        'config': dict(LSTM_UNITS=LSTM_UNITS, ROUTE_EMB=ROUTE_EMB, STOP_EMB=STOP_EMB, HIDDEN=HIDDEN, DROPOUT=DROPOUT,
                                       TOK_D=TOK_D, LINE_H=LINE_H, L_TOK=L_TOK, POS_SCALE=POS_SCALE, Y_SCALE=Y_SCALE)}, ckpt)
        else:
            bad += 1
            if bad >= patience: print(f'[{stage}] early stop; best val MAE {best:.2f}s', flush=True); break
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=False)['model'])
    return pd.DataFrame(log)


model = new_model(pre, args.seed)
print(f'parameters: {sum(p.numel() for p in model.parameters()):,} | line part: '
      f'{sum(p.numel() for m in (model.tok_in, model.line_fwd, model.line_bwd) for p in m.parameters()):,}', flush=True)
logs = [train_stage(model, T['history'], 'pretrain', ckpt=os.path.join(args.out, f'{TAG}_pretrain.pt'), **PRETRAIN),
        train_stage(model, T['train'], 'finetune', ckpt=os.path.join(args.out, f'{TAG}_finetune.pt'), **FINETUNE)]
pd.concat(logs).to_csv(os.path.join(args.out, f'{TAG}_train_log.csv'), index=False)

yhat = predict(model, T['val']).numpy()
errors = {'M2a': yhat - y_val, 'B1': -y_val, 'B0 MTA': (vdf['mta_pred'] - vdf['t_b']).to_numpy('float64')}
table = band_table(errors, horizon)
table.to_csv(os.path.join(args.out, f'{TAG}_val_table.csv'), index=False)
if not args.max_pairs:
    by_file_order = np.empty(len(yhat), 'float32'); by_file_order[vdf['row'].to_numpy()] = yhat
    np.save(os.path.join(args.out, f'{TAG}_val_pred.npy'), by_file_order)         # ŷ in seconds, row order of val.parquet
print(table.to_string(index=False))
print(f'{TAG}: validation MAE {np.abs(errors["M2a"]).mean():.2f}s | total {time.time() - t0:.0f}s', flush=True)
