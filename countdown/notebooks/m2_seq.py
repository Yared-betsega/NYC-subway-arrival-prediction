"""M2 on the shared rows: one train at one moment, ALL its later stops predicted in one pass.

The shared rows hold each train about once every 10 minutes, so "every train on the line at the same moment"
is not in them; a true line-wide input must come from the row pipeline. What the rows do hold is, for each
(train, moment p), the ordered list of its target stops (about 10). This script groups the rows that way and
runs a sequence model ACROSS THE TARGET STOPS of one train:

    train state (sd8…sd1 via LSTM, elapsed, overdue, dev1, dev3, gap, route, direction, hour)  → train vector
    per target stop: base, n_stops, ahead_dev, ahead_pace, ahead_frac, ahead_since              → stop features
    [stop features + train vector] for stop 1 … stop k  →  LSTM (M2a)  or  transformer (M2b)  →  ŷ for every stop

IMPORTANT, direction of reading. A row exists only if the train truly reached that stop within 30 minutes, so the
LIST of stops of a train depends on the outcome: if a stop that is usually 28 minutes away is in the list, the train
was on time. A model that reads the stops in both directions (a BiLSTM over the stops, or full self-attention) can
use the far stops to predict the near ones and so reads the answer off the list. That is leakage and would not hold
on the live board. Here every stop's prediction uses only that stop and the NEARER ones: the LSTM over the stops runs
near → far only, and the transformer uses a causal attention mask. The model then knows exactly what M1 knows, plus
the features of the nearer stops. The bidirectional part of M2a is where it is safe: over the train's own PAST
delays sd8…sd1. `--bidirectional` switches the leak back on, for measuring its size only.

Same rows, same label, same L1 loss and the same validation scoring as M1, so the numbers are directly comparable.
Course techniques: Adam, dropout, batch norm, Xavier initialisation. Pretrain on history, fine-tune on the
training week, early-stop on the validation week. The test week is never loaded (asserted).

Final fit (`--final-fit`): the model for the test week. Starts from the pretrained checkpoint of the same seed and
fine-tunes on the training week AND the validation week (Oct 31 – Nov 14) for a fixed number of epochs, with no
early stopping, since no week is left to judge on. It has no validation score by construction.

Run:  python3 m2_seq.py --net lstm --rows countdown/data/rows --out countdown/data/models/m2
      python3 m2_seq.py --net transformer ...          (same input, only the network differs)
      python3 m2_seq.py --net transformer --seed 8 --final-fit

Predictions (`--predict test --seeds 8 101 102 103 104`): loads the saved weights of those seeds (final fit by default),
averages them, and writes one prediction per row of rows/test*.parquet. Features only: labels and the MTA prediction
are not read, and nothing is scored here; the official numbers come from score.py.
"""
import argparse, glob, json, math, os, random, time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument('--net', choices=['lstm', 'transformer'], default='lstm')
ap.add_argument('--bidirectional', action='store_true', help='DIAGNOSTIC ONLY: read the stops in both directions (leaks the outcome)')
ap.add_argument('--rows', default='countdown/data/rows')
ap.add_argument('--out', default='countdown/data/models/m2')
ap.add_argument('--seed', type=int, default=8)
ap.add_argument('--max-groups', type=int, default=0, help='subsample groups per split (quick trials)')
ap.add_argument('--epochs', type=int, default=0, help='cap the epochs of both stages (quick trials)')
ap.add_argument('--device', default='')
ap.add_argument('--final-fit', action='store_true', help='fine-tune on training + validation weeks for a fixed number of epochs (model for the test week)')
ap.add_argument('--predict', default='', help="write predictions for rows/<split>*.parquet with saved weights (no training): 'test', or 'val' as a plumbing check")
ap.add_argument('--seeds', type=int, nargs='+', default=None, help='with --predict: the seeds to average (default: --seed)')
ap.add_argument('--weights', choices=['final', 'finetune'], default='final', help='with --predict: final-fit weights (test week) or validation-mode weights')
ap.add_argument('--final-epochs', type=int, default=12, help='epochs of the final fit; about the number of weight updates at which the validated runs stopped (18-27 epochs on one week)')
args = ap.parse_args()

NY = ZoneInfo('America/New_York')
TEST_WEEK_START = datetime(2026, 11, 15, tzinfo=NY).timestamp()
Y_SCALE, D, BATCH, L_MAX = 60.0, 64, 1024, 32
PRETRAIN, FINETUNE = dict(lr=1e-3, epochs=20, patience=4), dict(lr=2e-4, epochs=30, patience=6)
if args.epochs: PRETRAIN['epochs'] = FINETUNE['epochs'] = args.epochs
BANDS = [(0, 2), (2, 5), (5, 10), (10, 20), (20, 30)]
SEQ = [f'sd{i}' for i in range(8, 0, -1)]                       # oldest → newest
TRAIN_NUM = ['elapsed', 'overdue', 'dev1', 'dev3', 'gap', 'weekend']          # the same for every stop of the group
STOP_NUM = ['base', 'n_stops', 'ahead_dev', 'ahead_pace', 'ahead_frac', 'ahead_since']   # one value per target stop
NEVER_INPUT = {'y', 't_b', 'lead', 'mta_pred'}
assert not (set(SEQ + TRAIN_NUM + STOP_NUM) & NEVER_INPUT)

DEVICE = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'))
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
os.makedirs(args.out, exist_ok=True)
TAG = f'm2_{args.net}{"_LEAKY-bidirectional" if args.bidirectional else ""}_s{args.seed}'
print(f'{TAG} | device {DEVICE} | torch {torch.__version__}', flush=True)

# ------------------------------------------------------------------ loading and grouping
ID_COLS = ['trip', 'p', 'stop_id_b', 't']                       # what identifies a row in a prediction file

def load(name, for_predict=False):
    files = sorted(glob.glob(os.path.join(args.rows, f'{name}*.parquet')))
    assert files, f'no files for {name}'
    if for_predict:                              # features only: no label, no lead, no MTA prediction
        cols = ID_COLS + ['route', 'direction', 'hour'] + SEQ + TRAIN_NUM + STOP_NUM
        df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
        if df['p'].max() >= TEST_WEEK_START:
            assert datetime.now(NY) >= datetime(2026, 11, 22, tzinfo=NY), 'the test week is sealed until Nov 22'
            if args.weights != 'final': print('WARNING: test-week rows with validation-mode weights; the test-week model is the final fit', flush=True)
        df['y'] = 0.0                            # placeholder so transform() runs; never used
        df['row'] = np.arange(len(df))           # position in the file, to write predictions back in file order
    else:
        cols = ['trip', 'p', 'route', 'direction', 'hour', 'y', 'lead', 't_b'] + SEQ + TRAIN_NUM + STOP_NUM
        df = pd.concat([pd.read_parquet(f, columns=cols + (['mta_pred'] if name != 'history' else [])) for f in files], ignore_index=True)
        assert df['p'].max() < TEST_WEEK_START, f'{name}: contains rows from the test week. Refusing.'
    df['g'] = df.groupby(['trip', 'p'], sort=False).ngroup()         # one group = one train at one moment
    if args.max_groups and df['g'].max() >= args.max_groups:
        keep = np.random.default_rng(args.seed).choice(df['g'].max() + 1, args.max_groups, replace=False)
        df = df[df['g'].isin(keep)].reset_index(drop=True); df['g'] = df.groupby(['trip', 'p'], sort=False).ngroup()
    if not for_predict: df = df.drop(columns=['trip'])
    df['pos'] = df.groupby('g')['n_stops'].rank(method='first').astype('int64') - 1          # 0 = nearest target stop
    assert not for_predict or df['pos'].max() < L_MAX, 'a train has more target stops than L_MAX: a row would get no prediction'
    df = df[df['pos'] < L_MAX].reset_index(drop=True)
    print(f'{name:8s} {len(df):>10,d} rows in {df["g"].max() + 1:>9,d} groups | stops per group: mean {len(df) / (df["g"].max() + 1):.1f}, max {df["pos"].max() + 1}', flush=True)
    return df

SEEDS = args.seeds or [args.seed]
weights_path = lambda seed: os.path.join(args.out, f'm2_{args.net}_s{seed}_{args.weights}.pt')
if args.predict:
    assert not args.bidirectional and not args.max_groups
    splits = {args.predict: load(args.predict, for_predict=True)}
else:
    splits = {k: load(k) for k in ('history', 'train', 'val')}

class Pre:
    def fit(self, df):
        self.routes = {r: i + 1 for i, r in enumerate(sorted(df['route'].astype(str).unique()))}
        self.dirs = {str(d): i + 1 for i, d in enumerate(sorted(df['direction'].astype(str).unique()))}
        num = df[TRAIN_NUM + STOP_NUM].astype('float64')
        self.mean = num.mean().fillna(0).to_dict(); self.std = num.std().replace(0, 1).fillna(1).to_dict()
        self.nan_cols = [c for c in TRAIN_NUM + STOP_NUM if num[c].isna().any()]
        s = df[SEQ].to_numpy('float64'); self.seq_mean = float(np.nanmean(s)); self.seq_std = float(np.nanstd(s) or 1.0)
        return self
    def cols(self, group):                       # numeric columns followed by their NaN flags
        return group + [c + '_isnan' for c in group if c in self.nan_cols]
    def transform(self, df):
        G, L = int(df['g'].max()) + 1, int(df['pos'].max()) + 1
        g, pos = df['g'].to_numpy(), df['pos'].to_numpy()
        z = lambda c: np.nan_to_num(np.clip(((df[c].astype('float64') - self.mean[c]) / self.std[c]).to_numpy('float32'), -10, 10))
        feats = lambda group: np.stack([z(c) for c in group] + [df[c].isna().to_numpy('float32') for c in group if c in self.nan_cols], 1)
        first = pos == 0                                                    # one row per group carries the train-level values
        gi = g[first]
        seq = (df.loc[first, SEQ].to_numpy('float32') - self.seq_mean) / self.seq_std
        x_seq = np.zeros((G, 8, 2), 'float32'); x_seq[gi] = np.stack([np.nan_to_num(np.clip(seq, -10, 10)), (~np.isnan(seq)).astype('float32')], -1)
        tn = feats(TRAIN_NUM); x_train = np.zeros((G, tn.shape[1]), 'float32'); x_train[gi] = tn[first]
        sn = feats(STOP_NUM); x_stop = np.zeros((G, L, sn.shape[1]), 'float32'); x_stop[g, pos] = sn
        cat = lambda col, vocab: df.loc[first, col].astype(str).map(vocab).fillna(0).astype('int64').to_numpy()
        x_route = np.zeros(G, 'int64'); x_route[gi] = cat('route', self.routes)
        x_dir = np.zeros(G, 'int64'); x_dir[gi] = cat('direction', self.dirs)
        x_hour = np.zeros(G, 'int64'); x_hour[gi] = np.floor(df.loc[first, 'hour'].astype('float64')).clip(0, 23).astype('int64').to_numpy() + 1
        y = np.zeros((G, L), 'float32'); y[g, pos] = df['y'].to_numpy('float32') / Y_SCALE
        mask = np.zeros((G, L), bool); mask[g, pos] = True
        t = dict(x_seq=x_seq, x_train=x_train, x_stop=x_stop, x_route=x_route, x_dir=x_dir, x_hour=x_hour, y=y, mask=mask)
        t = {k: torch.from_numpy(v) for k, v in t.items()}
        t['row_g'], t['row_pos'] = torch.from_numpy(g), torch.from_numpy(pos)      # to put predictions back in row order (CPU)
        return t

if args.predict:                                 # the statistics the weights were trained with, from the checkpoint
    saved = [torch.load(weights_path(seed), map_location='cpu')['preproc'] for seed in SEEDS]
    assert all(x == saved[0] for x in saved), 'the seeds were not trained with the same preprocessing'
    pre = Pre(); pre.__dict__.update(json.loads(saved[0]))
else:
    pre = Pre().fit(splits['history'])
T = {k: pre.transform(v) for k, v in splits.items()}
KEYS = ('x_seq', 'x_train', 'x_stop', 'x_route', 'x_dir', 'x_hour', 'y', 'mask')
for t in T.values():
    for k in KEYS: t[k] = t[k].to(DEVICE)
_any = next(iter(T.values()))
N_TRAIN, N_STOP = _any['x_train'].shape[1], _any['x_stop'].shape[2]
import gc
if not args.predict:
    del splits['history'], splits['train']; gc.collect()      # only the validation frame is needed from here on
print('train-level features:', pre.cols(TRAIN_NUM), '\nstop-level features: ', pre.cols(STOP_NUM), flush=True)

def batches(t, batch, shuffle):
    n = len(t['x_route']); dev = t['x_route'].device
    idx = (torch.randperm(n) if shuffle else torch.arange(n)).to(dev)
    for i in range(0, n, batch):
        j = idx[i:i + batch]
        if shuffle and len(j) < batch: break                                # training: full batches only, so shapes never change
        yield {k: t[k][j] for k in KEYS}

# ------------------------------------------------------------------ model
class MaskedBatchNorm(nn.Module):
    # Batch norm over a (B, L, C) grid that ignores padded positions. Keeping the grid (instead of selecting the
    # real stops) keeps every tensor shape fixed, which the Apple GPU backend needs: it caches per shape.
    def __init__(self, c, momentum=0.1, eps=1e-5):
        super().__init__(); self.g = nn.Parameter(torch.ones(c)); self.b = nn.Parameter(torch.zeros(c))
        self.register_buffer('rm', torch.zeros(c)); self.register_buffer('rv', torch.ones(c)); self.momentum, self.eps = momentum, eps
    def forward(self, x, m):
        if self.training:
            w = m[:, :, None].to(x.dtype); n = w.sum().clamp(min=1.0)
            mean = (x * w).sum((0, 1)) / n; var = (((x - mean) ** 2) * w).sum((0, 1)) / n
            with torch.no_grad():
                self.rm.mul_(1 - self.momentum).add_(self.momentum * mean); self.rv.mul_(1 - self.momentum).add_(self.momentum * var)
        else:
            mean, var = self.rm, self.rv
        return (x - mean) / torch.sqrt(var + self.eps) * self.g + self.b

class M2(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.sd_lstm = nn.LSTM(2, D // 2, batch_first=True, bidirectional=True)   # BiLSTM over the train's own PAST delays (safe)
        self.emb_route = nn.Embedding(len(pre.routes) + 1, 16, padding_idx=0)
        self.emb_dir = nn.Embedding(len(pre.dirs) + 1, 2, padding_idx=0)
        self.emb_hour = nn.Embedding(25, 4, padding_idx=0)
        self.train_mlp = nn.Sequential(nn.Linear(D + 16 + 2 + 4 + N_TRAIN, D), nn.BatchNorm1d(D), nn.ReLU(), nn.Dropout(0.1))
        self.stop_in = nn.Linear(N_STOP + D, D)                               # one vector per target stop
        bi = args.bidirectional
        if net == 'lstm':                                                     # over the upcoming stops, near → far only
            self.seq = nn.LSTM(D, D if bi else 2 * D, num_layers=2, batch_first=True, bidirectional=bi, dropout=0.1)
            d_seq = 2 * D
        else:
            self.pos = nn.Embedding(L_MAX, D)
            layer = nn.TransformerEncoderLayer(d_model=D, nhead=4, dim_feedforward=2 * D, dropout=0.1, batch_first=True, norm_first=True)
            self.seq = nn.TransformerEncoder(layer, num_layers=3, enable_nested_tensor=False)
            d_seq = D
        self.head1 = nn.Linear(d_seq + D, 128); self.head_bn = MaskedBatchNorm(128); self.head_drop = nn.Dropout(0.1); self.head2 = nn.Linear(128, 1)
        self.apply(self._init)

    @staticmethod
    def _init(m):                                                             # Xavier initialisation
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.xavier_uniform_(m.weight)
        elif isinstance(m, nn.LSTM):
            for name, p in m.named_parameters():
                if 'weight' in name: nn.init.xavier_uniform_(p)
                elif 'bias' in name:
                    nn.init.zeros_(p)
                    if name.startswith('bias_ih'): p.data[m.hidden_size:2 * m.hidden_size] = 1.0     # forget-gate bias

    def forward(self, b):
        _, (h, _) = self.sd_lstm(b['x_seq'])
        v = self.train_mlp(torch.cat([h[-2], h[-1], self.emb_route(b['x_route']), self.emb_dir(b['x_dir']), self.emb_hour(b['x_hour']), b['x_train']], 1))   # (B, D)
        B, L = b['mask'].shape
        vv = v[:, None, :].expand(B, L, D)
        s = torch.relu(self.stop_in(torch.cat([b['x_stop'], vv], 2)))          # (B, L, D)
        s = s * b['mask'][:, :, None]                                          # padded stops carry nothing
        if self.net == 'lstm':
            out, _ = self.seq(s)                                               # stop k sees stops 1 … k only
        else:
            causal = None if args.bidirectional else torch.triu(torch.ones(L, L, dtype=torch.bool, device=s.device), 1)
            out = self.seq(s + self.pos(torch.arange(L, device=s.device))[None], mask=causal, src_key_padding_mask=~b['mask'])
        z = self.head_drop(torch.relu(self.head_bn(self.head1(torch.cat([out, vv], 2)), b['mask'])))
        return self.head2(z).squeeze(2)                                        # (B, L): one ŷ per stop; padded positions are ignored by the loss

# ------------------------------------------------------------------ metrics and training
@torch.no_grad()
def predict(model, t):
    # returns ŷ in seconds as a (G, L) CPU tensor
    model.eval(); G, L = t['mask'].shape; out = torch.zeros(G, L)
    i = 0
    for b in batches(t, 4096, False):
        n, l = b['mask'].shape
        out[i:i + n, :l] = model(b).cpu(); i += n
    return out * Y_SCALE

def val_mae(model, t):
    m = t['mask'].cpu(); return float((predict(model, t)[m] - t['y'].cpu()[m] * Y_SCALE).abs().mean())

def train_stage(model, train_t, val_t, stage, lr, epochs, patience, ckpt):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(1, patience // 2))
    best, bad, log = float('inf'), 0, []
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); tot = n = 0
        for b in batches(train_t, BATCH, True):
            opt.zero_grad(set_to_none=True)
            w = b['mask'].to(torch.float32); k = w.sum()
            loss = ((model(b) - b['y']).abs() * w).sum() / k                 # mean absolute error over the real stops
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += loss.item() * float(k); n += float(k)                    # .item() also drains the GPU queue every step
        v = val_mae(model, val_t); sched.step(v)
        log.append(dict(stage=stage, epoch=ep, train_mae_s=tot / n * Y_SCALE, val_mae_s=v, lr=opt.param_groups[0]['lr']))
        print(f'[{stage}] epoch {ep:2d}  train MAE {tot / n * Y_SCALE:6.1f}s  val MAE {v:6.2f}s  lr {opt.param_groups[0]["lr"]:.1e}  {time.time() - t0:.0f}s', flush=True)
        if v < best - 0.05:
            best, bad = v, 0; torch.save({'model': model.state_dict(), 'net': args.net, 'stage': stage, 'val_mae_s': v, 'preproc': json.dumps(pre.__dict__)}, ckpt)
        else:
            bad += 1
            if bad >= patience: print(f'[{stage}] early stop; best val MAE {best:.2f}s', flush=True); break
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE)['model'])
    return pd.DataFrame(log)

def fit_fixed(model, train_t, stage, lr, epochs, ckpt):
    # Final fit: a fixed number of epochs, no validation set, no early stopping. Saves the last state.
    opt = torch.optim.Adam(model.parameters(), lr=lr); log = []
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); tot = n = 0
        for b in batches(train_t, BATCH, True):
            opt.zero_grad(set_to_none=True)
            w = b['mask'].to(torch.float32); k = w.sum()
            loss = ((model(b) - b['y']).abs() * w).sum() / k
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += loss.item() * float(k); n += float(k)
        log.append(dict(stage=stage, epoch=ep, train_mae_s=tot / n * Y_SCALE, val_mae_s=float('nan'), lr=lr))
        print(f'[{stage}] epoch {ep:2d}  train MAE {tot / n * Y_SCALE:6.1f}s  (no validation: final fit)  {time.time() - t0:.0f}s', flush=True)
    torch.save({'model': model.state_dict(), 'net': args.net, 'stage': stage, 'val_mae_s': None, 'preproc': json.dumps(pre.__dict__)}, ckpt)
    return pd.DataFrame(log)

def pad_stops(x, L):                             # pad the stop axis (dimension 1) of a (G, L', …) tensor to L
    if x.dim() < 2 or x.shape[1] == L: return x
    out = torch.zeros((x.shape[0], L) + tuple(x.shape[2:]), dtype=x.dtype, device=x.device); out[:, :x.shape[1]] = x
    return out

if args.predict:                                 # saved weights → one prediction per row; no training, no scoring
    pt, pdf = T[args.predict], splits[args.predict]
    total = torch.zeros(pt['mask'].shape)
    for seed in SEEDS:
        m = M2(args.net).to(DEVICE); m.load_state_dict(torch.load(weights_path(seed), map_location=DEVICE)['model'])
        total += predict(m, pt); print('loaded', weights_path(seed), flush=True)
    yhat = (total / len(SEEDS))[pt['row_g'], pt['row_pos']].numpy()               # seconds, one per row of pdf
    out = pdf[ID_COLS + ['base', 'row']].copy(); out['yhat'] = yhat.astype('float32')
    out['pred_arrival'] = out['t'] + out['base'].astype('float64') + out['yhat'].astype('float64')
    out = out.sort_values('row').drop(columns='row').reset_index(drop=True)       # the row order of the file
    assert out['yhat'].notna().all()
    out_path = os.path.join(args.out, f'm2_{args.net}_{args.weights}_{args.predict}_pred.parquet')
    out.to_parquet(out_path, index=False)
    print(f'wrote {out_path}: {len(out):,} rows | {len(SEEDS)} seeds averaged | weights: {args.weights} | '
          f'p {datetime.fromtimestamp(pdf["p"].min(), NY):%Y-%m-%d} → {datetime.fromtimestamp(pdf["p"].max(), NY):%Y-%m-%d}', flush=True)
    raise SystemExit(0)

model = M2(args.net).to(DEVICE)
print('parameters:', sum(p.numel() for p in model.parameters()), flush=True)
t_start = time.time()
if args.final_fit:
    assert not args.bidirectional, 'the bidirectional version leaks the outcome: no final fit'
    ckpt_pre = os.path.join(args.out, f'{TAG}_pretrain.pt')
    if os.path.exists(ckpt_pre):
        model.load_state_dict(torch.load(ckpt_pre, map_location=DEVICE)['model']); print('loaded', ckpt_pre, flush=True); logs = []
    else:                                        # pretraining still early-stops on the validation week
        logs = [train_stage(model, T['history'], T['val'], 'pretrain', ckpt=ckpt_pre, **PRETRAIN)]
    del T['history']; gc.collect()
    L = max(T['train']['mask'].shape[1], T['val']['mask'].shape[1])
    stop_keys = ('x_stop', 'y', 'mask')          # the tensors with a stop axis
    final_t = {k: torch.cat([pad_stops(T[s][k], L) if k in stop_keys else T[s][k] for s in ('train', 'val')]) for k in KEYS}   # Oct 31 – Nov 14
    print(f'FINAL FIT: {len(final_t["x_route"]):,} groups, {int(final_t["mask"].sum()):,} rows (training + validation weeks), {args.final_epochs} epochs', flush=True)
    logs.append(fit_fixed(model, final_t, 'final', lr=FINETUNE['lr'], epochs=args.final_epochs, ckpt=os.path.join(args.out, f'{TAG}_final.pt')))
    pd.concat(logs).to_csv(os.path.join(args.out, f'{TAG}_final_train_log.csv'), index=False)
    print(f'RESULT {json.dumps(dict(model=TAG + "_final", val_mae=None, train_mae_last=round(float(logs[-1]["train_mae_s"].iloc[-1]), 2), minutes=round((time.time() - t_start) / 60, 1)))}', flush=True)
    raise SystemExit(0)                          # no validation table: the validation week was used for training
logs = [train_stage(model, T['history'], T['val'], 'pretrain', ckpt=os.path.join(args.out, f'{TAG}_pretrain.pt'), **PRETRAIN),
        train_stage(model, T['train'], T['val'], 'finetune', ckpt=os.path.join(args.out, f'{TAG}_finetune.pt'), **FINETUNE)]
pd.concat(logs).to_csv(os.path.join(args.out, f'{TAG}_train_log.csv'), index=False)

# ------------------------------------------------------------------ validation table, in the original row order
val, vdf = T['val'], splits['val']
pred_rows = predict(model, val)[val['row_g'], val['row_pos']].numpy()          # ŷ seconds, one per row of the loaded validation frame
y = vdf['y'].to_numpy('float64'); lead = vdf['lead'].to_numpy()
errors = {'M2': pred_rows - y, 'B1': -y, 'B0 MTA': (vdf['mta_pred'] - vdf['t_b']).to_numpy('float64')}
rows = []
for lo, hi in BANDS + [(0, 30)]:
    m = (lead >= lo * 60) & (lead < hi * 60); row = {'band (min)': f'{lo}–{hi}' if (lo, hi) != (0, 30) else 'all', 'n': int(m.sum())}
    for name, e in errors.items():
        e = e[m]; e = e[~np.isnan(e)]
        row[f'{name} MAE'] = round(float(np.abs(e).mean()), 1); row[f'{name} ≤60s'] = round(float((np.abs(e) <= 60).mean()), 3); row[f'{name} bias'] = round(float(e.mean()), 1)
    rows.append(row)
table = pd.DataFrame(rows); table.to_csv(os.path.join(args.out, f'{TAG}_val_table.csv'), index=False)
print(table.to_string(index=False))
keys = vdf[['p', 'route', 'direction', 'n_stops', 'base', 'lead']].copy(); keys['yhat'] = pred_rows.astype('float32'); keys['y'] = vdf['y'].to_numpy()
keys.to_parquet(os.path.join(args.out, f'{TAG}_val_pred.parquet'), index=False)
print(f'RESULT {json.dumps(dict(model=TAG, val_mae=round(float(np.abs(errors["M2"]).mean()), 2), minutes=round((time.time() - t_start) / 60, 1)))}', flush=True)
