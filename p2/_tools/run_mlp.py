#!/usr/bin/env python3
"""run_mlp.py - Baseline P2 dùng PyTorch: MLP + mặt nạ, ModDrop-MLP (kế hoạch 3.7).

Kiến trúc chung (để khác biệt chỉ nằm ở cách huấn luyện):
  mỗi modality m: enc_m = Linear(d_m, h) -> GELU -> Dropout; z_m = enc_m(x_m) * mask_m
  head: [z_I | z_G | z_C | z_B | mask] -> Linear(4h+4, h) -> GELU -> Dropout -> Linear(h, 3)
  mlp_mask : khối vắng = 0 (= mean sau chuẩn hóa), mask là đặc trưng; không bỏ modality khi train
  moddrop  : như trên + khi train bỏ ngẫu nhiên mỗi modality quan sát với xác suất p (giữ >= 1),
             bỏ = khối 0 và mask 0 (giống hệt thiếu tự nhiên)
  mlp_c3   : MLP + mặt nạ + subset-consistency (C3, unco_c3.py): mỗi batch thêm forward trên tập con thật sự
             S ⊂ O (người có >= 2 modality), loss += lam1*CE(S) + lam2*KL(sg[p(O)] || p(S)).
             Nền = cấu hình tốt nhất của mlp_mask ở CÙNG (seed, fold) (cần chạy mlp_mask trước);
             tune 6 cấu hình lam2 x p_keep (lam1 = 1) -> khác biệt so với mlp_mask chỉ do C3.
Train: AdamW, CE có class weight (balanced, tính trên train), early stopping theo val loss (patience 20,
tối đa 300 epoch). Tune <= 8 cấu hình, chọn theo AUC val. Mô hình cuối = cấu hình tốt nhất (không refit).
Đầu ra: <out>/meds_<v>/<model>/seed<k>/fold<f>_preds.csv (+ _config.json); --report-only để gộp.

Song song: --jobs N chạy N (model, seed, fold) cùng lúc bằng tiến trình riêng; bỏ qua fold đã có preds.
Ví dụ (Colab):
  python run_mlp.py --snp-dir p2/v2/snp_pcs --meds none --models mlp_c3 --jobs 8
"""
import argparse, itertools, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p2data import P2Data, FoldPreprocessor, MODS  # noqa: E402
from evalp2 import report, boot_ci  # noqa: E402
from unco_c3 import sample_subsets  # noqa: E402

C3_GRID = [dict(lam1=1.0, lam2=l2, p_keep=pk) for l2, pk in itertools.product((0.1, 0.5, 1.0), (0.5, 0.7))]

GRID = {
    'mlp_mask': [dict(hidden=h, dropout=dr, lr=lr) for h, dr, lr in itertools.product((64, 128), (0.1, 0.3), (1e-3, 3e-4))],
    'moddrop': [dict(hidden=h, dropout=0.2, lr=lr, p_drop=p) for h, lr, p in itertools.product((64, 128), (1e-3, 3e-4), (0.25, 0.5))],
}


class Net(nn.Module):
    def __init__(self, dims, hidden, dropout):
        super().__init__()
        self.enc = nn.ModuleList([nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)) for d in dims])
        self.head = nn.Sequential(nn.Linear(len(dims) * hidden + len(dims), hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, 3))

    def forward(self, xs, mask):
        z = [e(x) * mask[:, j:j + 1] for j, (e, x) in enumerate(zip(self.enc, xs))]
        return self.head(torch.cat(z + [mask], 1))


def moddrop_mask(mask, p, gen):
    """Bỏ mỗi modality quan sát với xác suất p; luôn giữ >= 1 modality quan sát."""
    drop = (torch.rand(mask.shape, generator=gen) < p) & (mask > 0)
    new = mask * (~drop)
    empty = (new.sum(1) == 0) & (mask.sum(1) > 0)
    if empty.any():  # khôi phục 1 modality ngẫu nhiên trong số đang có
        for i in torch.where(empty)[0]:
            obs = torch.where(mask[i] > 0)[0]
            new[i, obs[torch.randint(len(obs), (1,), generator=gen)]] = 1
    return new


def train_one(model_name, cfg, Xtr, Mtr, ytr, Xva, Mva, yva, seed, max_epochs=300, patience=20, bs=64):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    dims = [x.shape[1] for x in Xtr]
    net = Net(dims, cfg['hidden'], cfg['dropout'])
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=1e-4)
    cw = torch.tensor(len(ytr) / (3 * np.bincount(ytr, minlength=3)), dtype=torch.float32)
    Xtr_t = [torch.tensor(x) for x in Xtr]; Xva_t = [torch.tensor(x) for x in Xva]
    Mtr_t = torch.tensor(Mtr, dtype=torch.float32); Mva_t = torch.tensor(Mva, dtype=torch.float32)
    ytr_t = torch.tensor(ytr); yva_t = torch.tensor(yva)
    best, best_state, bad = np.inf, None, 0
    n = len(ytr)
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(n, generator=gen)
        for k in range(0, n, bs):
            idx = perm[k:k + bs]
            m = Mtr_t[idx]
            if model_name == 'moddrop':
                m = moddrop_mask(m, cfg['p_drop'], gen)
            xs = [x[idx] * m[:, j:j + 1] for j, x in enumerate(Xtr_t)]   # khối bị bỏ = 0 như thiếu thật
            logits = net(xs, m)
            loss = F.cross_entropy(logits, ytr_t[idx], weight=cw)
            if 'lam2' in cfg:   # C3: tập con thật sự S ⊂ O, bỏ = khối 0 + mask 0 (như thiếu tự nhiên)
                sub, el = sample_subsets(m > 0, cfg['p_keep'])
                if el.any():
                    r = torch.where(el)[0]
                    ms = sub[r].float()
                    lS = net([x[idx][r] * ms[:, j:j + 1] for j, x in enumerate(Xtr_t)], ms)
                    loss = loss + cfg['lam1'] * F.cross_entropy(lS, ytr_t[idx][r], weight=cw) + cfg['lam2'] * F.kl_div(
                        F.log_softmax(lS, -1), F.softmax(logits[r].detach(), -1), reduction='batchmean')
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = F.cross_entropy(net(Xva_t, Mva_t), yva_t, weight=cw).item()
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, ep + 1


def predict(net, X, M):
    with torch.no_grad():
        L = net([torch.tensor(x) for x in X], torch.tensor(M, dtype=torch.float32))
    return L.numpy(), torch.softmax(L, 1).numpy()


def grid_for(model, out, meds, seed, fold):
    if model != 'mlp_c3':
        return GRID[model]
    f = f'{out}/meds_{meds}/mlp_mask/seed{seed}/fold{fold}_config.json'
    assert os.path.exists(f), f'mlp_c3 cần kết quả mlp_mask của cùng fold: {f}'
    base = json.load(open(f))['best']
    return [dict(base, **c) for c in C3_GRID]


def run_fold(task):
    """Một (model, seed, fold) - chạy được trong tiến trình con."""
    model, wdir, splits, seed, fold, out, meds, snp_dir, nthreads = task
    torch.set_num_threads(nthreads)
    d = f'{out}/meds_{meds}/{model}/seed{seed}'
    if os.path.exists(f'{d}/fold{fold}_preds.csv'):
        return f'{model} seed{seed} fold{fold}: đã có'
    t0 = time.time()
    data = P2Data(wdir, meds_variant=meds)
    co = data.co
    fd = data.folds(splits, seed)[fold]
    if snp_dir:  # SNP-PC của đúng (seed, fold), PCA đã fit trên train của fold
        data.set_snp(snp_dir, seed, fold, splits)
    # tập đánh giá P2: bỏ RID vắng mọi modality (như Flex-MoE, evalp2)
    keep = lambda rs: [r for r in rs if co.at[r, 'pattern'] != 'none']  # noqa: E731
    tr, va, te = keep(fd['train']), keep(fd['val']), keep(fd['test'])
    assert not (set(tr) & set(te)) and not (set(va) & set(te))
    fp = FoldPreprocessor(data).fit(tr)
    (Xtr, Mtr), (Xva, Mva), (Xte, Mte) = (fp.transform(r) for r in (tr, va, te))
    Xtr, Xva, Xte = ([X[m] for m in MODS] for X in (Xtr, Xva, Xte))
    ytr, yva, yte = (data.y.loc[r].values for r in (tr, va, te))
    grid = grid_for(model, out, meds, seed, fold)
    res = []
    for cfg in grid:
        net, ep = train_one(model, cfg, Xtr, Mtr, ytr, Xva, Mva, yva, seed)
        _, Pva = predict(net, Xva, Mva)
        res.append((roc_auc_score(yva, Pva, multi_class='ovr'), cfg, ep, net))
    vauc, cfg, ep, net = max(res, key=lambda r: r[0])
    L, P = predict(net, Xte, Mte)
    df = pd.DataFrame({'RID': te, 'fold': fold, 'seed': seed, 'pattern': co.loc[te, 'pattern'].values, 'y': yte})
    for j, k in enumerate(['CN', 'MCI', 'AD']):
        df[f'logit_{k}'] = L[:, j]; df[f'p_{k}'] = P[:, j]
    os.makedirs(d, exist_ok=True)
    json.dump(dict(model=model, seed=seed, fold=fold, best=cfg, val_auc=vauc, epochs=ep, grid=grid,
                   val_auc_grid=[round(r[0], 4) for r in res], snp=bool(snp_dir),
                   dims=[x.shape[1] for x in Xtr], seconds=round(time.time() - t0, 1), threads=nthreads),
              open(f'{d}/fold{fold}_config.json', 'w'), indent=1)
    df.to_csv(f'{d}/fold{fold}_preds.csv', index=False)   # ghi preds SAU config -> có preds là lần chạy đã xong
    return f'{model} seed{seed} fold{fold} val_auc={vauc:.3f} best={cfg} {time.time() - t0:.0f}s'


def run(model, wdir, splits, seeds, out, meds, folds=None, snp_dir=None, jobs=1):
    folds = folds if folds is not None else [0, 1, 2, 3, 4]
    nthreads = max(1, (os.cpu_count() or 1) // max(1, jobs))
    tasks = [(model, wdir, splits, s, f, out, meds, snp_dir, nthreads) for s in seeds for f in folds]
    if jobs <= 1:
        for t in tasks:
            print(run_fold(t), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            for msg in ex.map(run_fold, tasks):
                print(msg, flush=True)


def summarize(model, out, meds, seeds):
    parts = []
    for s in seeds:
        fs = [f'{out}/meds_{meds}/{model}/seed{s}/fold{f}_preds.csv' for f in range(5)]
        assert all(os.path.exists(f) for f in fs), f'Thiếu fold của seed {s}'
        p = pd.concat(pd.read_csv(f) for f in fs)
        assert p.RID.is_unique
        p.to_csv(f'{out}/meds_{meds}/{model}/seed{s}/preds.csv', index=False)
        parts.append(p)
    preds = pd.concat(parts)
    rep = report(preds)
    lo, hi = boot_ci(preds, 'auc', n_boot=500)
    rep.loc['ALL', 'auc_ci_lo'], rep.loc['ALL', 'auc_ci_hi'] = lo, hi
    rep.to_csv(f'{out}/meds_{meds}/{model}/report.csv')
    print(rep.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wdir', default='p2/v2/w180')
    ap.add_argument('--splits', default='p2/v2/splits')
    ap.add_argument('--out', default='p2/v2/runs')
    ap.add_argument('--models', nargs='+', default=['mlp_mask', 'moddrop'])
    ap.add_argument('--meds', default='none')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--folds', nargs='+', type=int, default=None)
    ap.add_argument('--snp-dir', default=None, help='thư mục make_snp_pcs.py (bắt buộc khi cohort v2)')
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--jobs', type=int, default=1, help='số (seed, fold) chạy song song')
    a = ap.parse_args()
    for m in a.models:
        if not a.report_only:
            run(m, a.wdir, a.splits, a.seeds, a.out, a.meds, a.folds, a.snp_dir, a.jobs)
        if a.report_only or a.folds is None:
            summarize(m, a.out, a.meds, a.seeds)


if __name__ == '__main__':
    main()
