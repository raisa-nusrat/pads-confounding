import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from common import d_full, d_controlled, d_matched, bootstrap_plan, boot_auc, ci, OUT, DATA

EPOCHS, BATCH, LR, WEIGHT_DECAY, EMB = 25, 32, 2e-3, 1e-2, 64
N_DRAWS = int(os.environ.get("PADS_CNN_DRAWS", "3"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
signals = np.load(os.path.join(DATA, "signals.npy"), mmap_mode="r")
N_SEG = signals.shape[1]

def fit_scale(x):
    x = x - x.mean(axis=-1, keepdims=True)
    acc = np.sqrt((x[:, :, :, 0:3] ** 2).mean(axis=(0, 2, 3, 4)))
    gyr = np.sqrt((x[:, :, :, 3:6] ** 2).mean(axis=(0, 2, 3, 4)))
    scale = np.concatenate([np.repeat(acc[:, None], 3, 1), np.repeat(gyr[:, None], 3, 1)], axis=1)
    return scale[:, None, :, None].astype(np.float32)

def normalize(x, scale):
    x = x - x.mean(axis=-1, keepdims=True)
    return np.arcsinh(x / scale).astype(np.float32)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        def block(c_in, c_out, k):
            return nn.Sequential(nn.Conv1d(c_in, c_out, k, stride=2, padding=k // 2), nn.BatchNorm1d(c_out), nn.ReLU())
        self.net = nn.Sequential(nn.AvgPool1d(2), block(6, 24, 9), block(24, 48, 7), block(48, 64, 5))
        self.out = nn.Linear(128, EMB)

    def forward(self, x):
        h = self.net(x)
        return self.out(torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1))

class BilateralNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.task_emb = nn.Embedding(N_SEG, EMB)
        self.combine = nn.Sequential(nn.Linear(2 * EMB, EMB), nn.ReLU(), nn.Dropout(0.3))
        self.attention = nn.Linear(EMB, 1)
        self.head = nn.Linear(EMB, 1)

    def forward(self, x):
        B, S, W, C, T = x.shape
        e = self.encoder(x.reshape(B * S * W, C, T)).reshape(B, S, W, EMB)
        eL, eR = e[:, :, 0], e[:, :, 1]
        z = self.combine(torch.cat([eL + eR, (eL - eR).abs()], dim=2)) + self.task_emb.weight[None]
        w = torch.softmax(self.attention(z), dim=1)
        return self.head((w * z).sum(dim=1)).squeeze(1)

def train_and_predict(x_tr, y_tr, x_te, seed):
    torch.manual_seed(seed)
    scale = fit_scale(x_tr)
    x_tr = torch.tensor(normalize(x_tr, scale)); x_te = torch.tensor(normalize(x_te, scale))
    y_tr = torch.tensor(y_tr, dtype=torch.float32)
    model = BilateralNet().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * int(np.ceil(len(y_tr) / BATCH)))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=((len(y_tr) - y_tr.sum()) / y_tr.sum()).to(DEVICE))
    for _ in range(EPOCHS):
        model.train()
        order = torch.randperm(len(y_tr))
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            xb = x_tr[idx].to(DEVICE); yb = y_tr[idx].to(DEVICE)
            xb = torch.roll(xb, int(torch.randint(0, xb.shape[-1], (1,))), dims=-1)
            xb = xb * (0.9 + 0.2 * torch.rand(len(idx), 1, 1, 1, 1, device=DEVICE))
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(model(x_te[i:i + 64].to(DEVICE))).cpu()
                          for i in range(0, len(x_te), 64)]).numpy()

def oof_cnn(design, seed):
    x = np.asarray(signals[design.ids - 1])
    p = np.zeros(len(design.y))
    for f, (tr, te) in enumerate(design.folds(seed)):
        p[te] = train_and_predict(x[tr], design.y[tr], x[te], seed * 10 + f)
    return p

if __name__ == "__main__":
    import sys
    print("Device:", DEVICE)
    out = f"{OUT}/a7_cnn.csv"
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    done = {(r["task"], r["setting"]) for r in rows}
    wanted = sys.argv[1:] or ["PD vs DD", "PD vs HC"]
    for a, b in [("PD", "DD"), ("PD", "HC")]:
        if f"{a} vs {b}" not in wanted:
            continue
        for setting, maker in [("FULL", lambda s: d_full(a, b)), ("CONTROLLED", lambda s: d_controlled(a, b, s)),
                               ("MATCHED", lambda s: d_matched(a, b, s))]:
            if (f"{a} vs {b}", setting) in done:
                print(f"  skip {a} vs {b} | {setting} (already in a7_cnn.csv)")
                continue
            designs = [maker(s) for s in range(N_DRAWS)]
            scores = []
            for s, d in enumerate(designs):
                scores.append(oof_cnn(d, s))
                print(f"  {a} vs {b} | {setting} | draw {s + 1}/{N_DRAWS}: AUC {roc_auc_score(d.y, scores[-1]):.3f}", flush=True)
            auc = np.mean([roc_auc_score(d.y, sc) for d, sc in zip(designs, scores)])
            lo, hi = ci(boot_auc(scores, designs, bootstrap_plan(designs)))
            print(f"=== CNN {a} vs {b} | {setting}: AUC {auc:.3f} [{lo:.3f}-{hi:.3f}] ===", flush=True)
            rows.append(dict(task=f"{a} vs {b}", setting=setting, model="bilateral CNN", auc=auc, ci_low=lo, ci_high=hi))
            pd.DataFrame(rows).to_csv(out, index=False)
