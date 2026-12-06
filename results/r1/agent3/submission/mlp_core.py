import numpy as np, torch, torch.nn as nn
def train_mlp(X, Yt, seed=0, hidden=512, drop=0.3, wd=1e-4, epochs=60, lr=1e-3, rank=None, aux=None, n_aux=0, rare_w=0.0, dev='cuda', bs=256, in_drop=0.1):
    torch.manual_seed(seed); np.random.seed(seed)
    Xt = torch.tensor(X, device=dev); Yv = torch.tensor(Yt, device=dev)
    M = Yt.shape[1]
    nc = (Yv>0.5).sum(1); rare = ((nc>=1)&(nc<=3)).float()
    wq = 1 + rare_w*rare
    body = nn.Sequential(nn.Dropout(in_drop), nn.Linear(X.shape[1], hidden), nn.GELU(), nn.Dropout(drop))
    head = nn.Linear(hidden, M)
    mods = [body, head]
    if n_aux: ah = nn.Linear(hidden, n_aux); mods.append(ah); At = torch.tensor(aux, device=dev)
    net = nn.ModuleList(mods).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    n = len(X); steps = epochs*((n+bs-1)//bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    g = torch.Generator(device='cpu'); g.manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g).to(dev)
        for i in range(0, n, bs):
            b = perm[i:i+bs]; h = body(Xt[b]); lo = head(h)
            l = (nn.functional.binary_cross_entropy_with_logits(lo, Yv[b], reduction='none').mean(1)*wq[b]).mean()
            if n_aux: l = l + 0.5*nn.functional.cross_entropy(ah(h), At[b])
            opt.zero_grad(); l.backward(); opt.step(); sch.step()
    net.eval()
    def pred(Xq):
        with torch.no_grad():
            return torch.sigmoid(head(body(torch.tensor(Xq, device=dev)))).cpu().numpy()
    return pred
