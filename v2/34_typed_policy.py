"""Typed policies, steps 2-3: does a shopper-type-dependent policy predict real moves better, and does the view
matter more for stoppers than for passers?

Data: 33_typed_steps.py (stoppers, glancers, passers snapped to the dense grid; rows.pkl.gz day-level split:
train fits, val early-stops, test reports). One row per move: state, action, previous move, goal (one-hot of
SA / SB / SC / SB-SC pair / EXIT). Stopper visits that start inside their goal's success set are dropped, as in
29_shopper_policy; glancers and passers are kept whole (they never reach a goal).

Model and training are 29_shopper_policy's: an MLP (64-64, GELU, dropout 0.3) on the 16-d PCA of the frozen JEPA
latent of the current view (strict-split encoder, one per seed; the world model is NOT retrained), the goal and the
previous move; AdamW lr 1e-3, wd 1e-2, batch 256, 4000 steps, best val log-loss checked every 100 steps; seeds
7, 8, 9 with the three seeds' probabilities averaged. The only change: the goal one-hot has 5 slots and the
early-stopping set is the val split (29 had no separate val split).
Variants, each with and without the view:
  (a) shared      one policy on all groups, no type input
  (b) shared+type the same with a one-hot of the shopper type (stopper / glancer / passer) as an extra input
  (c) per-type    one policy per group, trained (and early-stopped) on that group only
Baselines: chance; previous-move habit table, shared and per type (train split, add-one).
Metrics on test days, per group (stopper, glancer, passer, non-stopper = glancer+passer, all): mean log-loss per
move, McFadden R^2 = 1 - logloss / log 6, accuracy. 95% CIs: 2000 bootstrap resamples of VISITS, stratified by
type (so between-group differences are valid); every model is scored on the same resamples, so deltas are paired.

(d) Leakage check: the true type is known only after the visit. A multinomial logistic classifier predicts the
type from the first T0 = 3 s of the window (position, speed, turning, head-vs-move, density; no outcome fields).
The typed models are then scored as a mixture p(a) = sum_c q(c | first 3 s) pi_c(a), on the moves that happen
after T0 only, next to (a) and the true-type models on the same moves. Reported separately.

Writes OUT/typed_policy.csv, typed_policy_deltas.csv, typed_policy_d.csv, typed_policy.json, typed_policy.md and
figure comp765_typed_view_effect.png. Run: python 34_typed_policy.py (after 33_typed_steps.py)."""
import importlib
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import human_eval as HE  # noqa: E402
from dense import C, FIG, OUT, SEEDS, save_json  # noqa: E402

P29 = importlib.import_module("29_shopper_policy")
DEV = HE.V1.DEV
GOALS = ["SA", "SB", "SC", "SB/SC", "EXIT"]
TYPES = ["stopper", "glancer", "passer"]
GROUPS = {"stopper": ["stopper"], "glancer": ["glancer"], "passer": ["passer"], "non-stopper": ["glancer", "passer"],
          "all": TYPES}
NONE = P29.NONE
N_A = HE.N_A
N_BOOT = 2000
BOOT_SEED = 0
T0 = 3.0
VARIANTS = ["shared", "shared+type", "per-type"]
ALL_VARIANTS = ["no goal"] + VARIANTS          # control: no goal and no type input (the goal one-hot partly reveals type)
LABEL = {"shared": "(a) shared", "shared+type": "(b) shared + type input", "per-type": "(c) separate policy per type",
         "no goal": "(a0) shared, no goal, no type"}
INPUTS = ("no view", "view", "position")      # position = control: (x, y, sin yaw, cos yaw) of the state, no image


class TypedPolicy(nn.Module):
    """29_shopper_policy.Policy with a 5-slot goal and an optional shopper-type one-hot."""

    def __init__(self, dz, use_view=True, use_type=False, use_goal=True, h=64):
        super().__init__()
        self.use_view, self.use_type, self.use_goal = use_view, use_type, use_goal
        din = (dz if use_view else 0) + (len(GOALS) if use_goal else 0) + 7 + (len(TYPES) if use_type else 0)
        self.net = nn.Sequential(nn.Linear(din, h), nn.GELU(), nn.Dropout(0.3), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.3),
                                 nn.Linear(h, N_A))

    def forward(self, z, goal, prev, typ):
        x = [nn.functional.one_hot(prev, 7).float()]
        if self.use_goal:
            x.append(nn.functional.one_hot(goal, len(GOALS)).float())
        if self.use_type:
            x.append(nn.functional.one_hot(typ, len(TYPES)).float())
        if self.use_view:
            x = [z] + x
        return self.net(torch.cat(x, 1))


def steps_table(env, D):
    rows = []
    for r in D.itertuples():
        if (r.type == "stopper" and r.start_success) or len(r.path) < 2:
            continue
        prev = NONE
        for k, (a, b) in enumerate(zip(r.path[:-1], r.path[1:])):
            act = HE.H15.move_to_action(env, a, b)
            rows.append(dict(visit=r.visit_id, type=r.type, typ=TYPES.index(r.type), split=r.split, day=r.date, state=a,
                             action=act, prev=prev, goal=GOALS.index(r.goal), first=k == 0, t_move=r.path_t[k + 1]))
            prev = act
    return pd.DataFrame(rows)


def tens(d):
    return [torch.tensor(d[c].values, device=DEV) for c in ("state", "action", "prev", "goal", "typ")]


def train_policy(Z, tr, va, use_view, use_type, seed, steps=4000, use_goal=True):
    """29_shopper_policy.train_policy, with the val split as the early-stopping set."""
    torch.manual_seed(seed)
    pol = TypedPolicy(Z.shape[1], use_view, use_type, use_goal).to(DEV)
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-3, weight_decay=1e-2)
    s, a, p, g, c = tens(tr)
    vs, va_, vp, vg, vc = tens(va)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    best, best_state = np.inf, None
    for it in range(steps):
        pol.train()
        i = torch.randint(len(s), (256,), device=DEV, generator=gen)
        loss = nn.functional.cross_entropy(pol(Z[s[i]], g[i], p[i], c[i]), a[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 100 == 99:
            pol.eval()
            with torch.no_grad():
                vl = nn.functional.cross_entropy(pol(Z[vs], vg, vp, vc), va_).item()
            if vl < best:
                best, best_state = vl, {k: v.clone() for k, v in pol.state_dict().items()}
    pol.load_state_dict(best_state)
    return pol.eval()


@torch.no_grad()
def probs(pol, Z, T, typ=None):
    s, _, p, g, c = tens(T)
    if typ is not None:
        c = torch.full_like(c, typ)
    return torch.softmax(pol(Z[s], g, p, c), 1).cpu().numpy()


def habit(tr, T):
    m = np.ones((7, N_A))
    np.add.at(m, (tr.prev.values, tr.action.values), 1)
    m /= m.sum(1, keepdims=True)
    return m[T.prev.values]


# ------------------------------------------------------------------ bootstrap over visits, stratified by type
class Boot:
    def __init__(self, te):
        self.te = te
        self.vis = te.drop_duplicates("visit")[["visit", "type"]].reset_index(drop=True)
        self.vidx = pd.Series(np.arange(len(self.vis)), index=self.vis.visit)[te.visit].values
        rng = np.random.default_rng(BOOT_SEED)
        cols = []
        for t in TYPES:
            ids = np.flatnonzero(self.vis.type.values == t)
            cols.append(ids[rng.integers(0, len(ids), (N_BOOT, len(ids)))])
        self.idx = np.concatenate(cols, 1)                           # (N_BOOT, n_visits), same draws for every model

    def per_visit(self, x):
        return np.bincount(self.vidx, weights=x, minlength=len(self.vis))

    def stat(self, nll, acc, group):
        """Point estimate and bootstrap draws of (log-loss, R2, accuracy) for one group."""
        keep = self.vis.type.isin(GROUPS[group]).values
        n, L, A = self.per_visit(np.ones_like(nll)), self.per_visit(nll), self.per_visit(acc)
        m = keep[self.idx]
        nb, Lb, Ab = (np.where(m, v[self.idx], 0).sum(1) for v in (n, L, A))
        est = dict(nll=L[keep].sum() / n[keep].sum(), acc=A[keep].sum() / n[keep].sum())
        draws = dict(nll=Lb / nb, acc=Ab / nb)
        est["r2"], draws["r2"] = 1 - est["nll"] / np.log(N_A), 1 - draws["nll"] / np.log(N_A)
        return est, draws, int(keep.sum()), int(n[keep].sum())


def ci(d):
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def score_all(P, te, B):
    """P: {model name: probs (n, 6)} -> long table and the bootstrap draws for deltas."""
    y = te.action.values
    rows, draws = [], {}
    for name, p in P.items():
        nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None))
        acc = (p.argmax(1) == y).astype(float)
        for g in GROUPS:
            est, dr, nv, nm = B.stat(nll, acc, g)
            draws[(name, g)] = dr
            r = dict(model=name, group=g, n_visits=nv, n_moves=nm)
            for k in ("nll", "r2", "acc"):
                lo, hi = ci(dr[k])
                r.update({k: float(est[k]), f"{k}_lo": lo, f"{k}_hi": hi})
            rows.append(r)
    return pd.DataFrame(rows), draws


# ------------------------------------------------------------------ (d) type from the first T0 seconds
def early_features(D, rows):
    R = rows.set_index("row")
    t_all, vid_all = R.t, R.visit_id
    feats = []
    by_visit = rows.sort_values("t").groupby("visit_id")
    for r in D.itertuples():
        d = by_visit.get_group(r.visit_id)
        t0 = t_all[r.row0]
        w = d[(d.t >= t0) & (d.t <= t0 + T0)]
        sp = np.r_[w.speed.values, np.full(4, w.speed.values[-1])][:4]
        mh = np.abs(np.nan_to_num(w.move_from_head.values.astype(float)))
        feats.append(dict(visit_id=r.visit_id, x0=w.x.values[0], y0=w.y.values[0], x1=w.x.values[-1], y1=w.y.values[-1],
                          dx=w.x.values[-1] - w.x.values[0], dy=w.y.values[-1] - w.y.values[0],
                          sp0=sp[0], sp1=sp[1], sp2=sp[2], sp3=sp[3], turning=w.turning.mean(), move_from_head=mh.mean(),
                          dens=np.nan_to_num(w.dens_all.values.astype(float)).mean(),
                          hs=w.head_sin.values[-1], hc=w.head_cos.values[-1]))
    del vid_all
    return pd.DataFrame(feats).set_index("visit_id")


def fit_type_classifier(D, rows):
    F = early_features(D, rows)
    y = D.set_index("visit_id").type.map(TYPES.index)
    sp = D.set_index("visit_id").split
    best = None
    for Cc in (0.01, 0.1, 1.0, 10.0):                  # C chosen on val log-loss; not the policy's hyperparameters
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=Cc, max_iter=2000))
        tr = sp[sp == "train"].index
        clf.fit(F.loc[tr], y[tr])
        va = sp[sp == "val"].index
        q = clf.predict_proba(F.loc[va])
        ll = -np.log(q[np.arange(len(va)), y[va].values]).mean()
        if best is None or ll < best[0]:
            best = (ll, Cc, clf)
    _, Cc, clf = best
    te = sp[sp == "test"].index
    q = pd.DataFrame(clf.predict_proba(F.loc[te]), index=te, columns=TYPES)
    yt = y[te].values
    pred = q.values.argmax(1)
    conf = pd.crosstab(pd.Series([TYPES[i] for i in yt], name="true"), pd.Series([TYPES[i] for i in pred], name="predicted"))
    base = np.bincount(y[sp[sp == "train"].index], minlength=3) / (sp == "train").sum()
    info = dict(C=Cc, test_accuracy=float((pred == yt).mean()),
                test_logloss=float(-np.log(q.values[np.arange(len(yt)), yt]).mean()),
                prior_logloss=float(-np.log(base[yt]).mean()),
                majority_accuracy=float((yt == 0).mean()),
                balanced_accuracy=float(np.mean([(pred[yt == k] == k).mean() for k in range(3)])),
                confusion=conf.to_dict())
    return q, info


def main():
    t0 = time.time()
    torch.backends.cudnn.deterministic = True
    print(f"seeds: policies {SEEDS} (torch.manual_seed + generator), bootstrap {BOOT_SEED}, numpy default_rng", flush=True)
    ctx = HE.Ctx()
    S = pd.read_pickle(OUT / "typed_steps.pkl")
    D = S["D"]
    T = steps_table(ctx.env, D)
    for sp_ in ("train", "val", "test"):
        assert T[T.split == sp_].day.isin(T[T.split != sp_].day).sum() == 0, "a day is in two splits"
    assert D.groupby("visit_id").split.nunique().max() == 1
    tr, va, te = (T[T.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    counts = T.groupby(["split", "type"]).agg(visits=("visit", "nunique"), moves=("action", "size")).reset_index()
    print(counts.to_string(index=False), flush=True)

    P = {"chance": np.full((len(te), N_A), 1 / N_A), "habit (prev. move), shared": habit(tr, te)}
    hp_ = np.zeros((len(te), N_A))
    for k, t in enumerate(TYPES):
        m = te.typ.values == k
        hp_[m] = habit(tr[tr.typ == k], te[m])
    P["habit (prev. move), per type"] = hp_

    mix_cache = {}          # (variant, input) -> per-type probabilities for every test move (for (d))
    St = ctx.env.S
    pos = np.c_[St.x.values, St.y.values, np.sin(np.radians(St.yaw_deg.values)), np.cos(np.radians(St.yaw_deg.values))]
    Zpos = torch.tensor((pos - pos.mean(0)) / pos.std(0), dtype=torch.float32, device=DEV)
    for vtag in INPUTS:
        view = vtag != "no view"
        acc = {v: [] for v in ALL_VARIANTS}
        mix = {v: [] for v in ("shared+type", "per-type")}
        for seed in SEEDS:
            if vtag == "position":
                Z = Zpos
            else:
                pl, _, Zraw = HE.load_model(ctx, "JEPA", seed)
                Z, _ = P29.pca_latent(Zraw)
                del pl
            p0 = train_policy(Z, tr, va, view, False, seed, use_goal=False)
            acc["no goal"].append(probs(p0, Z, te))
            pa = train_policy(Z, tr, va, view, False, seed)
            acc["shared"].append(probs(pa, Z, te))
            pb = train_policy(Z, tr, va, view, True, seed)
            acc["shared+type"].append(probs(pb, Z, te))
            mix["shared+type"].append(np.stack([probs(pb, Z, te, typ=k) for k in range(3)]))
            pc_all = np.zeros((3, len(te), N_A))
            for k in range(3):
                pc = train_policy(Z, tr[tr.typ == k], va[va.typ == k], view, False, seed)
                pc_all[k] = probs(pc, Z, te)
            pc_true = pc_all[te.typ.values, np.arange(len(te))]
            acc["per-type"].append(pc_true)
            mix["per-type"].append(pc_all)
            print(f"  {vtag} seed {seed}: trained 6 policies ({time.time() - t0:.0f}s)", flush=True)
        for v in ALL_VARIANTS:
            P[f"{v} | {vtag}"] = np.mean(acc[v], 0)
        for v in mix:
            mix_cache[(v, vtag)] = np.mean(mix[v], 0)

    pd.to_pickle(dict(P=P, mix=mix_cache, te=te), OUT / "typed_policy_preds.pkl")
    B = Boot(te)
    tab, draws = score_all(P, te, B)
    tab["variant"] = tab.model.str.split(" \\| ").str[0]
    tab["view"] = tab.model.str.split(" \\| ").str[1].fillna("–")
    tab = tab[["variant", "view", "group", "n_visits", "n_moves", "nll", "nll_lo", "nll_hi", "r2", "r2_lo", "r2_hi", "acc",
               "acc_lo", "acc_hi", "model"]]
    tab.to_csv(OUT / "typed_policy.csv", index=False)

    # ---- deltas: view effect per group, stopper-minus-non-stopper view effect, variant vs shared
    R2 = tab.set_index(["model", "group"]).r2

    def dr2(model, g):
        return draws[(model, g)]["r2"]

    def view_eff(v, g):
        return R2[(f"{v} | view", g)] - R2[(f"{v} | no view", g)], dr2(f"{v} | view", g) - dr2(f"{v} | no view", g)

    dl = []
    for v in ALL_VARIANTS:
        for g in GROUPS:
            est, d = view_eff(v, g)
            dl.append(dict(kind="view effect (R2 view - R2 no view)", variant=v, group=g, delta=float(est), lo=ci(d)[0], hi=ci(d)[1]))
            for a_, b_, kind in (("view", "position", "view beyond position (R2 view - R2 position)"),
                                 ("position", "no view", "position effect (R2 position - R2 no view)")):
                d = dr2(f"{v} | {a_}", g) - dr2(f"{v} | {b_}", g)
                dl.append(dict(kind=kind, variant=v, group=g, delta=float(R2[(f"{v} | {a_}", g)] - R2[(f"{v} | {b_}", g)]),
                               lo=ci(d)[0], hi=ci(d)[1]))
        def eff(v, g, a_, b_):
            return R2[(f"{v} | {a_}", g)] - R2[(f"{v} | {b_}", g)], dr2(f"{v} | {a_}", g) - dr2(f"{v} | {b_}", g)
        for other in ("passer", "non-stopper", "glancer"):
            for a_, b_, nm in (("view", "no view", "view effect"), ("view", "position", "view beyond position"),
                               ("position", "no view", "position effect")):
                (e1, d1), (e2, d2) = eff(v, "stopper", a_, b_), eff(v, other, a_, b_)
                dl.append(dict(kind=f"{nm}: stopper minus {other}", variant=v, group=f"stopper vs {other}",
                               delta=float(e1 - e2), lo=ci(d1 - d2)[0], hi=ci(d1 - d2)[1]))
    for view in INPUTS:
        for v in ("no goal", "shared+type", "per-type"):
            for g in GROUPS:
                d = dr2(f"{v} | {view}", g) - dr2(f"shared | {view}", g)
                dl.append(dict(kind=f"R2 {v} - R2 shared ({view})", variant=v, group=g,
                               delta=float(R2[(f"{v} | {view}", g)] - R2[(f"shared | {view}", g)]), lo=ci(d)[0], hi=ci(d)[1]))
    DL = pd.DataFrame(dl)
    DL.to_csv(OUT / "typed_policy_deltas.csv", index=False)

    # ---- (d) predicted type from the first T0 s, moves after T0 only
    rows = pd.read_pickle(C.ROWS_PKL)
    q, cinfo = fit_type_classifier(D, rows)
    late = te.t_move.values > T0
    teL = te[late].reset_index(drop=True)
    qL = q.loc[teL.visit].values                                          # (n, 3)
    PD = {}
    for vtag in ("no view", "view"):
        view = vtag
        PD[f"shared | {vtag}"] = P[f"shared | {vtag}"][late]
        for v in ("shared+type", "per-type"):
            M = mix_cache[(v, vtag)][:, late]                                 # (3, n, 6)
            PD[f"{v}, true type | {vtag}"] = P[f"{v} | {vtag}"][late]
            PD[f"{v}, predicted type | {vtag}"] = np.einsum("kna,nk->na", M, qL)
    BL = Boot(teL)
    tabD, drD = score_all(PD, teL, BL)
    dd = []
    for view in ("view", "no view"):
        for v in ("shared+type", "per-type"):
            for g in GROUPS:
                a_, b_ = drD[(f"{v}, predicted type | {view}", g)]["r2"], drD[(f"shared | {view}", g)]["r2"]
                R2D = tabD.set_index(["model", "group"]).r2
                dd.append(dict(model=f"{v}, predicted type - shared | {view}", group=g,
                               delta=float(R2D[(f"{v}, predicted type | {view}", g)] - R2D[(f"shared | {view}", g)]),
                               lo=ci(a_ - b_)[0], hi=ci(a_ - b_)[1]))
    tabD = pd.concat([tabD, pd.DataFrame(dd)], ignore_index=True)
    tabD.to_csv(OUT / "typed_policy_d.csv", index=False)

    res = dict(seeds=list(SEEDS), boot_seed=BOOT_SEED, n_boot=N_BOOT, T0=T0, counts=counts.to_dict("records"),
               exit_info=S["exit_info"], type_classifier=cinfo, n_test_moves_after_T0=int(late.sum()))
    save_json(res, OUT / "typed_policy.json")
    figure(tab, DL)
    write_md(tab, DL, tabD, res)
    show = tab[tab.group.isin(["stopper", "glancer", "passer", "non-stopper"])]
    print(show.pivot_table(index=["variant", "view"], columns="group", values="r2", sort=False).round(3).to_string())
    print(DL[DL.kind.str.startswith("view effect")].round(3).to_string(index=False))
    print("type classifier:", json.dumps({k: v for k, v in cinfo.items() if k != "confusion"}))
    print(f"done {(time.time() - t0) / 60:.1f} min")


def figure(tab, DL):
    cols = {"shared": "#257de0", "shared+type": "#f47230", "per-type": "#00b894"}
    marks = {"shared": "o", "shared+type": "s", "per-type": "D"}
    gs = ["stopper", "glancer", "passer", "non-stopper"]
    n = tab[(tab.model == "shared | view")].set_index("group")
    ticks = [f"{g}s\n{n.n_visits[g]} visits" if g != "non-stopper" else f"non-stoppers\n(glancer+passer)\n{n.n_visits[g]} visits"
             for g in gs]
    panels = [("view effect (R2 view - R2 no view)", "A. JEPA view vs no spatial input",
               "gain in McFadden R² (test days)"),
              ("view beyond position (R2 view - R2 position)", "B. JEPA view vs position + heading only", None)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, (kind, title, ylab) in zip(axes, panels):
        V = DL[DL.kind == kind]
        for k, v in enumerate(VARIANTS):
            d = V[V.variant == v].set_index("group").loc[gs]
            x = np.arange(len(gs)) + (k - 1) * 0.22
            ax.errorbar(x, d.delta, yerr=[d.delta - d.lo, d.hi - d.delta], fmt=marks[v], color=cols[v], ms=8, lw=2,
                        capsize=0, label=LABEL[v], mec="white", mew=1.5)
        ax.axhline(0, color="#8a8a8a", lw=1)
        ax.set_xticks(range(len(gs)), ticks, fontsize=8.5)
        ax.set_title(title, fontsize=10.5, loc="left")
        if ylab:
            ax.set_ylabel(ylab)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
        ax.grid(axis="y", color="#e3e7ea")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle("Does what a shopper sees help predict their next move, by shopper type?", fontsize=12, x=0.01, ha="left")
    fig.text(0.01, 0.01, "Dots: point estimate; bars: 95% CI, 2000 bootstrap resamples of visits (stratified by type). "
             "Test days, a single store, SA/SB/SC aisle. Policies: 3 seeds averaged.", fontsize=7.5, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(FIG / "comp765_typed_view_effect.png", dpi=170)


def fmt(r, k):
    return f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"


def write_md(tab, DL, tabD, res):
    gs = ["stopper", "glancer", "passer", "non-stopper"]
    L = ["# Typed (goal-dependent) shopper policies", "",
         "Generated by `34_typed_policy.py` from `33_typed_steps.py`. Findings and caveats: see the end of the file "
         "(written by hand after the run).", "",
         "## Main table: McFadden R² on test days [95% CI]", "",
         "| model | view | " + " | ".join(gs) + " |", "|---|---|" + "---|" * len(gs)]
    for m in tab.model.unique():
        d = tab[tab.model == m].set_index("group")
        L.append(f"| {d.variant.iloc[0]} | {d.view.iloc[0]} | " + " | ".join(fmt(d.loc[g], "r2") for g in gs) + " |")
    L += ["", "Accuracy (next move):", "", "| model | view | " + " | ".join(gs) + " |", "|---|---|" + "---|" * len(gs)]
    for m in tab.model.unique():
        d = tab[tab.model == m].set_index("group")
        L.append(f"| {d.variant.iloc[0]} | {d.view.iloc[0]} | " + " | ".join(f"{100 * d.loc[g, 'acc']:.1f}%" for g in gs) + " |")
    L += ["", "## Deltas [95% CI]", "", "| comparison | variant | group | Δ R² |", "|---|---|---|---|"]
    for r in DL.itertuples():
        if r.group in gs or r.group.startswith("stopper vs"):
            L.append(f"| {r.kind} | {r.variant} | {r.group} | {r.delta:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] |")
    ci_ = res["type_classifier"]
    L += ["", f"## (d) Type predicted from the first {res['T0']:.0f} s (moves after {res['T0']:.0f} s only, "
          f"n = {res['n_test_moves_after_T0']:,} test moves)", "",
          f"Classifier test accuracy {100 * ci_['test_accuracy']:.1f}% (always 'stopper': {100 * ci_['majority_accuracy']:.1f}%), "
          f"balanced accuracy {100 * ci_['balanced_accuracy']:.1f}%, log-loss {ci_['test_logloss']:.3f} vs class prior "
          f"{ci_['prior_logloss']:.3f}.", "", "| model | " + " | ".join(gs) + " |", "|---|" + "---|" * len(gs)]
    for m in tabD.model.dropna().unique():
        d = tabD[tabD.model == m].set_index("group")
        if "r2" in d and d.r2.notna().all():
            L.append(f"| {m.replace(' | ', ', ')} | " + " | ".join(fmt(d.loc[g], "r2") for g in gs) + " |")
        else:
            L.append(f"| Δ R² {m.replace(' | ', ', ')} | " + " | ".join(f"{d.loc[g, 'delta']:+.3f} [{d.loc[g, 'lo']:+.3f}, {d.loc[g, 'hi']:+.3f}]" for g in gs) + " |")
    L += ["", "## Data", "", "| split | type | visits | moves |", "|---|---|---|---|"]
    L += [f"| {r['split']} | {r['type']} | {r['visits']} | {r['moves']} |" for r in res["counts"]]
    (OUT / "typed_policy_tables.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
