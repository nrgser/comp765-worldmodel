"""Option 2: learn a shopper policy from real moves and use it as a prior in the JEPA planner.

Data: every move along each shopper's snapped path (aisle entry -> first facing second), mapped to one of the
6 actions; dev days train, test days report. Policy pi(a | z, goal, previous move): an MLP on the JEPA latent
of the current view (strict split encoder, one per seed), a one-hot of the shelf and the previous move
(none at the first move). Compared, as next-move predictors on test days, with chance, the action frequency,
a 'previous move' habit table, and the same MLP without the view (goal + previous move only).

Planner: cost(plan) = closest latent approach to the goal + lam * scale * mean over the plan of
-log pi(a_k | imagined z_k, goal, a_{k-1}); lam chosen on dev days as in 28_habit_planner (largest dev
first-move agreement with robot success within 5 points of lam = 0, 150 episodes, seed 7).
Writes shopper_policy.json, shopper_policy_sweep.csv, comp765_policy_tradeoff.png."""
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import human_eval as HE  # noqa: E402
from dense import FIG, OUT, SEEDS, save_json  # noqa: E402

DEV = HE.V1.DEV
LAMS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 1.0, 2.0)
N_ROBOT_SWEEP = 150
NONE = 6                                            # 'no previous move'


class Policy(nn.Module):
    def __init__(self, dz, use_view=True, h=64):
        super().__init__()
        self.use_view = use_view
        din = (dz if use_view else 0) + 3 + 7
        self.net = nn.Sequential(nn.Linear(din, h), nn.GELU(), nn.Dropout(0.3), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.3),
                                 nn.Linear(h, HE.N_A))

    def forward(self, z, goal, prev):
        x = [nn.functional.one_hot(goal, 3).float(), nn.functional.one_hot(prev, 7).float()]
        if self.use_view:
            x = [z] + x
        return self.net(torch.cat(x, 1))


def steps_table(ctx):
    """One row per shopper move: state, action, previous action, shelf index, day part, first-move flag."""
    rows = []
    for r in ctx.D.itertuples():
        if r.start_success or len(r.path) < 2:
            continue
        prev = NONE
        for k, (a, b) in enumerate(zip(r.path[:-1], r.path[1:])):
            act = HE.H15.move_to_action(ctx.env, a, b)
            rows.append(dict(state=a, action=act, prev=prev, goal=ctx.names.index(r.shelf), part=r.part, first=k == 0,
                             visit=r.visit_id, day=r.date))
            prev = act
    return pd.DataFrame(rows)


def pca_latent(Z, k=16):
    """Unsupervised 16-d PCA of the JEPA latents of all views (no labels): a small input keeps the policy from
    memorising individual trips. Returns (projected latents, projector function for imagined latents)."""
    mu = Z.mean(0, keepdim=True)
    _, _, V = torch.linalg.svd(Z - mu, full_matrices=False)
    W = V[:k].T
    sd = ((Z - mu) @ W).std(0, keepdim=True) + 1e-6
    proj = lambda z: ((z - mu) @ W) / sd  # noqa: E731
    return proj(Z), proj


def train_policy(Z, T, use_view, seed, steps=4000):
    """Trained on dev days, early-stopped on a held-out fifth of the dev DAYS (checked every 100 steps)."""
    torch.manual_seed(seed)
    pol = Policy(Z.shape[1], use_view).to(DEV)
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-3, weight_decay=1e-2)
    dv = T[T.part == "dev"]
    days = np.array(sorted(dv.day.unique()))
    val_days = set(np.random.default_rng(seed).choice(days, max(1, len(days) // 5), replace=False))
    tr, va = dv[~dv.day.isin(val_days)], dv[dv.day.isin(val_days)]

    def tens(d):
        return [torch.tensor(d[c].values, device=DEV) for c in ("state", "action", "prev", "goal")]
    s, a, p, g = tens(tr)
    vs, va_, vp, vg = tens(va)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    best, best_state = np.inf, None
    for it in range(steps):
        pol.train()
        i = torch.randint(len(s), (256,), device=DEV, generator=gen)
        loss = nn.functional.cross_entropy(pol(Z[s[i]], g[i], p[i]), a[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 100 == 99:
            pol.eval()
            with torch.no_grad():
                vl = nn.functional.cross_entropy(pol(Z[vs], vg, vp), va_).item()
            if vl < best:
                best, best_state = vl, {k: v.clone() for k, v in pol.state_dict().items()}
    pol.load_state_dict(best_state)
    return pol.eval()


@torch.no_grad()
def policy_logp(pol, Z, T):
    s = torch.tensor(T.state.values, device=DEV)
    return torch.log_softmax(pol(Z[s], torch.tensor(T.goal.values, device=DEV), torch.tensor(T.prev.values, device=DEV)), 1).cpu().numpy()


def score(logp, T):
    nll = -logp[np.arange(len(T)), T.action.values]
    acc = (logp.argmax(1) == T.action.values).astype(float)
    return dict(nll=float(nll.mean()), nll_ci=HE.boot(nll), r2=float(1 - nll.mean() / np.log(HE.N_A)), acc=float(acc.mean()),
                acc_ci=HE.boot(acc), n=len(T))


def policy_cost(pol, lam, scale, proj):
    """Extra planner cost from the policy, evaluated on the planner's imagined latents (PCA-projected)."""
    def f(acts, go, z):
        B, H = acts.shape
        prev = torch.cat([torch.full((B, 1), NONE, device=DEV, dtype=torch.long), acts[:, :-1]], 1)
        with torch.no_grad():
            lp = torch.log_softmax(pol(proj(z.reshape(B * H, -1)), go.repeat_interleave(H), prev.reshape(-1)), 1)
        nl = -lp.gather(1, acts.reshape(-1, 1)).reshape(B, H)
        return lam * scale * nl.mean(1)
    return f


def main():
    t0 = time.time()
    ctx = HE.Ctx()
    T = steps_table(ctx)
    te = T[T.part == "test"]
    print(f"{len(T)} shopper moves ({(T.part == 'dev').sum()} dev / {len(te)} test); test first moves {te['first'].sum()}", flush=True)
    res = {"n_moves_dev": int((T.part == "dev").sum()), "n_moves_test": int(len(te))}

    # ---- next-move prediction on test days
    dv = T[T.part == "dev"]
    freq = (np.bincount(dv.action, minlength=HE.N_A) + 1.0)
    freq = np.log(freq / freq.sum())
    trans = np.ones((7, HE.N_A))
    for p_, a_ in zip(dv.prev, dv.action):
        trans[p_, a_] += 1
    trans = np.log(trans / trans.sum(1, keepdims=True))
    pred = {"chance": np.full((len(te), HE.N_A), -np.log(HE.N_A)), "action frequency": np.tile(freq, (len(te), 1)),
            "previous-move habit": trans[te.prev.values]}
    pols = {}
    for seed in SEEDS:
        pl, scale, Zraw = HE.load_model(ctx, "JEPA", seed)
        Z, proj = pca_latent(Zraw)
        pols[seed] = (train_policy(Z, T, True, seed), scale, proj)
        pred.setdefault("policy, no view (goal + previous move)", []).append(policy_logp(train_policy(Z, T, False, seed), Z, te))
        pred.setdefault("policy with the JEPA view", []).append(policy_logp(pols[seed][0], Z, te))
        del pl
    for k in ("policy, no view (goal + previous move)", "policy with the JEPA view"):
        pred[k] = np.log(np.mean(np.exp(pred[k]), 0))      # average the 3 seeds' probabilities
    first = te["first"].values
    res["next_move"] = {k: dict(all_moves=score(v, te), first_moves=score(v[first], te[first])) for k, v in pred.items()}
    for k, v in res["next_move"].items():
        print(f"  {k:40s} all moves: log-loss {v['all_moves']['nll']:.3f} R2 {v['all_moves']['r2']:.3f} acc {v['all_moves']['acc']:.3f} | "
              f"first moves acc {v['first_moves']['acc']:.3f}", flush=True)

    # ---- planner with the policy prior: sweep on dev (seed 7)
    dev_pairs = sorted(set(zip(ctx.M[ctx.M.part == "dev"].start, ctx.M[ctx.M.part == "dev"].shelf)))
    test_pairs = sorted(set(zip(ctx.M[ctx.M.part == "test"].start, ctx.M[ctx.M.part == "test"].shelf)))
    pl, scale, Z = HE.load_model(ctx, "JEPA", SEEDS[0])
    pol, _, proj = pols[SEEDS[0]]
    rows = []
    for lam in LAMS:
        pl.extra = policy_cost(pol, lam, scale, proj) if lam > 0 else None
        ag = HE.agreement(ctx, [HE.first_moves(ctx, pl, dev_pairs)], "dev")
        rs, _ = HE.robot_success(ctx, pl, N_ROBOT_SWEEP)
        rows.append(dict(lam=lam, dev_agree=ag[0], robot_success=rs))
        print(f"  lam {lam}: dev agreement {ag[0]:.3f}  robot success {rs:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "shopper_policy_sweep.csv", index=False)
    base = S.loc[S.lam == 0, "robot_success"].iloc[0]
    lam_star = float(S[S.robot_success >= base - 0.05].sort_values(["dev_agree", "lam"], ascending=[False, True]).lam.iloc[0])
    res["lam_star"], res["sweep"] = lam_star, rows
    print(f"chosen lam = {lam_star}", flush=True)

    # ---- test days, 3 seeds, lam 0 vs lam*
    for lam in (0.0, lam_star):
        preds, robot, eps = [], [], []
        for seed in SEEDS:
            pl, scale, Z = HE.load_model(ctx, "JEPA", seed)
            pl.extra = policy_cost(pols[seed][0], lam, scale, pols[seed][2]) if lam > 0 else None
            preds.append(HE.first_moves(ctx, pl, test_pairs))
            robot.append(HE.robot_success(ctx, pl)[0])
            eps.append(HE.shopper_episodes(ctx, pl, "test"))
        E = pd.concat(eps)
        ag = HE.agreement(ctx, preds, "test")
        res[f"JEPA_policy_lam{lam}"] = dict(first_move=ag[:3], robot_success=float(np.mean(robot)), robot_by_seed=robot,
                                            overlap_median=float(E.jaccard.median()), overlap_mean=float(E.jaccard.mean()),
                                            overlap_ci=HE.boot(E.jaccard), shopper_start_success=float(E.success.mean()),
                                            planner_states_median=float(E.planner_states.median()),
                                            human_states_median=float(E.human_states.median()))
        print(f"JEPA + policy lam {lam}: {json.dumps(res[f'JEPA_policy_lam{lam}'])}  ({time.time() - t0:.0f}s)", flush=True)
    save_json(res, OUT / "shopper_policy.json")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(100 * S.robot_success, 100 * S.dev_agree, "-o", color="#2e6f8e", lw=2)
    for r in S.itertuples():
        ax.annotate(f"λ={r.lam:g}", (100 * r.robot_success, 100 * r.dev_agree), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("robot planning success, strict split (%)")
    ax.set_ylabel("matches shoppers' first move (%)")
    ax.set_title("JEPA planner with a learned shopper-policy prior", fontsize=11, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color="#e3e7ea")
    fig.tight_layout()
    fig.savefig(FIG / "comp765_policy_tradeoff.png", dpi=170)
    print(f"done {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
