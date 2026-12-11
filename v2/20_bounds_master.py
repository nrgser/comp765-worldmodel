"""v2: reference bounds and one master results table with uncertainty on every number.

* Greedy on true positions (new baseline): knows its exact spot and facing, steps to the move that most
  reduces the straight-line distance to the nearest goal-set spot, turns toward facing once no move
  helps, and takes a random action when its chosen move is blocked. It has no world model and no map of
  obstacles. Run on exactly the planning episodes of each split.
* Master table: one row per named configuration (version, encoder, input tokens, split, success rule),
  with next-view accuracy (real moves, 1 move ahead) and planning success, each with a 95% interval and
  the spread over seeds, and the chance level of each metric.
  - planning: percentile bootstrap over episodes (2,000 resamples, seeds pooled); sd over seed means
  - prediction: Wilson interval on the pooled count of held-out sequences (the stored metrics are
    per-step means with their n); sd over seed means
Writes master_results.csv, master_table.md and planning_baselines.csv."""
import importlib

import numpy as np
import pandas as pd

from wm2 import DenseEnv, Goals, Latents, N_A, angdiff, first_per_goal, wilson  # noqa: I001
from dense import OLD_OUT, OUT

P14 = importlib.import_module("14_plan")
N_BOOT = 2000
RNG = np.random.default_rng(0)
SPLIT_LAB = {"interp": "interpolation", "interp_strict": "strict interpolation", "extrap": "extrapolation"}


def greedy_run(env, goals, eps, rng, max_steps=40):
    S = env.S
    out = []
    for s0, g in eps:
        gs = goals.sets[g]
        gxy = np.c_[S.x[gs], S.y[gs]]
        face = goals.facing[g]

        def dist(st):
            return np.hypot(gxy[:, 0] - S.x[st], gxy[:, 1] - S.y[st]).min()
        cur, path, ok, t = s0, [s0], bool(goals.success[g][s0]), 0
        while not ok and t < max_steps:
            d0 = dist(cur)
            dm = [dist(env.T[cur, a]) for a in range(4)]
            a = int(np.argmin(dm))
            if dm[a] >= d0 - 1e-9:                          # no move helps: turn toward facing
                dy = (face - S.yaw_deg[cur] + 180) % 360 - 180
                a = 4 if dy > 0 else 5
                if angdiff(S.yaw_deg[cur], face) <= 11.25:  # already facing but not yet successful: explore
                    a = int(rng.integers(N_A))
            nxt = int(env.T[cur, a])
            if nxt == cur:                                  # blocked: random action
                nxt = int(env.T[cur, rng.integers(N_A)])
            cur, t = nxt, t + 1
            path.append(cur)
            ok = bool(goals.success[g][cur])
        out.append(dict(start=int(s0), goal=g, success=ok, steps=t if ok else max_steps, final=cur, path=path))
    return out


def boot(x):
    x = np.asarray(x, float)
    if not len(x):
        return np.nan, np.nan
    m = RNG.integers(0, len(x), (N_BOOT, len(x)))
    v = x[m].mean(1)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main():
    env = DenseEnv()
    lat = Latents(env)
    goals = Goals(env, lat)
    P = pd.read_csv(OUT / "planning_episodes.csv")
    for f in ("lewm_planning.csv", "finetune_planning.csv"):
        if (OUT / f).exists():
            P = pd.concat([P, pd.read_csv(OUT / f)], ignore_index=True)

    # ---- greedy baseline on the same episodes
    rows = []
    for split in ("interp", "interp_strict", "extrap"):
        eps = P14.episodes_for(env, goals, split, P14.N_PER_GOAL)
        if split == "interp_strict":
            eps = first_per_goal(eps)
        tm = np.load(OUT / f"test_mask_{split}.npy")
        res = greedy_run(env, goals, eps, np.random.default_rng(0))
        rows.append(pd.DataFrame(P14.annotate(env, goals, lat, res, tm)).assign(split=split, seed=-1, model="greedy (true position)"))
    G = pd.concat(rows)
    G.to_csv(OUT / "planning_baselines.csv", index=False)
    P = pd.concat([P, G], ignore_index=True)

    R = pd.read_csv(OUT / "rollout_metrics.csv")
    L = pd.read_csv(OUT / "lewm_rollout.csv") if (OUT / "lewm_rollout.csv").exists() else None
    FT = pd.read_csv(OUT / "finetune_rollout.csv") if (OUT / "finetune_rollout.csv").exists() else None
    TK = pd.read_csv(OUT / "topk_rollout.csv")
    TP = pd.read_csv(OUT / "topk_planning.csv")
    TP["rank_g"] = TP["rank"].where(~TP["rank"].str.startswith("lerf"), "lerf")
    chance_acc = 1 / env.n

    def pred_stats(d):
        """d: rows of one configuration at step 1, subset moves (one row per seed)."""
        if d is None or not len(d):
            return {}
        k = (d.top1 * d.n).sum()
        n = d.n.sum()
        lo, hi = wilson(k, n)
        by = d.groupby("seed").top1.mean()
        return dict(acc=k / n, acc_lo=lo, acc_hi=hi, acc_sd=by.std(ddof=1) if len(by) > 1 else np.nan, acc_n=int(n))

    def plan_stats(d):
        if d is None or not len(d):
            return {}
        lo, hi = boot(d.success)
        by = d[d.seed >= 0].groupby("seed").success.mean()
        ok = d[d.success]
        return dict(succ=d.success.mean(), succ_lo=lo, succ_hi=hi, succ_sd=by.std(ddof=1) if len(by) > 1 else np.nan,
                    n_ep=len(d), n_seeds=max(1, d.seed[d.seed >= 0].nunique()), held=d[d.start_heldout].success.mean(),
                    steps=ok.steps.mean(), shortest=ok.oracle.mean(), feat=d.feat_success.mean())

    M = []

    def add(cid, version, encoder, tokens, split, rule, pred=None, plan=None, note=""):
        M.append(dict(id=cid, version=version, encoder=encoder, input=tokens, split=split, success_rule=rule,
                      chance_acc=chance_acc, **(pred_stats(pred)), **(plan_stats(plan)), note=note))

    def rsel(split, model, space):
        return R[(R.split == split) & (R.model == model) & (R.space == space) & (R.starts == "test") & (R.subset == "moves") & (R.step == 1)]

    for split in ("interp", "interp_strict", "extrap"):
        lab = SPLIT_LAB[split]
        pl = lambda m: P[(P.split == split) & (P.model == m)]  # noqa: E731
        add(f"{split}-oracle", "v2", "none (full map)", "true position", lab, "geometric", plan=pl("oracle"), note="upper bound")
        add(f"{split}-greedy", "v2", "none", "true position, no obstacle map", lab, "geometric", plan=pl("greedy (true position)"),
            note="knows its location")
        add(f"{split}-random", "v2", "none", "—", lab, "geometric", plan=pl("random walk"), note="lower bound")
        add(f"{split}-copy", "v2", "none", "current view", lab, "—", pred=rsel(split, "copy", "patch"), note="prediction baseline")
        add(f"{split}-nn", "v2", "DINOv2 ViT-S/14 (frozen)", "CLS lookup", lab, "—", pred=rsel(split, "nearest nbr", "cls"),
            note="prediction baseline")
        add(f"{split}-cls", "v2", "DINOv2 ViT-S/14 (frozen)", "CLS token", lab, "geometric", pred=rsel(split, "CLS WM", "cls"), plan=pl("CLS WM"))
        add(f"{split}-patch256", "v2", "DINOv2 ViT-S/14 (frozen)", "256 patch tokens", lab, "geometric",
            pred=rsel(split, "patch WM", "patch"), plan=pl("patch WM"))
        lp = L[(L.split == split) & (L.model == "LeWM") & (L.starts == "test") & (L.subset == "moves") & (L.step == 1)] if L is not None else None
        add(f"{split}-jepa", "v2", "ViT-Tiny trained end to end (LeWM-style)", "CLS embedding", lab, "geometric", pred=lp, plan=pl("LeWM"))
        if FT is not None:
            for name, cid, enc in (("DINOv2 frozen + JEPA head", "dino_frozen", "DINOv2 ViT-S/14 (frozen) + JEPA head"),
                                   ("DINOv2 fine-tuned", "dino_ft", "DINOv2 ViT-S/14 fine-tuned + JEPA head")):
                fp = FT[(FT.split == split) & (FT.model == name) & (FT.starts == "test") & (FT.subset == "moves") & (FT.step == 1)]
                if len(fp):
                    add(f"{split}-{cid}", "v2", enc, "CLS embedding", lab, "geometric", pred=fp, plan=pl(name),
                        note="LeWM recipe (prediction + SIGReg), 192-d latent")
    sub = TP[["start", "goal"]].drop_duplicates()
    keys = set(zip(sub.start, sub.goal))
    full = P[(P.split == "interp") & (P.model == "patch WM")]
    add("interp-patch256-sub", "v2", "DINOv2 ViT-S/14 (frozen)", "256 patch tokens", "interpolation (top-k starts)", "geometric",
        pred=rsel("interp", "patch WM", "patch"), plan=full[[k in keys for k in zip(full.start, full.goal)]],
        note="same 100 starts per seed as the top-k rows")
    for rank, lab in (("deepgaze", "DeepGaze"), ("lerf", "LERF, goal product"), ("random", "random")):
        for k in (64, 16, 4):
            rr = ["lerf_query_a", "lerf_query_b"] if rank == "lerf" else [rank]
            pr = TK[TK["rank"].isin(rr) & (TK.k == k) & (TK.subset == "moves") & (TK.step == 1)]
            add(f"interp-{rank}{k}", "v2", "DINOv2 ViT-S/14 (frozen)", f"top {k} patch tokens by {lab}", "interpolation (top-k starts)",
                "geometric", pred=pr, plan=TP[(TP.rank_g == rank) & (TP.k == k)])

    # ---- v1 rows (0.5 m grid, similarity success, single seed)
    R1 = pd.read_csv(OLD_OUT / "rollout_metrics.csv")
    P1 = pd.read_csv(OLD_OUT / "planning_episodes.csv")
    P1 = P1.rename(columns={"method": "model", "oracle_steps": "oracle"}).assign(seed=7, start_heldout=P1.start_test_cell, feat_success=P1.success)
    for m, enc, tok in (("oracle", "none (full map)", "true position"), ("random walk", "none", "—"),
                        ("CLS WM", "DINOv2 ViT-S/14 (frozen)", "CLS token"), ("patch WM", "DINOv2 ViT-S/14 (frozen)", "256 patch tokens")):
        sp = "cls" if m == "CLS WM" else "patch"
        r1 = R1[(R1.split == "test") & (R1.model == m) & (R1.space == sp) & (R1.step == 1)]
        pr = r1.assign(n=1000, seed=7) if len(r1) else None
        add(f"v1-{m.split()[0].lower()}", "v1", enc, tok, "v1 test cells (0.5 m grid)", "similarity to one goal view",
            pred=pr, plan=P1[P1.model == m], note="v1 accuracy counts all actions (blocked moves included)")

    T = pd.DataFrame(M)
    T.to_csv(OUT / "master_results.csv", index=False)

    def f(r, a, lo, hi, sd):
        if pd.isna(r.get(a)):
            return "–"
        s = f"{100 * r[a]:.1f}% [{100 * r[lo]:.1f}, {100 * r[hi]:.1f}]"
        return s + (f" ±{100 * r[sd]:.1f}" if pd.notna(r.get(sd)) else "")
    lines = ["| id | version | encoder | input | split | success rule | next-view accuracy, real moves, 1 move [95% CI] ±sd seeds | "
             "planning success [95% CI] ±sd seeds | episodes × seeds | note |", "|---" * 10 + "|"]
    for _, r in T.iterrows():
        lines.append(f"| {r.id} | {r.version} | {r.encoder} | {r['input']} | {r.split} | {r.success_rule} | "
                     f"{f(r, 'acc', 'acc_lo', 'acc_hi', 'acc_sd')} | {f(r, 'succ', 'succ_lo', 'succ_hi', 'succ_sd')} | "
                     f"{'' if pd.isna(r.get('n_ep')) else f'{int(r.n_ep)} ({int(r.n_seeds)})'} | {r.note} |")
    chance = (f"Chance levels: next-view accuracy {100 * chance_acc:.2f}% (one of {env.n} views); copying the current view "
              f"scores 0% on real moves by construction; planning chance = the random-walk row of the same split.")
    (OUT / "master_table.md").write_text(chance + "\n\n" + "\n".join(lines) + "\n")
    print(T[["id", "acc", "succ", "succ_lo", "succ_hi", "succ_sd", "n_ep"]].round(3).to_string())


if __name__ == "__main__":
    main()
