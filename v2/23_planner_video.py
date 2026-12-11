"""v2: side-by-side NeRF walkthrough of two planners from the same start (JEPA vs DINOv2 patch, seed 7,
interpolation split), in the style of worldmodel/friction/render_stop.py.

The episode is the same one as in comp765v2_paths_on_map.png (re-run with the same episodes, models and
generator, so the routes are identical). Each move is drawn as SUB frames: position and facing are
interpolated between grid states and every frame is rendered fresh from the NeRF at 480x360, eye height
1.6 m, 90 deg field of view. One NeRF zone renders the whole clip (most training support along both
routes), so the look does not jump between reconstructions. Small tiles show what each model imagines
comes next: the real grid view nearest to its predicted latent for the action it chose.

  python 23_planner_video.py --episode 2      # index into the six episodes of 22_paths_figure.py"""
import argparse
import importlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Polygon, Wedge  # noqa: E402
from PIL import Image  # noqa: E402

from wm2 import ACTIONS, DenseEnv, Goals, Latents, Planner, nearest_patch  # noqa: E402,I001
from dense import FIG, OUT, RENDER_DIR, hp, sp  # noqa: E402
import common as V1  # noqa: E402

AISLE = {}   # layout shelf id -> "SA" / "SB" / "SC"; the store layout and its ids are private (not in this repo)
F22 = importlib.import_module("22_paths_figure")
P14 = importlib.import_module("14_plan")
LW = importlib.import_module("17_lewm")
T13 = importlib.import_module("13_train")
W, H = 480, 360
SUB, FPS, HOLD = 4, 8, 10
RED, BLUE, GREEN = "#e3120b", "#2a78d6", "#008300"


def episode(env, goals, lat, idx):
    """Reproduce 22_paths_figure's selection and JEPA replay exactly; return start, goal, both paths and models."""
    eps = P14.episodes_for(env, goals, "interp", P14.N_PER_GOAL)
    rng = np.random.default_rng(3)
    pick = []
    for g in ("SA", "SB", "SC"):
        cand = [i for i, (s, gg) in enumerate(eps) if gg == g and 9 <= goals.dist[g][s] <= 14]
        pick += list(rng.choice(cand, 2, replace=False))
    sub = [eps[i] for i in pick]
    ims = LW.load_images(env)
    ck = torch.load(OUT / f"lewm_interp_s{F22.SEED}.pt")
    enc, pred = LW.Encoder().to(V1.DEV), LW.Predictor().to(V1.DEV)
    enc.load_state_dict(ck["enc"])
    pred.load_state_dict(ck["pred"])
    enc.eval()
    pred.eval()
    Z = LW.encode_all(enc, ims)
    pl = Planner(LW.LatAdapter(Z), "vec", pred, H=16, ep_batch=64, gen=torch.Generator(device=V1.DEV).manual_seed(F22.SEED))
    jres = pl.run(env, goals, sub, P14.MAX_STEPS)
    paths = pd.read_pickle(OUT / "planning_paths.pkl")
    s, g = sub[idx]
    return s, g, jres[idx]["path"], paths[("interp", F22.SEED, "patch WM")][pick[idx]], Z, pred


def episode_split(env, goals, lat, split):
    """For a split other than interp: the first SB start 9-14 moves from the goal among that split's planning
    starts (strict uses the same first-100 subset as 14_plan), both planners replayed live with that split's
    seed-7 models and the same planner settings as 14_plan / 17_lewm."""
    from wm2 import first_per_goal
    eps = P14.episodes_for(env, goals, split, P14.N_PER_GOAL)
    if split == "interp_strict":
        eps = first_per_goal(eps)
    s, g = next((s, g) for s, g in eps if g == "SB" and 9 <= goals.dist[g][s] <= 14)
    ims = LW.load_images(env)
    ck = torch.load(OUT / f"lewm_{split}_s{F22.SEED}.pt")
    enc, pred = LW.Encoder().to(V1.DEV), LW.Predictor().to(V1.DEV)
    enc.load_state_dict(ck["enc"])
    pred.load_state_dict(ck["pred"])
    enc.eval()
    pred.eval()
    Z = LW.encode_all(enc, ims)
    pj = Planner(LW.LatAdapter(Z), "vec", pred, H=16, ep_batch=64,
                 gen=torch.Generator(device=V1.DEV).manual_seed(F22.SEED)).run(env, goals, [(s, g)], P14.MAX_STEPS)[0]["path"]
    tr = np.load(OUT / f"trans_{split}_train.npy")
    mp = T13.load_or_train_patch(lat, tr, split, F22.SEED)
    mp.half().eval()
    pp = Planner(lat, "patch", mp, H=16, gen=torch.Generator(device=V1.DEV).manual_seed(F22.SEED)).run(
        env, goals, [(s, g)], P14.MAX_STEPS)[0]["path"]
    mp.float().eval()
    return s, g, pj, pp, Z, pred, mp


def action_between(env, a, b):
    hit = [k for k in range(6) if env.T[a, k] == b]
    return hit[0] if hit else None


@torch.no_grad()
def imagined(env, lat, Z, pred, mp, path):
    """Per step: (action, nearest real view to the JEPA / patch prediction for that action)."""
    out_j, out_p = [], []
    for a_, b_ in zip(path[:-1], path[1:]):
        act = action_between(env, a_, b_)
        if act is None:                                     # blocked move chosen: the agent stayed put
            act = next(k for k in range(6) if env.T[a_, k] == a_)
        zj = pred(Z[[a_]], torch.tensor([act], device=V1.DEV))
        out_j.append((act, int(torch.cdist(zj, Z).argmin())))
        zp = V1.rollout_patch(mp, lat, torch.tensor([a_], device=V1.DEV), torch.tensor([[act]], device=V1.DEV))[:, 0]
        out_p.append((act, int(nearest_patch(lat, zp).argmin())))
    return out_j, out_p


def poses(env, path):
    """Interpolated (x, y, yaw) for every frame, SUB per move."""
    S = env.S
    xs, ys, yaws, step = [], [], [], []
    for k, (a, b) in enumerate(zip(path[:-1], path[1:])):
        x0, y0, w0 = S.x[a], S.y[a], S.yaw_deg[a]
        x1, y1 = S.x[b], S.y[b]
        dw = (S.yaw_deg[b] - w0 + 180) % 360 - 180
        for f in range(SUB):
            u = f / SUB
            xs.append(x0 + u * (x1 - x0))
            ys.append(y0 + u * (y1 - y0))
            yaws.append(w0 + u * dw)
            step.append(k)
    xs.append(S.x[path[-1]])
    ys.append(S.y[path[-1]])
    yaws.append(S.yaw_deg[path[-1]])
    step.append(len(path) - 1)
    return np.array(xs), np.array(ys), np.array(yaws), np.array(step)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, default=2)
    ap.add_argument("--max-moves", type=int, default=24, help="cap the failing route's length in the clip")
    ap.add_argument("--split", default="interp", help="interp (episodes of 22_paths_figure) or interp_strict / extrap")
    a = ap.parse_args()
    env = DenseEnv()
    lat = Latents(env)
    goals = Goals(env, lat)
    if a.split == "interp":
        s0, g, pj, pp, Z, pred = episode(env, goals, lat, a.episode)
        tr = np.load(OUT / "trans_interp_train.npy")
        mp = T13.load_or_train_patch(lat, tr, "interp", F22.SEED)
        mp.eval()
    else:
        s0, g, pj, pp, Z, pred, mp = episode_split(env, goals, lat, a.split)
    pp = pp[:a.max_moves + 1]
    pj = pj[:a.max_moves + 1]
    imj, _ = imagined(env, lat, Z, pred, mp, pj)
    _, imp = imagined(env, lat, Z, pred, mp, pp)
    okj = bool(goals.success[g][pj[-1]])
    okp = bool(goals.success[g][pp[-1]])
    print(f"episode {a.episode}: start {s0} goal {g}; JEPA {len(pj) - 1} moves success={okj}; patch {len(pp) - 1} moves success={okp}")

    fj, fp = poses(env, pj), poses(env, pp)
    n = max(len(fj[0]), len(fp[0])) + HOLD
    # one NeRF zone for the whole clip: most strict training support along both routes
    zones = sp.AREAS["pilot"]["zones"]
    allp = np.c_[np.r_[fj[0], fp[0]], np.r_[fj[1], fp[1]], np.r_[fj[2], fp[2]]]
    cand = pd.DataFrame([{"x": x, "y": y, "yaw_deg": w, "zone": z} for z in zones for x, y, w in allp])
    cand["sup"] = sp.strict_support(cand)
    zone = cand.groupby("zone").sup.sum().idxmax()
    calib = json.loads((sp.PROCESSED / "salience/pilot/calibration.json").read_text())
    eye_z = calib[zone]["eye_z_model"]
    print(f"rendering zone {zone}, {n} frames x 2 views", flush=True)
    G = sp.zone_geometry(zone)
    pipe = sp.load_lerf(zone)
    P = sp.Poser(G, pipe)
    fx = (W / 2) / np.tan(np.radians(sp.HFOV / 2))
    cache_dir = OUT / "video_cache"
    cache_dir.mkdir(exist_ok=True)

    def render(x, y, w):
        key = cache_dir / f"{zone}_{x:.3f}_{y:.3f}_{w % 360:.2f}.png"
        if key.exists():
            return np.asarray(Image.open(key))
        c2w = P.c2w(np.array([x, y, eye_z]), w)
        rgb, _, _ = sp.render_view(pipe, c2w, fx, fx, W / 2, H / 2, W, H, strip=360)
        img = (rgb * 255).astype(np.uint8)
        Image.fromarray(img).save(key)
        return img

    _, polys, _ = hp.load_layout()
    S = env.S
    pts = S.groupby(["i", "j"]).agg(x=("x", "first"), y=("y", "first")).reset_index()
    gs = goals.sets[g]
    gv = gs[np.argmin([np.hypot(S.x[v] - S.x[pj[-1]], S.y[v] - S.y[pj[-1]]) for v in gs])]
    goal_img = np.asarray(Image.open(RENDER_DIR / f"{env.name(gv)}.png"))
    frames = []
    for i in range(n):
        fig = plt.figure(figsize=(16, 7.6), dpi=80, facecolor="#10191e")
        for (fr, path, imgs, col, name, ok, x0) in ((fj, pj, imj, RED, "JEPA (trained encoder)", okj, 0.01),
                                                     (fp, pp, imp, BLUE, "DINOv2 patch (frozen encoder)", okp, 0.385)):
            k = min(i, len(fr[0]) - 1)
            x, y, w, st = fr[0][k], fr[1][k], fr[2][k], fr[3][k]
            done = k == len(fr[0]) - 1
            ax = fig.add_axes([x0, 0.30, 0.36, 0.60])
            ax.imshow(render(x, y, w))
            ax.set_xticks([])
            ax.set_yticks([])
            for s_ in ax.spines.values():
                s_.set_color(col)
                s_.set_linewidth(3)
            ax.set_title(f"{name} sees", color="white", fontsize=14, loc="left")
            act = ACTIONS[imgs[min(st, len(imgs) - 1)][0]] if not done else ""
            if done:
                status = "reached the shelf" if ok else f"stopped after {len(path) - 1} moves, not at the shelf"
            else:
                status = f"move {st + 1}: {act}"
            ax.text(8, 24, status, color="white", fontsize=12, bbox=dict(fc=col if not done else ("#1a7f37" if ok else "#555555"),
                                                                        ec="none", alpha=0.85))
            ax.text(8, H - 10, f"shortest path left: {int(goals.dist[g][path[min(st, len(path) - 1)]])} moves", color="white",
                    fontsize=10, bbox=dict(fc="black", ec="none", alpha=0.5))
            ti = fig.add_axes([x0, 0.02, 0.12, 0.24])
            nxt = imgs[min(st, len(imgs) - 1)][1] if not done else path[-1]
            ti.imshow(np.asarray(Image.open(RENDER_DIR / f"{env.name(nxt)}.png")))
            ti.set_xticks([])
            ti.set_yticks([])
            ti.set_title("imagines next" if not done else "final view", color="white", fontsize=10)
            tg = fig.add_axes([x0 + 0.13, 0.02, 0.12, 0.24])
            tg.imshow(goal_img)
            tg.set_xticks([])
            tg.set_yticks([])
            tg.set_title(f"goal: facing {g}", color="white", fontsize=10)
        am = fig.add_axes([0.765, 0.04, 0.225, 0.88])
        am.set_facecolor("#10191e")
        for sid, p in polys.items():
            c = p.mean(0)
            if 4.0 < c[0] < 9.5 and -3.5 < c[1] < 4.0:
                am.add_patch(Polygon(p, closed=True, fc="#3b4a52" if sid in AISLE else "#26343b", ec="#7c868c", lw=0.6))
                if sid in AISLE:
                    am.text(*c, AISLE.get(sid, ""), ha="center", va="center", fontsize=10, color="white",
                            fontweight="bold" if AISLE.get(sid, "") == g else "normal")
        am.scatter(pts.x, pts.y, s=3, color="#4d5a61")
        am.scatter(S.x[gs], S.y[gs], s=26, color="#f6d36b", alpha=0.5, linewidths=0)
        for fr, col in ((fj, RED), (fp, BLUE)):
            k = min(i, len(fr[0]) - 1)
            am.plot(fr[0][:k + 1], fr[1][:k + 1], color=col, lw=2.2)
            x, y, w = fr[0][k], fr[1][k], fr[2][k]
            am.add_patch(Wedge((x, y), 0.55, w - 45, w + 45, color=col, alpha=0.35, lw=0))
            am.scatter([x], [y], s=40, color=col, zorder=5, edgecolor="white", lw=0.8)
        am.scatter([S.x[s0]], [S.y[s0]], s=60, facecolor="none", edgecolor="white", lw=1.4, zorder=6)
        am.set_xlim(5.2, 8.9)
        am.set_ylim(-3.1, 3.6)
        am.set_aspect("equal")
        am.set_xticks([])
        am.set_yticks([])
        for s_ in am.spines.values():
            s_.set_color("#4d5a61")
        am.set_title("map: red JEPA, blue DINOv2 patch,\nyellow = goal set, white ring = start", color="white", fontsize=10)
        fig.text(0.01, 0.955, f"Same start, same goal (facing {g}), NeRF {zone} render at eye height 1.6 m. Each planner looks 16 moves "
                 "ahead in its own imagination, takes one real move, and plans again.", color="#a9b6be", fontsize=11)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        if i % 10 == 0:
            print(f"  frame {i + 1}/{n}", flush=True)
    import imageio
    tag = f"ep{a.episode}" if a.split == "interp" else a.split
    mp4 = FIG / f"comp765v2_planner_walkthrough_{tag}.mp4"
    imageio.mimsave(mp4, frames, fps=FPS, quality=8, macro_block_size=1)
    Image.fromarray(frames[len(frames) // 2]).save(FIG / f"comp765v2_planner_walkthrough_{tag}_poster.png")
    print("->", mp4)


if __name__ == "__main__":
    main()
