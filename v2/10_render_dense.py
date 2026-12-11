"""v2 step 1: render a dense 0.25 m x 16-yaw grid over the pilot aisle at 224x224.

Same rules as salience_pipeline step 1 + load_views: the NeRF is chosen per view by strict training
support; a view is valid if >= MIN_STRICT training frames lie within STRICT_R_M facing within STRICT_DEG
and the clearance along the yaw is >= MIN_CLEAR_M. Validity does not depend on the image, so only valid
views are rendered. Resumable: existing PNGs are skipped.

  python 10_render_dense.py --plan-only      # candidates + validity counts, no rendering
  python 10_render_dense.py --limit 6        # smoke test
  python 10_render_dense.py                  # full run (overnight, tmux)"""
import argparse
import time

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from PIL import Image

from dense import (CANDIDATES_CSV, FX, FY, IMG, OUT, RENDER_DIR, STEP_M, VIEWS_CSV, YAWS, hp, lattice_ij, save_json,
                   sp, stem)

OLD_CELLS = sp.PROCESSED / "salience" / "pilot" / "cells_grid.csv"
ZONES = sp.AREAS["pilot"]["zones"]


def lattice_points():
    """Lattice points inside the old covered 0.5 m cells (closed squares), not inside a shelf."""
    cells = pd.read_csv(OLD_CELLS)
    pts = {}
    for r in cells.itertuples():
        for dx in (-STEP_M, 0.0, STEP_M):
            for dy in (-STEP_M, 0.0, STEP_M):
                x, y = round(r.x + dx, 3), round(r.y + dy, 3)
                cov = pts.setdefault((x, y), {z: False for z in ZONES})
                for z in ZONES:
                    cov[z] |= bool(getattr(r, f"cov_{z}"))
    P = pd.DataFrame([{"x": x, "y": y, **{f"cov_{z}": c[z] for z in ZONES}} for (x, y), c in pts.items()])
    _, polys, _ = hp.load_layout()
    inside = np.zeros(len(P), bool)
    for v in polys.values():
        inside |= MplPath(v).contains_points(P[["x", "y"]].values)
    return P[~inside].reset_index(drop=True), int(inside.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    t_all = time.time()

    P, n_in_shelf = lattice_points()
    geoms, eye = {}, {}
    for z in ZONES:
        G = sp.zone_geometry(z)
        geoms[z] = G
        eye[z], _ = sp.eye_height_model(G, z)
        P[f"camd_{z}"] = np.min(np.linalg.norm(P[["x", "y"]].values[:, None] - G["cam_store"][None, :, :2], axis=2), axis=1)
    ok = P[[f"cov_{z}" for z in ZONES]].values & (P[[f"camd_{z}" for z in ZONES]].values <= sp.MAX_CAM_M)
    n_far = int((~ok.any(1)).sum())
    cand = pd.DataFrame([{"x": r.x, "y": r.y, "zone": z, "yaw_deg": float(y), "camd": getattr(r, f"camd_{z}")}
                         for k, r in enumerate(P.itertuples()) for j, z in enumerate(ZONES) if ok[k, j] for y in YAWS])
    cand["n_support_strict"] = sp.strict_support(cand)
    best = (cand.sort_values(["n_support_strict", "camd"], ascending=[False, True])
            .groupby(["x", "y", "yaw_deg"]).head(1).reset_index(drop=True))
    e0, e1 = sp.layout_edges()
    d = np.c_[np.cos(np.radians(best.yaw_deg)), np.sin(np.radians(best.yaw_deg))]
    best["clearance_m"] = sp.ray_dist(best[["x", "y"]].values, d, e0, e1, 10.0)
    best["ok_support"] = best.n_support_strict >= sp.MIN_STRICT
    best["ok_clear"] = best.clearance_m >= sp.MIN_CLEAR_M
    best["valid"] = best.ok_support & best.ok_clear
    best["i"], best["j"] = zip(*[lattice_ij(x, y) for x, y in zip(best.x, best.y)])
    best["view"] = [stem(z, i, j, y) for z, i, j, y in zip(best.zone, best.i, best.j, best.yaw_deg)]
    best.to_csv(CANDIDATES_CSV, index=False)
    summary = dict(lattice_points=len(P) + n_in_shelf, in_shelf=n_in_shelf, too_far_from_cameras=n_far,
                   points_with_a_nerf=int(ok.any(1).sum()), candidate_views=len(best),
                   fail_support=int((~best.ok_support).sum()), fail_clearance=int((~best.ok_clear).sum()),
                   valid_views=int(best.valid.sum()), valid_points=int(best[best.valid].groupby(["x", "y"]).ngroups),
                   valid_by_zone=best[best.valid].zone.value_counts().to_dict(), eye_z_model=eye)
    print(summary, flush=True)
    if args.plan_only:
        save_json(summary, OUT / "render_plan.json")
        return

    jobs = best[best.valid]
    jobs = jobs[[not (RENDER_DIR / f"{v}.png").exists() for v in jobs.view]]
    if args.limit:
        jobs = jobs.head(args.limit)
    rows = pd.read_csv(VIEWS_CSV).to_dict("records") if VIEWS_CSV.exists() else []
    t_render = []
    for z, jz in jobs.groupby("zone", sort=False):
        pipeline = sp.load_lerf(z)
        Po = sp.Poser(geoms[z], pipeline)
        tpos, _ = sp.train_cams_store(pipeline, Po)
        for k, r in enumerate(jz.itertuples()):
            t0 = time.time()
            e = np.array([r.x, r.y, eye[z]])
            c2w = Po.c2w(e, r.yaw_deg)
            rgb, rel, acc = sp.render_view(pipeline, c2w, FX, FY, IMG / 2, IMG / 2, IMG, IMG)
            dt = time.time() - t0
            t_render.append(dt)
            Image.fromarray((rgb * 255).astype(np.uint8)).save(RENDER_DIR / f"{r.view}.png")
            np.savez_compressed(RENDER_DIR / f"{r.view}_rel.npz", rel=np.round(rel * 255).clip(0, 255).astype(np.uint8),
                                acc=np.round(acc * 255).clip(0, 255).astype(np.uint8))
            rows.append(dict(view=r.view, zone=z, x=r.x, y=r.y, i=r.i, j=r.j, yaw_deg=r.yaw_deg,
                             n_support_strict=r.n_support_strict, clearance_m=r.clearance_m, camd=r.camd,
                             nearest_cam_m=float(np.linalg.norm(tpos - e[:2], axis=1).min()),
                             acc_mean=float(acc.mean()), render_s=dt, eye_z_model=eye[z]))
            if k % 25 == 0 or k == len(jz) - 1:
                pd.DataFrame(rows).to_csv(VIEWS_CSV, index=False)
                print(f"  {z} {k + 1}/{len(jz)}  {np.mean(t_render[-25:]):.2f} s/view  "
                      f"elapsed {(time.time() - t_all) / 60:.1f} min", flush=True)
        del pipeline
        import torch
        torch.cuda.empty_cache()
    V = pd.DataFrame(rows)
    V.to_csv(VIEWS_CSV, index=False)
    summary.update(rendered_this_run=len(t_render), views_on_disk=len(V),
                   s_per_view_mean=float(V.render_s.mean()) if len(V) else None,
                   s_per_view_median=float(V.render_s.median()) if len(V) else None,
                   total_render_h=float(V.render_s.sum() / 3600) if len(V) else None,
                   wall_this_run_min=(time.time() - t_all) / 60)
    if not args.limit:
        save_json(summary, OUT / "render_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
