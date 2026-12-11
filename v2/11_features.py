"""v2 step 1b: DINOv2 ViT-S/14 CLS + 256 patch tokens for every dense render (already 224x224, no resize),
DeepGaze IIE and LERF relevancy pooled to 16x16 patch scores, and the old-vs-new feature check at the
poses both grids share."""
import importlib
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

from dense import C, FEATURES_NPZ, MAPS_NPZ, OUT, RENDER_DIR, VIEWS_CSV, save_json, sp

VF = importlib.import_module("worldmodel.01_view_features")
BATCH = 64


def pool16(m):
    t = torch.tensor(np.asarray(m, np.float32))[None, None]
    return torch.nn.functional.adaptive_avg_pool2d(t, (16, 16))[0, 0].numpy().ravel()


def main():
    t0 = time.time()
    V = pd.read_csv(VIEWS_CSV)
    V = V[[(RENDER_DIR / f"{v}.png").exists() for v in V.view]].reset_index(drop=True)
    print(f"{len(V)} rendered views")

    enc = VF.Encoder(C.DINO_MODEL)
    cls, pat = [], []
    for b in range(0, len(V), BATCH):
        ims = [Image.open(RENDER_DIR / f"{v}.png").convert("RGB") for v in V.view[b:b + BATCH]]
        c, p = enc(ims)
        cls.append(c)
        pat.append(p.astype(np.float16))
    cls, pat = np.concatenate(cls), np.concatenate(pat)
    np.savez_compressed(FEATURES_NPZ, cls=cls, patches=pat, view=V.view.values, model=C.DINO_MODEL)
    print(f"DINOv2 done: cls {cls.shape}, patches {pat.shape}, {time.time() - t0:.0f}s", flush=True)
    del enc
    torch.cuda.empty_cache()

    dg = sp.DeepGaze()
    dgm, query_a, query_b = [], [], []
    for v in V.view:
        im = Image.open(RENDER_DIR / f"{v}.png").convert("RGB").resize((448, 448), Image.BICUBIC)
        _, logd, _ = dg(np.asarray(im))
        dgm.append(pool16(np.exp(logd)))
        rel = np.load(RENDER_DIR / f"{v}_rel.npz")["rel"].astype(np.float32) / 255
        query_a.append(pool16(rel[0]))
        query_b.append(pool16(rel[1]))
    np.savez_compressed(MAPS_NPZ, deepgaze=np.array(dgm), lerf_query_a=np.array(query_a),
                        lerf_query_b=np.array(query_b), view=V.view.values)
    print(f"attention maps done, {time.time() - t0:.0f}s", flush=True)

    # ---- old vs new at shared poses (same zone, x, y, yaw; old = 640x480 squashed to 224)
    ix = pd.read_csv(C.index_path())
    old = np.load(C.features_path())
    ix["row"] = np.arange(len(ix))
    ix = ix[ix.is_primary & ix.is_valid]
    key_old = {(z, round(x, 2), round(y, 2), int(round(yw)) % 360): r for z, x, y, yw, r in zip(ix.zone, ix.x, ix.y, ix.yaw, ix.row)}
    pairs = [(k, key_old.get((z, round(x, 2), round(y, 2), int(round(yw)) % 360)))
             for k, (z, x, y, yw) in enumerate(zip(V.zone, V.x, V.y, V.yaw_deg))]
    pairs = [(k, r) for k, r in pairs if r is not None]
    a = cls[[k for k, _ in pairs]]
    b = old["cls"][[r for _, r in pairs]].astype(np.float32)
    cs = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    an = a / np.linalg.norm(a, axis=1, keepdims=True)
    bn = b / np.linalg.norm(b, axis=1, keepdims=True)
    top1 = float((np.argmax(an @ bn.T, 1) == np.arange(len(a))).mean())
    res = dict(n_views=len(V), n_shared_poses=len(pairs), cls_cos_median=float(np.median(cs)),
               cls_cos_p10=float(np.percentile(cs, 10)), cls_cos_min=float(cs.min()),
               shared_pose_retrieval_top1=top1, minutes=(time.time() - t0) / 60)
    save_json(res, OUT / "features_check.json")
    print(res)


if __name__ == "__main__":
    main()
