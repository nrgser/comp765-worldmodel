"""v2: strict interpolation split. Same held-out points as 'interp', but every training transition whose
next state s' is a held-out view is dropped, so no model (and no trainable encoder) ever sees a held-out
image during training, not even as a prediction target."""
import numpy as np

from dense import OUT, save_json

tr = np.load(OUT / "trans_interp_train.npy")
te = np.load(OUT / "trans_interp_test.npy")
m = np.load(OUT / "test_mask_interp.npy")
keep = ~m[tr[:, 2]]
np.save(OUT / "trans_interp_strict_train.npy", tr[keep])
np.save(OUT / "trans_interp_strict_test.npy", te)
np.save(OUT / "test_mask_interp_strict.npy", m)
info = dict(interp_train=len(tr), dropped_into_heldout=int((~keep).sum()), strict_train=int(keep.sum()), test=len(te))
save_json(info, OUT / "strict_split.json")
print(info)
