"""Export the typed-policy results (34_typed_policy.py) as small JSON files {rows, meta} for the results page.
Writes OUT/page_typed_r2.json, page_typed_deltas.json, page_typed_d.json. Run: python 35_typed_page_data.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dense import OUT

GROUPS = ["stopper", "glancer", "passer", "non-stopper"]


def clean(df):
    return [{k: (None if isinstance(v, float) and np.isnan(v) else (round(v, 4) if isinstance(v, float) else v))
             for k, v in r.items()} for r in df.to_dict("records")]


def write(name, df, src):
    code = Path(__file__).read_text()
    meta = [{"label": "35_typed_page_data.py", "value": code, "type": "code", "lang": "python"},
            {"label": "Input", "value": src},
            {"label": "Produced by", "value": "v2/33_typed_steps.py -> v2/34_typed_policy.py (test days, 2000 visit bootstraps)"}]
    (OUT / name).write_text(json.dumps({"rows": clean(df), "meta": meta}))
    print(name, len(df))


def main():
    t = pd.read_csv(OUT / "typed_policy.csv")
    t = t[t.group.isin(GROUPS) & t.variant.isin(["shared", "shared+type", "per-type", "no goal"])]
    t["key"] = t.variant + "|" + t.view + "|" + t.group
    write("page_typed_r2.json", t[["key", "variant", "view", "group", "n_visits", "n_moves", "r2", "r2_lo", "r2_hi",
                                   "acc"]], "typed_policy.csv")
    d = pd.read_csv(OUT / "typed_policy_deltas.csv")
    d = d[d.variant.isin(["shared", "shared+type", "per-type"])]
    d["key"] = d.kind + "|" + d.variant + "|" + d.group
    write("page_typed_deltas.json", d[["key", "kind", "variant", "group", "delta", "lo", "hi"]], "typed_policy_deltas.csv")
    x = pd.read_csv(OUT / "typed_policy_d.csv")
    x = x[x.group.isin(GROUPS) & x.model.str.contains(" - shared")]
    x["key"] = x.model + "|" + x.group
    write("page_typed_d.json", x[["key", "model", "group", "delta", "lo", "hi"]], "typed_policy_d.csv")


if __name__ == "__main__":
    main()
