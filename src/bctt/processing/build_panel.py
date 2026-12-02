"""Gộp JSON thô -> panel BCTC năm (mã x năm) kèm thông tin công ty. Ra data/processed/fs_panel.csv."""
import glob
import os

import pandas as pd

from bctt.config import PROCESSED, RAW
from bctt.io import load_wi


def main():
    parts = {}
    for fn in sorted(glob.glob(str(RAW / "fs20*.json"))):
        y = int(os.path.basename(fn)[2:6])
        parts.setdefault(y, []).append(load_wi(fn))
    out = []
    for y, ps in parts.items():
        m = None
        for p in ps:
            p = p.drop(columns=[c for c in ["quarter"] if c in p]).drop_duplicates(["symbol", "year"])
            if m is None:
                m = p
            else:
                new = [c for c in p if c not in m or c in ("symbol", "year")]
                m = m.merge(p[new], on=["symbol", "year"], how="outer") if len(new) > 2 else m
                ov = [c for c in p if c in m and c not in ("symbol", "year")]
                if ov:  # lấp chỗ trống từ phần chồng lấn (vd. fs2025_C2 bổ sung mã bị cắt)
                    m = m.set_index(["symbol", "year"]).combine_first(
                        p.set_index(["symbol", "year"])).reset_index()
        out.append(m)
    fs = pd.concat(out, ignore_index=True)
    comp = pd.concat([load_wi(RAW / "comp_asc.json"), load_wi(RAW / "comp_desc.json")]).drop_duplicates("symbol")
    df = fs.merge(comp, on="symbol", how="left")
    df["borrowings"] = df[["bs321", "bs339"]].sum(axis=1, min_count=1)
    df = df.sort_values(["symbol", "year"]).reset_index(drop=True)
    df.to_csv(PROCESSED / "fs_panel.csv", index=False, encoding="utf-8-sig")
    print("panel:", df.shape)
    print(df.groupby("year").size().to_string())


if __name__ == "__main__":
    main()
