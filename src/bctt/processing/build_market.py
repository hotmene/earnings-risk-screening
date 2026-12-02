"""Bảng thị trường: vốn hóa/số CP tại 31/3 (gắn với BCTC năm y-1) và kế hoạch LNST 2026.
Ra data/interim/market_cap_0331.csv và plan_2026.csv."""
import pandas as pd

from bctt.config import INTERIM, MARKET_DATE_YEARS, RAW
from bctt.io import load_wi


def main():
    mk = []
    for y in MARKET_DATE_YEARS:
        u = pd.concat([load_wi(RAW / f"rd{y}_a.json"), load_wi(RAW / f"rd{y}_d.json")]).drop_duplicates("symbol")
        u["year"] = y - 1  # giá/vốn hóa ngày giao dịch cuối ≤31/3 năm y, gắn với BCTC năm y-1
        mk.append(u[["symbol", "year", "market_cap", "shares"]])
    mk = pd.concat(mk)
    mk.to_csv(INTERIM / "market_cap_0331.csv", index=False)
    plan = pd.concat([load_wi(RAW / "plan26_a.json"), load_wi(RAW / "plan26_d.json")]).drop_duplicates("symbol")
    plan.to_csv(INTERIM / "plan_2026.csv", index=False)
    print("vốn hóa:", mk.shape, "| kế hoạch 2026:", plan.shape)


if __name__ == "__main__":
    main()
