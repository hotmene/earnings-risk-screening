"""Đọc file JSON thô của WiData MCP thành DataFrame."""
import json
import pandas as pd


def load_wi(path) -> pd.DataFrame:
    j = json.load(open(path, encoding="utf-8"))
    if isinstance(j, list):            # một số file bị bọc: [{"text": "<json>"}]
        j = json.loads(j[0]["text"])
    d = j["data"]
    return pd.DataFrame(d["dong"], columns=d["cot"]) if isinstance(d, dict) else pd.DataFrame(d)
