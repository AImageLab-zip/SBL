"""Parse the PBGG grade sheets (one Excel file per set, shared by the authors on request; academic use only, never
redistribute them or files derived from them) into one CSV: slide_id (P1_ / P2_ prefix, as datasets/pbgg/convert.py),
one column per pathologist (P01 ... P11, ISUP grade group 1-5; empty = not graded).

    python datasets/pbgg/parse_grades.py --set1 <UKK sheet>.xlsx --set2 <WNS sheet>.xlsx --out <pbgg>/pbgg_grades.csv

Needs `pip install openpyxl`. Expected layout: a FILENAME column (e.g. 1_003.ome.tiff) and columns P01_GG, P02_GG, ...
"""
import argparse
from pathlib import Path

import pandas as pd


def read(path: Path, prefix: str) -> pd.DataFrame:
    d = pd.read_excel(path)
    d = d[d["FILENAME"].notna()]
    out = pd.DataFrame({"slide_id": prefix + d["FILENAME"].astype(str).str.replace(".ome.tiff", "", regex=False)})
    for c in d.columns:
        if c.endswith("_GG"):
            out[c.removesuffix("_GG")] = pd.to_numeric(d[c], errors="coerce").astype("Int64")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set1", type=Path, required=True, help="PBGG-1 (UKK) sheet")
    ap.add_argument("--set2", type=Path, required=True, help="PBGG-2 (WNS) sheet")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    df = pd.concat([read(a.set1, "P1_"), read(a.set2, "P2_")], ignore_index=True).sort_values("slide_id")
    readers = sorted(c for c in df.columns if c != "slide_id")
    df = df[["slide_id", *readers]]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} slides, readers {readers}; grades per reader: {df[readers].notna().sum().to_dict()}")


if __name__ == "__main__":
    main()
