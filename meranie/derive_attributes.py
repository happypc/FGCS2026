#!/usr/bin/env python3
"""Odvodena tabulka po atributoch (vrstva 3): 1 riadok = meranie x riziko x atribut. Spusta sa lokalne po stiahnuti vystupov.

    python3 code/derive_attributes.py --raw <adresar so stiahnutymi outputs> --blue <atributy_blue.csv> --out <subor.csv>

Surove subory len cita. Neplatna odpoved ma prazdnu hodnotu a platna = 0. nasledok_po = null znamena
"opatrenie nasledok nemeni": v stlpci hodnota ostava null, hodnota_pouzita = nasledok_pred.
"""
import argparse
import csv
import os

import common as c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--blue", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = c.load_config()
    blue = {(r["uloha"], r["davka"], r["risk_id"]): r for r in c.read_csv(args.blue)}
    total = 0
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config_id", "run_id", "meranie", "prompt", "beh", "uloha", "davka", "risk_id", "vyber_100", "atribut",
                    "blue", "hodnota", "hodnota_pouzita", "zdovodnenie", "platna", "chyba", "finish_reason", "sha256_odpovede"])
        for run_id, run in cfg["runs"].items():
            if not run["measurement"].startswith("M"):
                continue
            stem = os.path.join(args.raw, os.path.splitext(os.path.basename(run["output"]))[0])
            path = next((stem + e for e in (".jsonl.gz", ".jsonl") if os.path.exists(stem + e)), None)
            if not path:
                print(f"{run_id}: vystup chyba, preskakujem")
                continue
            for r in sorted((x for x in c.read_raw(path)[0] if x["stav"] == "ok"), key=lambda x: x["request_id"]):
                text, finish, _ = c.answer(r)
                d, err = c.parse_answer(text, r["uloha"])
                b = blue[(r["uloha"], r["davka"], r["risk_id"])]
                for a in c.ATTRIBUTES:
                    v = d[a] if d else ""
                    used = d["nasledok_pred"] if d and a == "nasledok_po" and v is None else v
                    w.writerow([cfg["config_id"], run_id, run["measurement"], r["prompt"], r["beh"], r["uloha"], r["davka"], r["risk_id"],
                                b["vyber_100"], a, b["blue_" + a], "null" if v is None else v, used,
                                d[a + "_zdovodnenie"] if d else "", int(d is not None), err or "", finish, r["sha256_odpovede"]])
                    total += 1
    print(f"{total} riadkov -> {args.out}")


if __name__ == "__main__":
    main()
