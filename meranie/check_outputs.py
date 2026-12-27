#!/usr/bin/env python3
"""Kontrola surovych vystupov. Nic v nich nemeni.

    python3 code/check_outputs.py ID07-M2-R1 [dalsie Run ID | all]     uplnost a kvalita
    python3 code/check_outputs.py all --finalize                        navyse .gz a SHA256SUMS na prenos
    python3 code/check_outputs.py --smoke                               vystupy smoke testu, porovnanie dvoch behov

Navratovy kod 1 = chybaju, su navyse, duplicitne alebo poskodene zaznamy. Neplatne a odrezane odpovede
su vysledok merania: vypisu sa, ale kontrolu nezhodia.
"""
import argparse
import collections
import glob
import gzip
import os
import shutil
import sys

import common as c


def raw_file(directory, stem):
    for ext in (".jsonl", ".jsonl.gz"):
        if os.path.exists(os.path.join(directory, stem + ext)):
            return os.path.join(directory, stem + ext)
    return None


def quality(rows):
    q = collections.Counter()
    errors = collections.Counter()
    for r in rows:
        text, finish, reasoning = c.answer(r)
        parsed, err = c.parse_answer(text, r["uloha"])
        q["platne"] += parsed is not None
        q["neplatne"] += parsed is None
        q["odrezane"] += finish == "length"
        q["premyslanie"] += bool(reasoning) or "<think>" in text
        usage = (r.get("odpoved") or {}).get("usage") or {}
        q["tokeny_vstup"] += usage.get("prompt_tokens") or 0
        q["tokeny_vystup"] += usage.get("completion_tokens") or 0
        if err:
            errors[err[:70]] += 1
    return q, errors


def check(cfg, run_id):
    run = cfg["runs"][run_id]
    path = raw_file(os.path.join(c.BASE, "outputs"), os.path.splitext(os.path.basename(run["output"]))[0])
    if not path:
        print(f"{run_id}: CHYBA vystup neexistuje")
        return False, None
    rows, broken = c.read_raw(path)
    ok = [r for r in rows if r["stav"] == "ok"]
    expected = {r["request_id"]: r["text_sha256"] for r in c.load_requests(run["prompt"], run["subset"])}
    ids = collections.Counter(r["request_id"] for r in ok)
    problems = {
        "chybaju": len(expected.keys() - ids.keys()), "navyse": len(ids.keys() - expected.keys()),
        "duplicity": sum(n - 1 for n in ids.values()),
        "zly_hash": sum(c.sha_json(r["poziadavka"]) != r["sha256_poziadavky"] or c.sha_json(r["odpoved"]) != r["sha256_odpovede"]
                        or expected.get(r["request_id"]) != r["text_sha256"] for r in ok),
        "ine_meranie": sum(r["run_id"] != run_id for r in rows)}
    good = not any(problems.values())
    q, errors = quality(ok)
    print(f"{run_id}: {'OK' if good else 'CHYBA'}  odpovedi {len(ok)}/{len(expected)}  {problems}  "
          f"technicke chyby {len(rows) - len(ok)}  neuplne riadky {broken}")
    print(f"    {dict(q)}")
    for text, n in errors.most_common(5):
        print(f"    neplatne {n}x: {text}")
    return good, path


def smoke(cfg):
    good = True
    by_run = collections.defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(c.BASE, "outputs_smoke", "*.jsonl"))):
        rows, broken = c.read_raw(path)
        ok = [r for r in rows if r["stav"] == "ok"]
        q, errors = quality(ok)
        good &= bool(ok) and len(ok) == len(rows) and not broken and (not q["premyslanie"] or cfg["generation"]["reasoning"] != "off")
        print(f"{os.path.basename(path)}: ok {len(ok)}/{len(rows)}  {dict(q)}  {dict(errors)}")
        stem, tag = os.path.basename(path)[:-6].rsplit("_", 1)
        by_run[stem][tag] = {r["request_id"]: c.answer(r)[0] for r in ok}
    for stem, tags in by_run.items():
        if len(tags) == 2:
            a, b = tags.values()
            print(f"{stem}: rovnaky text odpovede v behoch {' a '.join(tags)}: {sum(a[k] == b.get(k) for k in a)}/{len(a)}")
    print("SMOKE_OK" if good and by_run else "SMOKE_CHYBA")
    return good and bool(by_run)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = c.load_config()
    if args.smoke:
        sys.exit(0 if smoke(cfg) else 1)
    runs = list(cfg["runs"]) if args.runs == ["all"] else args.runs
    if not runs:
        ap.error("zadaj Run ID alebo all")
    results = [check(cfg, r) for r in runs]
    if not all(g for g, _ in results):
        sys.exit(1)
    if args.finalize:
        out = os.path.join(c.BASE, "outputs")
        for _, path in results:
            if path.endswith(".jsonl"):
                with open(path, "rb") as src, open(path + ".gz.tmp", "wb") as dst, \
                        gzip.GzipFile(filename="", fileobj=dst, mode="wb", mtime=0) as gz:
                    shutil.copyfileobj(src, gz)
                os.replace(path + ".gz.tmp", path + ".gz")
        names = sorted(os.path.basename(p) for p in glob.glob(out + "/*.jsonl.gz") + glob.glob(out + "/*.meta.*.json"))
        with open(os.path.join(out, "SHA256SUMS"), "w", encoding="utf-8") as f:
            f.writelines(f"{c.sha_file(os.path.join(out, n))}  {n}\n" for n in names)
        print(f"FINALIZE_OK: {len(names)} suborov v outputs/SHA256SUMS")


if __name__ == "__main__":
    main()
