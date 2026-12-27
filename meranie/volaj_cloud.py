#!/usr/bin/env python3
"""Kontrolná podmienka (M5) na overovacej sade pre komerčné modely gpt-6.2-sol a DeepSeek V4 Pro.

    export OPENAI_API_KEY=...        # alebo DEEPSEEK_API_KEY; kľúč sa číta len z prostredia a nikam sa nezapisuje
    python3 meranie/volaj_cloud.py ID04 --poziadavky poziadavky_m5.jsonl.gz --vystup vystup/

Surové odpovede sa len pripájajú do súboru, hotové požiadavky sa pri ďalšom spustení preskočia. Technická chyba má
najviac 5 pokusov. Odpoveď v neplatnom formáte sa zopakuje raz.
"""
import argparse
import collections
import concurrent.futures as cf
import datetime
import gzip
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

import common as c

KONFIGURACIE = {
    "ID04": {"provider": "OpenAI", "model": "gpt-6.2-sol", "url": "https://api.openai.com/v1/chat/completions", "kluc": "OPENAI_API_KEY",
             "parametre": {"max_completion_tokens": 16000, "reasoning_effort": "low"}},
    "ID06": {"provider": "DeepSeek", "model": "deepseek-v4-pro", "url": "https://api.deepseek.com/chat/completions", "kluc": "DEEPSEEK_API_KEY",
             "parametre": {"max_tokens": 2000, "thinking": {"type": "disabled"}, "temperature": 0}}}
# DeepSeek občas skomolí názov kategórie; tieto dva tvary sa považujú za platnú hodnotu
NORMALIZACIA = {"znizuje_obe": "znizuje_oboje", "znizuje_obeje": "znizuje_oboje"}


def cas():
    return datetime.datetime.now().astimezone().isoformat()


def rozober(riadok):
    """-> (hodnoty | None, chyba | None)"""
    text = c.answer(riadok)[0]
    if riadok["provider"] == "DeepSeek":
        text = re.sub(r'("mechanizmus_opatrenia":\s*")(\w+)"', lambda m: f'{m[1]}{NORMALIZACIA.get(m[2], m[2])}"', text)
    return c.parse_answer(text, riadok["uloha"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id", choices=KONFIGURACIE)
    ap.add_argument("--poziadavky", required=True)
    ap.add_argument("--vystup", required=True)
    args = ap.parse_args()
    k = KONFIGURACIE[args.id]
    kluc = os.environ.get(k["kluc"]) or ap.error(f"v prostredí chýba {k['kluc']}")
    with gzip.open(args.poziadavky, "rt", encoding="utf-8") as f:
        poziadavky = [r for r in map(json.loads, f) if r["vyber_100"]]
    os.makedirs(args.vystup, exist_ok=True)
    cesta = os.path.join(args.vystup, f"{args.id}_M5_RUN1.jsonl")
    odpovedi, hotove = collections.Counter(), set()
    for x in c.read_raw(cesta)[0]:
        if x["stav"] == "ok":
            odpovedi[x["request_id"]] += 1
            if rozober(x)[0] or odpovedi[x["request_id"]] >= 2:
                hotove.add(x["request_id"])
    zamok, stop = threading.Lock(), threading.Event()

    def jedna(r):
        telo = {"model": k["model"], "messages": r["messages"], **k["parametre"]}
        data = json.dumps(telo, ensure_ascii=False).encode()
        hlavicky = {"Content-Type": "application/json", "Authorization": "Bearer " + kluc}
        technicke, formatove = 0, odpovedi[r["request_id"]]
        while not stop.is_set():
            zaciatok, tik, odpoved, chyba, kod = cas(), time.perf_counter(), None, "", None
            try:
                with urllib.request.urlopen(urllib.request.Request(k["url"], data=data, headers=hlavicky), timeout=600) as h:
                    odpoved = json.loads(h.read())
            except urllib.error.HTTPError as e:
                kod, chyba = e.code, f"HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}"
            except Exception as e:                       # spojenie, časový limit, neplatný JSON servera
                chyba = f"{type(e).__name__}: {e}"
            riadok = {"run_id": f"{args.id}-M5-R1", "request_id": r["request_id"], "uloha": r["uloha"], "davka": r["davka"], "risk_id": r["risk_id"],
                      "prompt": r["prompt"], "provider": k["provider"], "model": k["model"], "stav": "chyba" if odpoved is None else "ok",
                      "chyba": chyba, "pokus": technicke + formatove + 1, "ts_start": zaciatok, "ts_end": cas(),
                      "latencia_s": round(time.perf_counter() - tik, 3), "text_sha256": r["text_sha256"], "poziadavka": telo, "odpoved": odpoved}
            with zamok, open(cesta, "a", encoding="utf-8") as f:
                f.write(json.dumps(riadok, ensure_ascii=False) + "\n")
            if odpoved is None:
                technicke += 1
                if kod in (400, 401, 403, 404):          # chyba nastavenia alebo prístupu, ďalšie volania nemajú zmysel
                    stop.set()
                if technicke >= 5 or (kod and kod not in (408, 409, 429, 500, 502, 503, 504, 529)):
                    return
                time.sleep(min(60, 4 * 2 ** technicke))
                continue
            formatove += 1
            if rozober(riadok)[0] or formatove >= 2:
                return

    zostava = [r for r in poziadavky if r["request_id"] not in hotove]
    print(f"{args.id}: zostáva {len(zostava)} z {len(poziadavky)}")
    with cf.ThreadPoolExecutor(12) as bazen:
        list(bazen.map(jedna, zostava))


if __name__ == "__main__":
    main()
