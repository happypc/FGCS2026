"""Spolocne funkcie balika merania (len standardna kniznica Pythonu)."""
import csv
import gzip
import hashlib
import json
import os
import re

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ATTRIBUTES = ("pravdepodobnost_pred", "nasledok_pred", "pravdepodobnost_po", "nasledok_po",
              "mechanizmus_opatrenia", "primeranost_opatrenia")


def load_config():
    with open(os.path.join(BASE, "config.json"), encoding="utf-8") as f:
        return json.load(f)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_json(obj):
    """Rovnaky hash ako llm_common._sha256 v archive cloudovych volani."""
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def verify_package():
    """Overi vsetky subory balika voci SHA256SUMS. Vracia hash samotneho zoznamu."""
    sums = os.path.join(BASE, "SHA256SUMS")
    with open(sums, encoding="utf-8") as f:
        for line in f:
            digest, name = line.rstrip("\n").split("  ", 1)
            if sha_file(os.path.join(BASE, name)) != digest:
                raise SystemExit(f"ZASTAVENE: subor balika sa zmenil: {name}")
    return sha_file(sums)


def load_requests(prompt, subset):
    rows = []
    with gzip.open(os.path.join(BASE, "data", f"poziadavky_{prompt}.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if subset == "100" and not r["vyber_100"]:
                continue
            text = json.dumps([m["content"] for m in r["messages"]], ensure_ascii=False)
            if hashlib.sha256(text.encode("utf-8")).hexdigest() != r["text_sha256"]:
                raise SystemExit(f"ZASTAVENE: text poziadavky nesedi s hashom: {r['request_id']}")
            rows.append(r)
    return rows


def topic(uloha):
    return int(re.search(r"(\d+)$", uloha).group(1))


def schema_name(uloha):
    """Temy 1-2: rezidualne hodnoty 1-5; od Temy 3 prompt povoluje aj 0."""
    return "schema_T03_T10.json" if topic(uloha) >= 3 else "schema_T01_T02.json"


def load_schema(uloha):
    with open(os.path.join(BASE, "data", schema_name(uloha)), encoding="utf-8") as f:
        return json.load(f)


def read_raw(path):
    """Riadky surového vystupu. Neuplny posledny riadok (pad jobu) sa preskoci a ohlasi."""
    rows, broken = [], 0
    if os.path.exists(path):
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    broken += 1
    return rows, broken


def answer(row):
    """-> (text odpovede, finish_reason, reasoning_content)"""
    choice = (((row.get("odpoved") or {}).get("choices")) or [{}])[0]
    msg = choice.get("message") or {}
    return msg.get("content") or "", choice.get("finish_reason"), msg.get("reasoning_content") or ""


def parse_answer(text, uloha):
    """Rovnake pravidla ako red_prompt.parse_red. -> (dict | None, chyba | None)"""
    s = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, re.DOTALL)
    try:
        d = json.loads(m.group(1) if m else s)
    except json.JSONDecodeError as e:
        return None, f"neplatny JSON: {e}"
    if not isinstance(d, dict):
        return None, "odpoved nie je objekt"
    props = load_schema_cached(uloha)["properties"]
    for key, rule in props.items():
        if key not in d:
            return None, f"chyba pole {key}"
        if "enum" in rule and (isinstance(d[key], (bool, float)) or d[key] not in rule["enum"]):
            return None, f"{key}={d[key]!r} mimo povolenych hodnot"
    return d, None


_SCHEMAS = {}


def load_schema_cached(uloha):
    return _SCHEMAS.setdefault(schema_name(uloha), load_schema(uloha))


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
