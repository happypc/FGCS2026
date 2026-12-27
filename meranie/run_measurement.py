#!/usr/bin/env python3
"""Jedno meranie (Run ID) proti lokalnemu llama-serveru. Surovy vystup sa len pripaja.

    python3 code/run_measurement.py ID07-M2-R1 --url http://127.0.0.1:PORT
    python3 code/run_measurement.py ID07-M2-R1 --url ... --smoke 5 --concurrency 1 --tag p1

Pravidla: technicka chyba (HTTP, spojenie) = najviac 3 pokusy, kazdy sa zapise. Neplatna alebo odrezana
odpoved sa NEOPAKUJE, zapise sa tak, ako prisla. Pri opatovnom spusteni sa hotove poziadavky preskocia.
"""
import argparse
import concurrent.futures as cf
import datetime
import fcntl
import json
import os
import platform
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import common as c

SCHEMA = "archiv-volani-1"      # rovnaka struktura ako archiv cloudovych volani, plus polia behu na serveri


def now():
    return datetime.datetime.now().astimezone().isoformat()


def http(url, path, body=None, timeout=1800):
    headers = {"Content-Type": "application/json"}
    if os.environ.get("LLAMA_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["LLAMA_API_KEY"]
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    with urllib.request.urlopen(urllib.request.Request(url + path, data=data, headers=headers), timeout=timeout) as r:
        return r.read().decode("utf-8")


def command(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def build_body(cfg, req):
    g = cfg["generation"]
    msgs = req["messages"]
    if g.get("merge_system"):                        # sablona povoluje len jednu systemovu spravu; text sa nemeni
        n = sum(m["role"] == "system" for m in msgs)
        msgs = [{"role": "system", "content": "\n\n".join(m["content"] for m in msgs[:n])}] + msgs[n:]
    body = {"model": cfg["config_id"], "messages": msgs, "stream": False,
            "temperature": g["temperature"], "seed": g["seed"], "max_tokens": g["max_tokens"],
            "repeat_penalty": 1.0, "cache_prompt": False, "chat_template_kwargs": g["chat_template_kwargs"]}
    if g["enforce_schema"]:
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "red", "strict": True, "schema": c.load_schema_cached(req["uloha"])}}
    return body


def render(url, body):
    return json.loads(http(url, "/apply-template", {k: body[k] for k in ("messages", "chat_template_kwargs")}))["prompt"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_id")
    ap.add_argument("--url", required=True)
    ap.add_argument("--smoke", type=int, default=0, help="len N poziadaviek, vystup do outputs_smoke/")
    ap.add_argument("--concurrency", type=int)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    package = c.verify_package()
    cfg = c.load_config()
    if args.run_id not in cfg["runs"]:
        raise SystemExit(f"Nezname Run ID {args.run_id}; povolene: {', '.join(cfg['runs'])}")
    run = cfg["runs"][args.run_id]
    requests = c.load_requests(run["prompt"], run["subset"])
    if len(requests) != run["calls"]:
        raise SystemExit(f"ZASTAVENE: poziadaviek {len(requests)}, plan {run['calls']}")
    if args.smoke:                                   # rovnomerne z celeho vyberu, aby boli zastupene rozne temy
        requests = requests[::max(1, len(requests) // args.smoke)][:args.smoke]
    concurrency = args.concurrency or cfg["server"]["parallel"]

    out_dir = os.path.join(c.BASE, "outputs_smoke" if args.smoke else "outputs")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(run["output"]))[0] + (f"_{args.tag}" if args.tag else "")
    raw_path = os.path.join(out_dir, stem + ".jsonl")
    lock = open(raw_path + ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"ZASTAVENE: meranie {args.run_id} uz bezi")

    old, broken = c.read_raw(raw_path)
    if broken:                                       # ukonci neuplny riadok po pade, nic nemaze
        with open(raw_path, "a", encoding="utf-8") as f:
            f.write("\n")
    done = {r["request_id"] for r in old if r["stav"] == "ok"}
    todo = [r for r in requests if r["request_id"] not in done]
    print(f"{args.run_id}: spolu {len(requests)}, hotovych {len(done)}, zostava {len(todo)}, subezne {concurrency}", flush=True)

    # Kontrola sablony este pred prvym volanim modelu
    suffix = cfg["generation"]["expected_prompt_suffix"]
    sample = render(args.url, build_body(cfg, requests[0]))
    if suffix and not sample.endswith(suffix):
        raise SystemExit(f"ZASTAVENE: prompt nekonci na {suffix!r}, ale na {sample[-60:]!r} (premyslanie nie je vypnute?)")
    for text in cfg["generation"].get("expected_prompt_contains", []):
        if text not in sample:
            raise SystemExit(f"ZASTAVENE: v prompte chyba {text!r}")
    for m in requests[0]["messages"]:                # sablona nesmie potichu vynechat ziadnu spravu
        if m["content"].strip() not in sample:
            raise SystemExit(f"ZASTAVENE: sablona vynechala spravu ({m['role']}, {len(m['content'])} znakov)")

    job = os.environ.get("SLURM_JOB_ID", "local")
    started = time.time()
    meta = {"run_id": args.run_id, "run": run, "smoke": args.smoke, "concurrency": concurrency, "started": now(),
            "package_sha256": package, "config": cfg, "argv": sys.argv, "resumed_from": len(done), "host": platform.node(),
            "python": platform.python_version(), "os": platform.platform(),
            "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_JOB") or k in ("SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE")},
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "server_command": os.environ.get("LLAMA_CMD"),
            "server_version": os.environ.get("LLAMA_VERSION"), "model_sha256_verified": os.environ.get("MODEL_SHA256"),
            "gpu": command("nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total,memory.used", "--format=csv"),
            "server_props": json.loads(http(args.url, "/props"))}
    meta_path = os.path.join(out_dir, f"{stem}.meta.{job}.{int(started)}.json")

    def save_meta(**extra):
        meta.update(extra)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    save_meta()

    raw = open(raw_path, "a", encoding="utf-8")
    write_lock, stop = threading.Lock(), threading.Event()
    count = {"ok": 0, "failed": 0}

    def write(row):
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with write_lock:
            raw.write(line)
            raw.flush()
            os.fsync(raw.fileno())

    def one(req):
        body = build_body(cfg, req)
        for attempt in range(1, 4):
            if stop.is_set():
                return
            t0, tic = now(), time.perf_counter()
            prompt_text, text, resp, status, err = None, None, None, "ok", ""
            try:
                prompt_text = render(args.url, body)
                text = http(args.url, "/v1/chat/completions", body)
                resp = json.loads(text)
            except urllib.error.HTTPError as e:
                text = e.read().decode("utf-8", "replace")
                status, err = "chyba", f"HTTP {e.code}"
            except Exception as e:                   # spojenie, casovy limit, neplatny JSON servera
                status, err = "chyba", f"{type(e).__name__}: {e}"
            write({"schema": SCHEMA, "run_id": args.run_id, "kampan": args.run_id, "request_id": req["request_id"],
                   "uloha": req["uloha"], "davka": req["davka"], "risk_id": req["risk_id"], "prompt": req["prompt"],
                   "provider": "llama.cpp", "model": cfg["model"]["file"], "rezim": "slurm", "beh": run["repeat"],
                   "stav": status, "chyba": err, "pokus": attempt, "ts_start": t0, "ts_end": now(),
                   "latencia_s": round(time.perf_counter() - tic, 3), "slurm_job_id": job, "text_sha256": req["text_sha256"],
                   "sha256_poziadavky": c.sha_json(body), "sha256_odpovede": c.sha_json(resp) if resp is not None else None,
                   "poziadavka": body, "prompt_po_sablone": prompt_text, "odpoved": resp,
                   "odpoved_text": text if resp is None else None})
            if status == "ok":
                with write_lock:
                    count["ok"] += 1
                    n = count["ok"]
                if n % 100 == 0:
                    speed = n / (time.time() - started)
                    print(f"  {n}/{len(todo)}  {speed:.2f}/s  zostava {(len(todo) - n) / speed / 60:.0f} min", flush=True)
                return
            time.sleep(2 * attempt)
        with write_lock:
            count["failed"] += 1
            if count["failed"] >= 10:                # server je zrejme dole
                stop.set()

    with cf.ThreadPoolExecutor(concurrency) as pool:
        for fut in [pool.submit(one, r) for r in todo]:
            fut.result()
    raw.close()
    seconds = time.time() - started
    save_meta(finished=now(), seconds=round(seconds, 1), ok=count["ok"], failed=count["failed"],
              stopped_early=stop.is_set(), seconds_per_call=round(seconds / max(1, count["ok"]), 3))
    print(f"{args.run_id}: ok {count['ok']}, zlyhalo {count['failed']}, {seconds / 60:.1f} min -> {raw_path}", flush=True)
    if count["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
