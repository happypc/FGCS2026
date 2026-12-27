"""Vypise premenne z config.json pre shell skripty (eval)."""
import os
import shlex

import common as c

cfg = c.load_config()
root = os.path.expanduser(cfg["server"]["shared_dir"])
e, m, s = cfg["engine"], cfg["model"], cfg["server"]
mdir = os.path.join(root, "models", cfg["config_id"])
for key, value in {
    "ENGINE_DIR": os.path.join(root, "engine", e["build"]), "ENGINE_URL": e["url"], "ENGINE_SHA256": e["sha256"],
    "CUDART_URL": e["cudart_url"], "CUDART_SHA256": e["cudart_sha256"],
    "MODEL_DIR": mdir, "MODEL_PATH": os.path.join(mdir, m["files"][0]["name"]), "MODEL_SHA256": ",".join(f["sha256"] for f in m["files"]),
    "MODEL_FILES": "\n".join(f"{f['url']} {os.path.join(mdir, f['name'])} {f['sha256']} {f['bytes']}" for f in m["files"]),
    "CID": cfg["config_id"], "STRESS": " ".join(f"{r['concurrency']}:{i}" for i, r in cfg["runs"].items() if r["measurement"].startswith("S")),
    "MODEL_GB": -(-sum(f["bytes"] for f in m["files"]) // 10**9), "DISK_LIMIT_GB": s["disk_limit_gb"], "PARALLEL": s["parallel"],
    "CTX_TOTAL": s["parallel"] * s["ctx_per_slot"], "TEMPLATE_KWARGS": __import__("json").dumps(cfg["generation"]["chat_template_kwargs"]),
    "REASONING": cfg["generation"]["reasoning"],
}.items():
    print(f"{key}={shlex.quote(str(value))}")
