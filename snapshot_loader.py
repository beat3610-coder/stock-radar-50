"""Read latest published state without waiting for a Render redeploy.
A download error may retain the last verified snapshot, never create a fake zero.
"""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://raw.githubusercontent.com/beat3610-coder/stock-radar-50/main/data/"
_MEMORY = {}
TTL = 90

def _timestamp(d, field):
    try:
        value = datetime.fromisoformat(str(d.get(field)).replace("Z","+00:00"))
        if value.tzinfo is None:
            return None
        return value.astimezone(timezone.utc)
    except (ValueError, TypeError, AttributeError):
        return None

def _valid(d, name):
    if not isinstance(d,dict):
        return False
    if name == "live-candidates-latest.json":
        return bool(_timestamp(d,"generated_at_kst") and isinstance(d.get("cohorts"),dict)
                    and d["cohorts"] and isinstance(d.get("price_sources"),dict))
    return bool(_timestamp(d,"updated_at_kst") and isinstance(d.get("signals"),list))

def _local(path):
    try: return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError,ValueError): return None

def _fetch(name):
    import requests
    try:
        r=requests.get(BASE+name,params={"refresh":int(time.time())//TTL},timeout=(4,8),
                       headers={"Cache-Control":"no-cache"})
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError):
        # Independent GitHub content endpoint for transient raw-file CDN failures.
        r=requests.get("https://api.github.com/repos/beat3610-coder/stock-radar-50/contents/data/"+name,
                       params={"ref":"main"},timeout=(4,8),
                       headers={"Accept":"application/vnd.github.raw+json","Cache-Control":"no-cache"})
        r.raise_for_status()
        return r.json()

def load_latest(path, *, enabled=None, fetch=None):
    path=Path(path);name=path.name
    local=_local(path)
    is_prod=bool(os.environ.get("RENDER")) if enabled is None else enabled
    if not is_prod or name not in ("live-candidates-latest.json","live-signal-ledger.json") or path.resolve().parent != (Path(__file__).resolve().parent / "data"):
        return local
    field="generated_at_kst" if name.startswith("live-candidates") else "updated_at_kst"
    now=time.monotonic()
    prior=_MEMORY.get(name)
    if prior and now - prior[0] < TTL:
        remote,err=prior[1:]
    else:
        try:
            remote=(fetch or _fetch)(name)
            if not _valid(remote,name):
                raise ValueError("published data schema/date invalid")
            if prior and _valid(prior[1],name) and _timestamp(remote,field)<_timestamp(prior[1],field):
                raise ValueError("published snapshot older than previously verified")
            err=None
        except Exception:
            remote=prior[1] if prior else None
            err="최신 원본 조회 실패 — 마지막 확인 자료 표시"
        _MEMORY[name]=(now,remote,err)
    candidates=[(d,k) for d,k in ((local,"배포 파일"),(remote,"최신 원본")) if _valid(d,name)]
    if not candidates:
        return None
    data,origin=max(candidates,key=lambda item:(_timestamp(item[0],field),item[1]=="최신 원본"))
    return {**data,"_refresh_source":origin,"_refresh_warning":err}
