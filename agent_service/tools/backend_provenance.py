"""Read-only backend provenance collector for an Ollama host behind an LLM gateway.

Answers, for one explicitly named SSH target and one exact model tag: which Ollama
version and model metadata the host reports, which systemd units and containers
look related, and which cache/concurrency settings are declared or present in
process environments. Every field carries a status (verified | absent |
inaccessible | unknown) with a source and a reason.

Result contract for cache settings (`cache_settings`):
  * `keys.<KEY>.observations` keeps one record per source and per instance;
    values are never merged across sources or instances.
  * summaries are `verified` only for a single instance whose sources were all
    inspected and agree; conflicts, several instances or any inaccessible,
    skipped or unexamined source give `unknown`; `absent` only when every listed
    source was inspected and lacked the key.
  * `coverage` lists every discovered source and every limit/policy skip.
  * `effective_runtime` is always `unknown`; which inspected instance serves the
    model endpoint, and whether the host serves the gateway, are not established.

Safety: importing this module performs no SSH, subprocess or network operation.
`prepare` is offline and writes a plan once. `run` makes at most one SSH
connection, only with an explicit target and a reviewed plan whose hash matches,
and refuses if any prior attempt exists. On the remote host every command, URL
and file read is allowlisted, and only allowlisted fields leave the host.
"""
from __future__ import annotations

import argparse
import ast
import datetime
import hashlib
import json
import re
import subprocess
from pathlib import Path

ALIAS_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")
MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,120}(:[A-Za-z0-9._-]{1,64})?")
OVERALL_TIMEOUT_S = 120
LOCAL_STDOUT_CAP = 524288
MARKER = "BACKEND_V2_JSON "
STATUSES = {"verified", "absent", "inaccessible", "unknown"}
CACHE_KEYS = ["OLLAMA_NUM_PARALLEL", "OLLAMA_MAX_LOADED_MODELS", "OLLAMA_FLASH_ATTENTION", "OLLAMA_KV_CACHE_TYPE",
              "OLLAMA_CONTEXT_LENGTH", "OLLAMA_KEEP_ALIVE", "OLLAMA_SCHED_SPREAD"]
TOP_KEYS = {"schema", "observed_at", "host", "ollama", "services", "containers", "bifrost_image_provenance",
            "cache_settings", "gateway_route_link", "route_topology", "historical_state",
            "seed_forwarding", "gateway_backend_verified", "calls", "elapsed_s"}
PLAN_NAME, ATTEMPT_NAME, INSPECTION_NAME, REPORT_NAME = "plan.json", "attempt.json", "inspection.json", "REPORT.md"

REMOTE_TEMPLATE = r'''
import datetime, hashlib, json, re, shlex, shutil, socket, subprocess, time, urllib.error, urllib.request

TARGET = __TARGET_MODEL__
BASE = "http://127.0.0.1:11434"
HTTP_ALLOW = [("GET", "/api/version", None), ("GET", "/api/tags", None),
              ("POST", "/api/show", {"model": TARGET})]
KEYS = ["OLLAMA_NUM_PARALLEL", "OLLAMA_MAX_LOADED_MODELS", "OLLAMA_FLASH_ATTENTION",
        "OLLAMA_KV_CACHE_TYPE", "OLLAMA_CONTEXT_LENGTH", "OLLAMA_KEEP_ALIVE", "OLLAMA_SCHED_SPREAD"]
CMD_TIMEOUT, HTTP_TIMEOUT, DEADLINE_S = 5, 10, 90
CMD_CAP, HTTP_CAP, MAX_CONTAINERS, MAX_ENV_FILES, MAX_PROC_SOURCES = 65536, 1048576, 4, 2, 4
SAFE_ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin", "LC_ALL": "C",
            "SYSTEMD_PAGER": "", "SYSTEMD_COLORS": "0", "DOCKER_CLI_HINTS": "false"}
PROPS_OLLAMA = ("LoadState,ActiveState,SubState,MainPID,User,ExecMainStartTimestamp,"
                "FragmentPath,DropInPaths,EnvironmentFiles,Environment")
PROPS_OTHER = "LoadState,ActiveState,SubState,MainPID,User,ExecMainStartTimestamp,FragmentPath"
PS_FORMAT = "{{.ID}}\t{{.Image}}\t{{.Names}}"
INSPECT_OLLAMA = "{{json .Image}}\t{{json .Config.Image}}\t{{json .State.StartedAt}}\t{{json .State.Pid}}\t{{json .Config.Env}}"
INSPECT_OTHER = "{{json .Image}}\t{{json .Config.Image}}\t{{json .State.StartedAt}}"
IMAGE_FORMAT = "{{json .Id}}\t{{json .RepoDigests}}\t{{json .RepoTags}}"
HEX64 = re.compile(r"[0-9a-f]{64}")
IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
PROC_ENV = re.compile(r"/proc/[1-9][0-9]{0,9}/environ")
ETC_FILE = re.compile(r"/etc/[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+){0,4}")

def allowed_argv(argv):
    if argv in (["systemctl", "show", "ollama.service", "--no-pager", "--property=" + PROPS_OLLAMA],
                ["systemctl", "show", "bifrost.service", "--no-pager", "--property=" + PROPS_OTHER],
                ["docker", "ps", "--no-trunc", "--format", PS_FORMAT]):
        return True
    if (len(argv) == 7 and argv[:5] == ["docker", "inspect", "--type", "container", "--format"]
            and argv[5] in (INSPECT_OLLAMA, INSPECT_OTHER) and HEX64.fullmatch(argv[6])):
        return True
    return (len(argv) == 6 and argv[:5] == ["docker", "image", "inspect", "--format", IMAGE_FORMAT]
            and bool(IMAGE_ID.fullmatch(argv[5])))

def allowed_http(method, path, body):
    return (method, path, body) in HTTP_ALLOW

def allowed_read(path):
    return bool(PROC_ENV.fullmatch(path) or (ETC_FILE.fullmatch(path) and ".." not in path))

def F(status, value=None, source="", reason=""):
    assert status in ("verified", "absent", "inaccessible", "unknown")
    return {"status": status, "value": value, "source": source, "reason": reason}

def clean(v, depth=0):
    if depth > 7:
        return "<depth-limit>"
    if isinstance(v, dict):
        return {str(k)[:64]: clean(x, depth + 1) for k, x in list(v.items())[:48]}
    if isinstance(v, (list, tuple)):
        return [clean(x, depth + 1) for x in list(v)[:32]]
    if isinstance(v, str):
        return v[:300]
    if v is None or isinstance(v, (bool, int, float)):
        return v
    return str(type(v).__name__)

def sha_len(v):
    if not isinstance(v, str):
        return None
    return {"sha256": hashlib.sha256(v.encode("utf-8")).hexdigest(), "chars": len(v)}

def env_pairs(items):
    out = {}
    for item in items:
        if "=" in item:
            k, v = item.split("=", 1)
            k = k.strip()
            if k.startswith("export "):
                k = k[7:].strip()
            if k in KEYS:
                out[k] = v.strip().strip("\"'")[:64]
    return out

class RealIO:
    def __init__(self):
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    def now(self):
        return datetime.datetime.now(datetime.timezone.utc).isoformat()
    def monotonic(self):
        return time.monotonic()
    def hostname(self):
        return socket.gethostname()
    def run(self, argv):
        exe = shutil.which(argv[0], path=SAFE_ENV["PATH"])
        if not exe:
            return "missing", None
        try:
            p = subprocess.run([exe] + argv[1:], stdin=subprocess.DEVNULL, capture_output=True,
                               timeout=CMD_TIMEOUT, env=SAFE_ENV)
        except subprocess.TimeoutExpired:
            return "timeout", None
        except OSError:
            return "oserror", None
        if p.returncode != 0:
            err = p.stderr[:2048].decode("utf-8", "replace").lower()  # classified, never transmitted
            return ("permission_denied" if "permission denied" in err else "exit_%d" % p.returncode), None
        if len(p.stdout) > CMD_CAP:
            return "too_large", None
        return "ok", p.stdout
    def http(self, method, path, body):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(BASE + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with self.opener.open(req, timeout=HTTP_TIMEOUT) as r:
                raw = r.read(HTTP_CAP + 1)
                code = r.getcode()
        except urllib.error.HTTPError as e:
            return "http_%d" % e.code, None
        except Exception as e:
            return "unreachable_" + type(e).__name__, None
        if len(raw) > HTTP_CAP:
            return "too_large", None
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception:
            return "invalid_json", None
        return ("ok" if code == 200 and isinstance(obj, dict) else "unexpected_shape"), obj
    def read(self, path):
        try:
            with open(path, "rb") as fh:
                raw = fh.read(CMD_CAP + 1)
        except PermissionError:
            return "permission_denied", None
        except FileNotFoundError:
            return "missing", None
        except OSError:
            return "oserror", None
        return ("too_large", None) if len(raw) > CMD_CAP else ("ok", raw)

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a):
        return None

def collect(io):
    start = io.monotonic()
    calls = []
    def remaining():
        return DEADLINE_S - (io.monotonic() - start)
    def run(argv):
        if not allowed_argv(argv):
            raise PermissionError("argv not allowlisted")
        if remaining() < CMD_TIMEOUT:
            calls.append({"kind": "cmd", "argv0": argv[0], "result": "skipped_deadline"})
            return "deadline", None
        cls, out = io.run(argv)
        calls.append({"kind": "cmd", "argv": argv[:3], "result": cls})
        return cls, out
    def http(method, path, body):
        if not allowed_http(method, path, body):
            raise PermissionError("url not allowlisted")
        if remaining() < HTTP_TIMEOUT:
            calls.append({"kind": "http", "path": path, "result": "skipped_deadline"})
            return "deadline", None
        cls, obj = io.http(method, path, body)
        calls.append({"kind": "http", "method": method, "path": path, "result": cls})
        return cls, obj
    def read(path):
        if not allowed_read(path):
            raise PermissionError("path not allowlisted")
        cls, raw = io.read(path)
        calls.append({"kind": "read", "path": re.sub(r"/proc/[0-9]+/", "/proc/<pid>/", path), "result": cls})
        return cls, raw
    def bad(cls):  # status for a failed call
        if cls in ("permission_denied",):
            return "inaccessible"
        return "absent" if cls == "missing" else ("inaccessible" if cls.startswith(("unreachable", "http_", "timeout")) else "unknown")

    out = {"schema": "backend-v2/1", "observed_at": io.now(),
           "host": F("verified", io.hostname(), "socket.gethostname()", "hostname of the SSH target; not proof that it serves the gateway")}

    # 1. Ollama identity (loopback metadata only)
    ollama = {}
    cls, o = http("GET", "/api/version", None)
    if cls == "ok" and isinstance(o.get("version"), str):
        ollama["version"] = F("verified", o["version"][:64], "GET 127.0.0.1:11434/api/version", "current server version; says nothing about any earlier period")
    else:
        ollama["version"] = F("inaccessible" if cls != "ok" else "unknown", None, "GET /api/version", "call result " + cls)
    cls, o = http("GET", "/api/tags", None)
    if cls == "ok":
        hits = [m for m in o.get("models", []) if isinstance(m, dict) and m.get("name") == TARGET]
        ollama["tag"] = (F("verified", {k: hits[0].get(k) for k in ("digest", "size", "modified_at")}, "GET /api/tags",
                           "manifest digest is a declared identifier, not a fresh hash of weight bytes")
                         if hits else F("absent", None, "GET /api/tags", "exact tag not listed on this Ollama"))
    else:
        ollama["tag"] = F(bad(cls), None, "GET /api/tags", "call result " + cls)
    cls, o = http("POST", "/api/show", {"model": TARGET})
    src = "POST /api/show (exact tag)"
    if cls == "ok":
        caps = o.get("capabilities")
        ollama["capabilities"] = (F("verified", [str(c)[:32] for c in caps][:16], src, "")
                                  if isinstance(caps, list) else F("absent", None, src, "no capabilities field; not proof of missing capability"))
        th = o.get("thinking")
        if isinstance(th, dict):
            vals = th.get("values")
            vals = [x for x in vals if isinstance(x, (str, int, float, bool))][:8] if isinstance(vals, list) else None
            dflt = th.get("default") if isinstance(th.get("default"), (str, int, float, bool)) else None
            ollama["thinking"] = F("verified", {"values": vals, "default": dflt}, src, "only documented values/default kept")
        else:
            ollama["thinking"] = F("absent", None, src, "no separate thinking object; see capabilities; not proof of missing capability")
        d = o.get("details") if isinstance(o.get("details"), dict) else {}
        ollama["details"] = F("verified", {k: d.get(k) for k in ("format", "family", "families", "parameter_size", "quantization_level")}, src, "")
        mi = o.get("model_info") if isinstance(o.get("model_info"), dict) else {}
        arch = mi.get("general.architecture")
        keep = ("general.architecture", "general.file_type", "general.quantization_version",
                "general.parameter_count", "%s.context_length" % arch)
        ollama["model_info"] = F("verified", {k: mi.get(k) for k in keep if k in mi}, src, "selected keys only")
        ollama["text_hashes"] = F("verified", {k: sha_len(o.get(k)) for k in ("template", "system", "parameters", "modelfile")},
                                  src, "sha256 and length only; raw text never transmitted")
        mf = o.get("modelfile") if isinstance(o.get("modelfile"), str) else ""
        froms = re.findall(r"(?m)^FROM\s+\S*sha256[-:]([0-9a-f]{64})\s*$", mf)
        ollama["declared_from_blob"] = (F("verified", froms[:2], src, "declared blob name in Modelfile FROM; not a fresh byte hash")
                                        if froms else F("absent", None, src, "no sha256 blob in FROM line"))
    else:
        status = "absent" if cls == "http_404" else bad(cls)
        for k in ("capabilities", "thinking", "details", "model_info", "text_hashes", "declared_from_blob"):
            ollama[k] = F(status, None, src, "call result " + cls + ("; exact tag not found" if cls == "http_404" else ""))
    out["ollama"] = ollama

    # 2. Service identity (systemd) and 3. containers (docker)
    # Every Ollama configuration/process source is kept as its own record (layer, instance, id,
    # status, allowlisted values). Nothing is merged; limits and failures become coverage entries.
    services, sources, skipped, proc_sources = {}, [], [], []
    def add(layer, instance, sid, status, values, reason):
        sources.append({"layer": layer, "instance": instance, "id": sid, "status": status,
                        "values": values, "reason": reason})
    def skip(layer, instance, sid, reason):
        skipped.append({"layer": layer, "instance": instance, "id": sid, "reason": reason})
    def props(raw):
        res = {}
        for line in raw.decode("utf-8", "replace").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                res.setdefault(k, []).append(v)
        return res
    for unit, plist in (("ollama.service", PROPS_OLLAMA), ("bifrost.service", PROPS_OTHER)):
        inst = "systemd:" + unit
        cls, raw = run(["systemctl", "show", unit, "--no-pager", "--property=" + plist])
        if cls != "ok":
            services[unit] = F(bad(cls), None, "systemctl show " + unit,
                               "command result " + cls + ("; systemctl not available, unit not checked" if cls == "missing" else ""))
            if unit == "ollama.service" and cls != "missing":
                for layer in ("configured", "process_environment"):
                    add(layer, inst, inst + "/show", bad(cls), {}, "systemctl show result " + cls)
            continue
        p = props(raw)
        if (p.get("LoadState") or [""])[0] == "not-found":
            services[unit] = F("absent", None, "systemctl show " + unit,
                               "unit %s not found; only this fixed unit name was checked, so the software may "
                               "still run under another unit name or outside systemd" % unit)
            continue
        services[unit] = F("verified", {k: (p.get(k) or [""])[0][:200] for k in
                                        ("LoadState", "ActiveState", "SubState", "MainPID", "User",
                                         "ExecMainStartTimestamp", "FragmentPath", "DropInPaths")},
                           "systemctl show " + unit,
                           "current state only; start time does not establish any earlier state; "
                           "association with the 127.0.0.1:11434 endpoint not established")
        if unit == "ollama.service":
            env_items = []
            for v in p.get("Environment", []):
                try:
                    env_items += shlex.split(v)
                except ValueError:
                    pass
            add("configured", inst, inst + "/Environment", "verified", env_pairs(env_items),
                "unit Environment= including drop-ins, as reported by systemctl show")
            paths = []
            for v in p.get("EnvironmentFiles", []):
                paths += re.findall(r"(/\S+) \(ignore_errors=(?:yes|no)\)", v)
            for n, path in enumerate(paths):
                sid = inst + "/EnvironmentFile:" + path[:120]
                if n >= MAX_ENV_FILES:
                    skip("configured", inst, sid, "EnvironmentFiles limit (%d) reached; not read" % MAX_ENV_FILES)
                elif not allowed_read(path):
                    add("configured", inst, sid, "unknown", {}, "outside /etc; not read by policy")
                else:
                    rcls, rraw = read(path)
                    if rcls == "ok":
                        add("configured", inst, sid, "verified", env_pairs(rraw.decode("utf-8", "replace").splitlines()),
                            "referenced EnvironmentFile; precedence against Environment= not resolved")
                    elif rcls == "missing":
                        add("configured", inst, sid, "absent", {}, "referenced file does not exist")
                    else:
                        add("configured", inst, sid, bad(rcls), {}, "read result " + rcls)
            pid = (p.get("MainPID") or ["0"])[0]
            if pid.isdigit() and int(pid) > 0:
                proc_sources.append((inst, inst + "/MainPID-environ", "/proc/%s/environ" % pid))
            else:
                add("process_environment", inst, inst + "/MainPID-environ", "unknown", {}, "no running MainPID reported")
    out["services"] = services

    containers, bifrost_images, over_limit = [], [], {"ollama": 0, "bifrost": 0}
    cls, raw = run(["docker", "ps", "--no-trunc", "--format", PS_FORMAT])
    if cls != "ok":
        out["containers"] = F(bad(cls), None, "docker ps",
                              "command result " + cls + ("; docker CLI not available" if cls == "missing" else ""))
        if cls != "missing":
            for layer in ("configured", "process_environment"):
                add(layer, "docker", "docker/ps", bad(cls), {}, "containers could not be listed: " + cls)
    else:
        unrelated, counts = 0, {"ollama": 0, "bifrost": 0}
        for line in raw.decode("utf-8", "replace").splitlines():
            parts = line.split("\t")
            if len(parts) != 3 or not HEX64.fullmatch(parts[0]):
                continue
            cid, image, names = parts
            lowered = (image + " " + names).lower()
            role = "ollama" if "ollama" in lowered else ("bifrost" if "bifrost" in lowered else None)
            if role is None:
                unrelated += 1
                continue
            inst = "container:" + cid[:12]
            if counts[role] >= MAX_CONTAINERS:
                over_limit[role] += 1
                if role == "ollama":
                    for layer in ("configured", "process_environment"):
                        skip(layer, inst, inst + ("/Config.Env" if layer == "configured" else "/pid-environ"),
                             "matched-container limit (%d) reached; not inspected" % MAX_CONTAINERS)
                continue
            counts[role] += 1
            entry = {"role": role, "instance": inst, "container_id": cid, "names": names[:120], "image_ref": image[:200]}
            icls, iraw = run(["docker", "inspect", "--type", "container", "--format",
                              INSPECT_OLLAMA if role == "ollama" else INSPECT_OTHER, cid])
            fields = []
            if icls == "ok":
                try:
                    fields = [json.loads(x) for x in iraw.decode("utf-8", "replace").strip().split("\t")]
                except ValueError:
                    fields = []
            else:
                entry["inspect"] = icls
            if len(fields) >= 3:
                entry.update(image_id=fields[0], config_image=fields[1], started_at=fields[2])
                if isinstance(fields[0], str) and IMAGE_ID.fullmatch(fields[0]):
                    gcls, graw = run(["docker", "image", "inspect", "--format", IMAGE_FORMAT, fields[0]])
                    if gcls == "ok":
                        try:
                            g = [json.loads(x) for x in graw.decode("utf-8", "replace").strip().split("\t")]
                            entry.update(repo_digests=g[1], repo_tags=g[2])
                        except (ValueError, IndexError):
                            entry["image_inspect"] = "unparseable"
                    else:
                        entry["image_inspect"] = gcls
                if role == "bifrost":
                    bifrost_images.append(entry)
            if role == "ollama":
                if len(fields) == 5:
                    env_list = fields[4] if isinstance(fields[4], list) else []
                    add("configured", inst, inst + "/Config.Env", "verified", env_pairs(env_list),
                        "declared container environment (image + run); not proof of effective use")
                    if isinstance(fields[3], int) and fields[3] > 0:
                        proc_sources.append((inst, inst + "/pid-environ", "/proc/%d/environ" % fields[3]))
                    else:
                        add("process_environment", inst, inst + "/pid-environ", "unknown", {}, "container has no running pid")
                else:
                    why = ("inspect result " + icls) if icls != "ok" else "unparseable inspect output"
                    st = bad(icls) if icls != "ok" else "unknown"
                    add("configured", inst, inst + "/Config.Env", st, {}, why)
                    add("process_environment", inst, inst + "/pid-environ", st, {}, why)
            containers.append(entry)
        out["containers"] = F("verified", {"matched": containers, "unrelated_filtered": unrelated,
                                           "over_limit_not_inspected": over_limit},
                              "docker ps / inspect",
                              "only name/image-matched ollama/bifrost containers (limit %d per role); image tags/digests are "
                              "declared image provenance, not verified binary versions; association with the "
                              "127.0.0.1:11434 endpoint not established" % MAX_CONTAINERS)

    if bifrost_images:
        out["bifrost_image_provenance"] = F("verified", [{k: e.get(k) for k in ("instance", "image_ref", "repo_tags", "repo_digests")}
                                                         for e in bifrost_images], "docker image metadata",
                                            "declared image tag/digest only; not an independently verified Bifrost binary version")
    elif services.get("bifrost.service", {}).get("status") == "verified":
        out["bifrost_image_provenance"] = F("unknown", None, "systemd bifrost.service",
                                            "service-only installation; version unknown; no executable probed by policy")
    else:
        out["bifrost_image_provenance"] = F("unknown", None, "systemd/docker",
                                            "no bifrost.service unit or name-matched container seen; Bifrost may run elsewhere or under another name")

    # 4. Cache/concurrency settings: per-source observations, explicit coverage, conservative summaries
    for n, (inst, sid, path) in enumerate(proc_sources):
        if n >= MAX_PROC_SOURCES:
            skip("process_environment", inst, sid, "process-environment limit (%d) reached; not read" % MAX_PROC_SOURCES)
            continue
        rcls, rraw = read(path)
        if rcls == "ok":
            add("process_environment", inst, sid, "verified", env_pairs(rraw.decode("utf-8", "replace").split("\x00")),
                "environment the running process was started with")
        elif rcls == "missing":
            add("process_environment", inst, sid, "unknown", {}, "process no longer present when read")
        else:
            add("process_environment", inst, sid, bad(rcls), {}, "read result " + rcls)

    def observations(key, layer):
        obs = []
        for s in sources:
            if s["layer"] != layer:
                continue
            if s["status"] == "verified":
                st, val = ("verified", s["values"][key]) if key in s["values"] else ("absent", None)
                reason = s["reason"] if key in s["values"] else "source read; key not set"
            else:
                st, val, reason = s["status"], None, s["reason"]
            obs.append({**F(st, val, s["id"], reason), "layer": layer, "instance": s["instance"]})
        for s in skipped:
            if s["layer"] == layer:
                obs.append({**F("unknown", None, s["id"], s["reason"]), "layer": layer, "instance": s["instance"]})
        return obs

    def summarize(obs, layer):
        if not obs:
            return F("unknown", None, "", "no %s source discovered (fixed unit names and name-matched containers only)" % layer)
        values = sorted({o["value"] for o in obs if o["status"] == "verified"})
        gaps = [o["source"] for o in obs if o["status"] in ("inaccessible", "unknown")]
        inspected = [o for o in obs if o["status"] in ("verified", "absent")]
        instances = sorted({o["instance"] for o in inspected})
        if len(values) > 1:
            return F("unknown", None, "", "conflicting values %s across sources; see observations" % values)
        if len(instances) > 1:
            return F("unknown", None, "", "%d instances inspected; per-instance values in observations; "
                                          "serving instance not established" % len(instances))
        if gaps:
            if not inspected and all(o["status"] == "inaccessible" for o in obs):
                return F("inaccessible", None, "; ".join(gaps), "no source for this layer was readable")
            return F("unknown", None, "; ".join(gaps), "coverage incomplete (inaccessible, skipped or unexamined sources)"
                     + ("; value %s seen elsewhere" % values[0] if values else "; key not set in readable sources"))
        if values:
            return F("verified", values[0], "; ".join(o["source"] for o in obs if o["status"] == "verified"),
                     "single instance, all its sources inspected; precedence between sources not resolved"
                     if layer == "configured" else "single process, environment read")
        return F("absent", None, "; ".join(o["source"] for o in inspected),
                 "unset in every listed source (all inspected); says nothing about uninspected instances "
                 "or which instance serves the endpoint")

    keys = {}
    for key in KEYS:
        conf_obs, proc_obs = observations(key, "configured"), observations(key, "process_environment")
        keys[key] = {"observations": conf_obs + proc_obs,
                     "configured_summary": summarize(conf_obs, "configured"),
                     "process_environment_summary": summarize(proc_obs, "process_environment"),
                     "effective_runtime": F("unknown", None, "", "no read-only endpoint reports effective scheduler/cache "
                                            "values; unset defaults are version- and hardware-dependent")}
    gap_ids = [s["id"] for s in sources if s["status"] in ("inaccessible", "unknown")] + [s["id"] for s in skipped]
    out["cache_settings"] = {
        "coverage": {
            "sources": [{**F(s["status"], None, s["id"], s["reason"]), "layer": s["layer"], "instance": s["instance"]}
                        for s in sources],
            "skipped": [{**F("unknown", None, s["id"], s["reason"]), "layer": s["layer"], "instance": s["instance"]}
                        for s in skipped],
            "complete": F("verified" if not gap_ids else "unknown", not gap_ids, "collector",
                          "every discovered source was read" if not gap_ids else
                          "incomplete: %d source(s) inaccessible, unexamined or skipped" % len(gap_ids)),
            "scope": "sources discovered via fixed units ollama.service/bifrost.service and name-matched containers only",
            "limits": {"env_files": MAX_ENV_FILES, "containers_per_role": MAX_CONTAINERS, "process_sources": MAX_PROC_SOURCES},
            "endpoint_association": F("unknown", None, "", "which inspected instance serves 127.0.0.1:11434 is not established")},
        "keys": keys}

    # 5-6. Route linkage, topology, history, seed forwarding
    out["gateway_route_link"] = F("unknown", False, "", "no authoritative non-secret routing source identified; tag presence, hostname and Bifrost presence are insufficient")
    out["route_topology"] = F("unknown", None, "", "instance count behind provider key 'ollama' not observable from the candidate host")
    out["historical_state"] = F("unknown", None, "", "current versions, file times and uptime cannot establish the state during any earlier period")
    out["seed_forwarding"] = F("unknown", None, "", "requires the deployed Bifrost provider mapping; not inferable from outputs")
    out["gateway_backend_verified"] = False
    out["calls"] = calls
    out["elapsed_s"] = round(io.monotonic() - start, 3)
    return clean(out)

if __name__ == "__main__":
    print("BACKEND_V2_JSON " + json.dumps(collect(RealIO()), sort_keys=True))
'''


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def render_remote(model: str) -> str:
    if not isinstance(model, str) or not MODEL_RE.fullmatch(model):
        raise ValueError("model tag must match %s" % MODEL_RE.pattern)
    return REMOTE_TEMPLATE.replace("__TARGET_MODEL__", json.dumps(model))


def ssh_argv(target: str) -> list[str]:
    if not isinstance(target, str) or not ALIAS_RE.fullmatch(target):
        raise ValueError("target must be an SSH alias matching %s" % ALIAS_RE.pattern)
    return ["ssh", "-T",
            "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "ConnectionAttempts=1", "-o", "ConnectTimeout=10",
            "-o", "UpdateHostKeys=no", "-o", "ForwardAgent=no", "-o", "ForwardX11=no",
            "-o", "ClearAllForwardings=yes", "-o", "ControlMaster=no", "-o", "ControlPath=none",
            "-o", "PermitLocalCommand=no", "-o", "RequestTTY=no", "-o", "LogLevel=ERROR",
            "--", target, "python3", "-I", "-B", "-"]


def remote_namespace(model: str) -> dict:
    """Load the remote program's functions without running it (no I/O happens at load)."""
    ns = {"__name__": "backend_provenance_remote"}
    exec(compile(render_remote(model), "<remote>", "exec"), ns)
    return ns


def static_checks(model: str, target: str) -> dict:
    remote = render_remote(model)
    tree = ast.parse(remote)
    imports = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    lowered = remote.lower()
    argv = ssh_argv(target)
    return {
        "remote_stdlib_imports_only": imports <= {"datetime", "hashlib", "json", "re", "shlex", "shutil", "socket",
                                                  "subprocess", "time", "urllib.error", "urllib.request"},
        "remote_no_shell_true": "shell=true" not in lowered.replace(" ", ""),
        "remote_no_sudo_or_privilege": not any(w in lowered for w in ("sudo", "pkexec", "setuid", "chmod", "chown")),
        "remote_no_inference_or_mutation_paths": not any(p in remote for p in (
            "/api/chat", "/api/generate", "/api/embed", "/api/pull", "/api/create", "/api/push",
            "/api/delete", "/api/copy", "/v1/")),
        "remote_single_loopback_base": remote.count("http://") == 1 and 'BASE = "http://127.0.0.1:11434"' in remote,
        "ssh_required_options": all(o in argv for o in (
            "BatchMode=yes", "StrictHostKeyChecking=yes", "ConnectionAttempts=1", "ConnectTimeout=10",
            "UpdateHostKeys=no", "ForwardAgent=no", "ControlMaster=no", "ControlPath=none", "ClearAllForwardings=yes")),
        "ssh_isolated_python": argv[-5:] == [target, "python3", "-I", "-B", "-"],
        "overall_timeout_le_120": OVERALL_TIMEOUT_S <= 120,
    }


def every_field_has_status(node) -> bool:
    if isinstance(node, list):
        return all(every_field_has_status(v) for v in node)
    if isinstance(node, dict):
        if "status" in node and "reason" in node:
            return node["status"] in STATUSES and {"value", "source"} <= set(node)
        return all(every_field_has_status(v) for k, v in node.items() if k != "calls")
    return True


def validate_remote(obj):
    """Return obj if it matches the transmitted schema, else None."""
    if not isinstance(obj, dict) or set(obj) != TOP_KEYS or obj.get("gateway_backend_verified") is not False:
        return None
    cs = obj.get("cache_settings")
    if not (isinstance(cs, dict) and set(cs) == {"coverage", "keys"} and isinstance(cs["keys"], dict)
            and set(cs["keys"]) == set(CACHE_KEYS)
            and all(isinstance(v, dict) and set(v) == {"observations", "configured_summary", "process_environment_summary",
                                                        "effective_runtime"} and isinstance(v["observations"], list)
                    and v["effective_runtime"].get("status") == "unknown" for v in cs["keys"].values())
            and {"sources", "skipped", "complete", "scope", "limits", "endpoint_association"} <= set(cs["coverage"])):
        return None
    if not every_field_has_status({k: v for k, v in obj.items() if k != "calls"}):
        return None
    return obj


def build_plan(target: str, model: str) -> str:
    ns = remote_namespace(model)
    plan = {
        "status": "prepared_for_review",
        "target": target, "model": model,
        "collector_sha256": sha(Path(__file__).read_bytes()),
        "remote_script_sha256": sha(render_remote(model).encode()),
        "ssh": {"argv": ssh_argv(target), "shell": False, "max_connections": 1, "retries": 0,
                "overall_timeout_s": OVERALL_TIMEOUT_S, "stderr": "classified in memory; never stored"},
        "remote_limits": {"command_timeout_s": ns["CMD_TIMEOUT"], "http_timeout_s": ns["HTTP_TIMEOUT"],
                          "remote_deadline_s": ns["DEADLINE_S"], "command_output_cap_bytes": ns["CMD_CAP"],
                          "http_response_cap_bytes": ns["HTTP_CAP"], "max_containers_per_role": ns["MAX_CONTAINERS"],
                          "max_environment_files": ns["MAX_ENV_FILES"], "max_process_sources": ns["MAX_PROC_SOURCES"],
                          "command_env": ns["SAFE_ENV"], "local_stdout_cap_bytes": LOCAL_STDOUT_CAP},
        "http_allowlist": [{"method": m, "url": ns["BASE"] + p, "body": b} for m, p, b in ns["HTTP_ALLOW"]],
        "command_allowlist": [
            ["systemctl", "show", "ollama.service", "--no-pager", "--property=" + ns["PROPS_OLLAMA"]],
            ["systemctl", "show", "bifrost.service", "--no-pager", "--property=" + ns["PROPS_OTHER"]],
            ["docker", "ps", "--no-trunc", "--format", ns["PS_FORMAT"]],
            ["docker", "inspect", "--type", "container", "--format", ns["INSPECT_OLLAMA"], "<64-hex matched ollama container id>"],
            ["docker", "inspect", "--type", "container", "--format", ns["INSPECT_OTHER"], "<64-hex matched bifrost container id>"],
            ["docker", "image", "inspect", "--format", ns["IMAGE_FORMAT"], "<sha256:64-hex image id>"]],
        "file_read_allowlist": ["/proc/<pid>/environ of identified Ollama processes (7 keys leave the host)",
                                "EnvironmentFiles of ollama.service under /etc only (7 keys leave the host)"],
        "cache_setting_keys": ns["KEYS"],
        "status_values": sorted(STATUSES),
        "transmitted_fields": sorted(TOP_KEYS),
        "gateway_backend_verified": "always false; no authoritative routing source is collected",
    }
    return json.dumps(plan, indent=2, sort_keys=True) + "\n"


def prepare(out_dir: Path, target: str, model: str) -> str:
    """Offline: write plan.json into a new directory and return its sha256."""
    out_dir.mkdir(parents=True, exist_ok=False)
    text = build_plan(target, model)
    with open(out_dir / PLAN_NAME, "x") as fh:
        fh.write(text)
    return sha(text.encode())


def run(plan_path: Path, plan_sha256: str, ssh=None) -> str:
    """One SSH attempt for a reviewed, unchanged plan. Returns the transport class."""
    base = plan_path.parent
    if any((base / n).exists() for n in (ATTEMPT_NAME, INSPECTION_NAME, REPORT_NAME)):
        return "refused_prior_attempt"
    try:
        text = plan_path.read_text()
        plan = json.loads(text)
        expected = build_plan(plan["target"], plan["model"])
    except (OSError, ValueError, KeyError, TypeError):
        return "refused_plan"
    if text != expected or plan_sha256 != sha(text.encode()):
        return "refused_plan"
    if not all(static_checks(plan["model"], plan["target"]).values()):
        return "refused_checks"
    ssh = ssh or subprocess.run
    argv, remote = ssh_argv(plan["target"]), render_remote(plan["model"])
    attempt = {"started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "plan_sha256": plan_sha256,
               "collector_sha256": plan["collector_sha256"], "remote_script_sha256": plan["remote_script_sha256"]}
    with open(base / ATTEMPT_NAME, "x") as fh:
        json.dump(attempt, fh, indent=2, sort_keys=True)
    result, transport, code = None, "ok", None
    try:
        p = ssh(argv, input=remote.encode(), capture_output=True, timeout=OVERALL_TIMEOUT_S)
        code = p.returncode
        err = p.stderr[:4096].decode("utf-8", "replace").lower()  # classified only, never stored
        if code == 255:
            transport = ("host_key_refused" if "host key" in err else
                         "auth_unavailable" if "permission denied" in err else "ssh_error")
        elif code != 0:
            transport = "remote_python_unavailable" if code == 127 else "remote_nonzero_exit"
        elif len(p.stdout) > LOCAL_STDOUT_CAP:
            transport = "output_too_large"
        else:
            lines = [ln for ln in p.stdout.decode("utf-8", "replace").splitlines() if ln.startswith(MARKER)]
            result = validate_remote(json.loads(lines[-1][len(MARKER):])) if lines else None
            transport = "ok" if result else "unparseable_or_invalid_output"
    except subprocess.TimeoutExpired:
        transport = "timeout"
    except (ValueError, IndexError):
        transport = "unparseable_or_invalid_output"
    inspection = {"attempt": attempt, "transport": transport, "ssh_exit": code, "remote": result,
                  "gateway_backend_verified": False,
                  "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    with open(base / INSPECTION_NAME, "x") as fh:
        json.dump(inspection, fh, indent=2, sort_keys=True)
    with open(base / REPORT_NAME, "x") as fh:
        fh.write(render_report(inspection))
    return transport


def render_report(ins: dict) -> str:
    lines = ["# Backend provenance inspection", "",
             "Transport `%s`, ssh exit %s, started %s, finished %s." % (
                 ins["transport"], ins["ssh_exit"], ins["attempt"]["started_utc"], ins["finished_utc"]),
             "Plan %s; collector %s; remote %s." % (ins["attempt"]["plan_sha256"], ins["attempt"]["collector_sha256"],
                                                    ins["attempt"]["remote_script_sha256"]),
             "", "**Gateway backend verified: false.** Candidate host only.",
             "Cache settings: per-source observations are authoritative; summaries never resolve conflicts, "
             "multiple instances or incomplete coverage. Effective runtime values remain unknown.", "",
             "| Field | Status | Value | Source | Instance | Reason |", "|---|---|---|---|---|---|"]

    def cell(v):
        return str(v).replace("|", "\\|")

    def walk(prefix, node):
        if isinstance(node, list):
            for i, item in enumerate(node):
                walk("%s[%d]" % (prefix, i), item)
        elif isinstance(node, dict) and "status" in node and "reason" in node:
            lines.append("| %s | %s | `%s` | %s | %s | %s |" % (
                cell(prefix), node["status"], cell(json.dumps(node["value"])[:160]), cell(node["source"]),
                cell(node.get("instance", "")), cell(node["reason"])))
        elif isinstance(node, dict):
            for k, v in node.items():
                if k not in ("calls", "schema", "observed_at", "elapsed_s", "gateway_backend_verified"):
                    walk(prefix + "." + k if prefix else k, v)
    walk("", ins["remote"] or {})
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="offline: write a plan for review")
    p.add_argument("--target", required=True, help="SSH alias of the host to inspect (no default)")
    p.add_argument("--model", required=True, help="exact Ollama model tag")
    p.add_argument("--out", type=Path, required=True, help="new directory for plan and results")
    r = sub.add_parser("run", help="one SSH attempt for a reviewed plan")
    r.add_argument("--plan", type=Path, required=True)
    r.add_argument("--plan-sha256", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        print("plan_sha256 " + prepare(args.out, args.target, args.model))
        return 0
    transport = run(args.plan, args.plan_sha256)
    print("transport=" + transport)
    return 0 if transport == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
