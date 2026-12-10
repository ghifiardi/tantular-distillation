"""Offline tests for agent_service/tools/backend_provenance.py.

Synthetic data only. Every test runs with real process launches and socket
connections patched to fail, so any live SSH, subprocess or network use fails
the test. Run: python -m unittest discover -s agent_service/tests -p 'test_backend_provenance.py' -v
"""
import json
import socket
import subprocess
import tempfile
import unittest
import urllib.request  # noqa: F401  (pre-imported so the remote program's imports need no network setup)
from pathlib import Path

from agent_service.tools import backend_provenance as bp

MODEL = "example/model:1b"
TARGET = "candidate-host"
CANARIES = ["sk-test-CANARY-1", "ADMIN_PASSWORD=canary-2", "RAW-TEMPLATE-CANARY", "RAW-SYSTEM-PROMPT-CANARY",
            "UNRELATED_DB_PASSWORD", "LICENSE-TEXT-CANARY"]
CID_O, CID_B, CID_U = "a" * 64, "b" * 64, "c" * 64
IMG_O, IMG_B = "sha256:" + "1" * 64, "sha256:" + "2" * 64


class FakeIO:
    """Stands in for the remote host: answers allowlisted calls from dictionaries."""

    def __init__(self, ns, cmds=None, http=None, files=None):
        self.ns, self.cmds, self.http_map, self.files, self.t, self.seen = ns, cmds or {}, http or {}, files or {}, 0.0, []

    def now(self):
        return "2000-01-01T00:00:00+00:00"

    def monotonic(self):
        self.t += 0.01
        return self.t

    def hostname(self):
        return "synthetic-host"

    def run(self, argv):
        assert self.ns["allowed_argv"](argv)
        self.seen.append(("cmd", tuple(argv)))
        for key, value in self.cmds.items():
            if tuple(argv[:len(key)]) == key:
                return value
        return "missing", None

    def http(self, method, path, body):
        assert self.ns["allowed_http"](method, path, body)
        self.seen.append(("http", path))
        return self.http_map.get(path, ("unreachable_URLError", None))

    def read(self, path):
        assert self.ns["allowed_read"](path)
        self.seen.append(("read", path))
        return self.files.get(path, ("missing", None))


def show_obj():
    return {"capabilities": ["completion", "tools", "thinking"], "template": "RAW-TEMPLATE-CANARY {{ .Prompt }}",
            "system": "RAW-SYSTEM-PROMPT-CANARY", "parameters": "temperature 0.2", "license": "LICENSE-TEXT-CANARY",
            "modelfile": "FROM /models/blobs/sha256-" + "d" * 64 + "\nSYSTEM RAW-SYSTEM-PROMPT-CANARY",
            "details": {"format": "gguf", "family": "fam", "families": ["fam"], "parameter_size": "1B",
                        "quantization_level": "Q4_K_M"},
            "model_info": {"general.architecture": "fam", "general.file_type": 15, "fam.context_length": 4096,
                           "tokenizer.ggml.tokens": ["x"] * 5}}


HTTP_OK = {"/api/version": ("ok", {"version": "9.9.9"}),
           "/api/tags": ("ok", {"models": [{"name": MODEL, "digest": "e" * 64, "size": 1000, "modified_at": "2000-01-01"},
                                           {"name": "other:latest", "digest": "f" * 64}]})}


def unit_bytes(env_files=("/etc/default/ollama",), pid=4242):
    environment = ('Environment="OLLAMA_NUM_PARALLEL=4" "OLLAMA_HOST=0.0.0.0" "API_KEY=sk-test-CANARY-1" '
                   '"OLLAMA_KEEP_ALIVE=24h"\n')
    files = "".join("EnvironmentFiles=%s (ignore_errors=yes)\n" % f for f in env_files)
    return ("LoadState=loaded\nActiveState=active\nSubState=running\nMainPID=%d\nUser=svc\n"
            "ExecMainStartTimestamp=Sat 2000-01-01 00:00:00 UTC\nFragmentPath=/etc/systemd/system/ollama.service\n"
            "DropInPaths=\n" % pid + files + environment).encode()


def fixture_systemd(ns, envfile=b"export OLLAMA_FLASH_ATTENTION=1\nADMIN_PASSWORD=canary-2\n",
                    proc=b"OLLAMA_NUM_PARALLEL=4\x00OLLAMA_FLASH_ATTENTION=1\x00OLLAMA_KV_CACHE_TYPE=q8_0\x00"
                         b"API_KEY=sk-test-CANARY-1\x00",
                    env_files=("/etc/default/ollama",)):
    files = {"/proc/4242/environ": ("ok", proc)}
    for path in env_files:
        files[path] = ("ok", envfile)
    return FakeIO(ns, cmds={
        ("systemctl", "show", "ollama.service"): ("ok", unit_bytes(env_files)),
        ("systemctl", "show", "bifrost.service"): ("ok", b"LoadState=not-found\n"),
        ("docker", "ps"): ("missing", None)},
        http=dict(HTTP_OK, **{"/api/show": ("ok", show_obj())}), files=files)


def docker_cmds(ns, ollama):
    """ollama: list of (container_id, env_list, pid); one bifrost and one unrelated container are always present."""
    lines = ["%s\tollama/ollama:9.9.9\tollama-%d" % (cid, i) for i, (cid, _, _) in enumerate(ollama)]
    lines += ["%s\texample/bifrost:v0.0.1\tbifrost" % CID_B, "%s\tpostgres:16\tdb-UNRELATED_DB_PASSWORD" % CID_U]
    cmds = {("docker", "ps"): ("ok", ("\n".join(lines) + "\n").encode()),
            ("docker", "inspect", "--type", "container", "--format", ns["INSPECT_OTHER"], CID_B):
                ("ok", ('"%s"\t"example/bifrost:v0.0.1"\t"2000-01-01T00:00:00Z"\n' % IMG_B).encode()),
            ("docker", "image", "inspect", "--format", ns["IMAGE_FORMAT"], IMG_O):
                ("ok", ('"%s"\t["ollama/ollama@sha256:%s"]\t["ollama/ollama:9.9.9"]\n' % (IMG_O, "3" * 64)).encode()),
            ("docker", "image", "inspect", "--format", ns["IMAGE_FORMAT"], IMG_B):
                ("ok", ('"%s"\t["example/bifrost@sha256:%s"]\t["example/bifrost:v0.0.1"]\n' % (IMG_B, "4" * 64)).encode())}
    for cid, env_list, pid in ollama:
        cmds[("docker", "inspect", "--type", "container", "--format", ns["INSPECT_OLLAMA"], cid)] = (
            "ok", ('"%s"\t"ollama/ollama:9.9.9"\t"2000-01-01T00:00:00Z"\t%d\t%s\n' % (IMG_O, pid, json.dumps(env_list))).encode())
    return cmds


NO_UNITS = {("systemctl", "show", "ollama.service"): ("ok", b"LoadState=not-found\n"),
            ("systemctl", "show", "bifrost.service"): ("ok", b"LoadState=not-found\n")}


def fixture_docker(ns):
    env = ["OLLAMA_NUM_PARALLEL=1", "OLLAMA_CONTEXT_LENGTH=8192", "HF_TOKEN=sk-test-CANARY-1", "PATH=/usr/bin"]
    return FakeIO(ns, cmds={**NO_UNITS, **docker_cmds(ns, [(CID_O, env, 9999)])},
                  http=dict(HTTP_OK, **{"/api/tags": ("ok", {"models": []}), "/api/show": ("http_404", None)}),
                  files={"/proc/9999/environ": ("permission_denied", None)})


def fixture_denied(ns):
    return FakeIO(ns, cmds={("systemctl", "show"): ("missing", None), ("docker", "ps"): ("permission_denied", None)})


def fixture_conflict(ns):
    return fixture_systemd(ns, envfile=b"OLLAMA_NUM_PARALLEL=8\nOLLAMA_FLASH_ATTENTION=1\n")


def fixture_two_containers(ns):
    c1, c2 = "1a" * 32, "2b" * 32
    return FakeIO(ns, cmds={**NO_UNITS, **docker_cmds(ns, [(c1, ["OLLAMA_NUM_PARALLEL=1"], 101),
                                                            (c2, ["OLLAMA_NUM_PARALLEL=2"], 102)])},
                  http=dict(HTTP_OK, **{"/api/show": ("ok", show_obj())}),
                  files={"/proc/101/environ": ("ok", b"OLLAMA_NUM_PARALLEL=1\x00"),
                         "/proc/102/environ": ("ok", b"OLLAMA_NUM_PARALLEL=3\x00SECRET=sk-test-CANARY-1\x00")})


def fixture_partial_process(ns):
    s = fixture_systemd(ns, proc=b"PATH=/usr/bin\x00API_KEY=sk-test-CANARY-1\x00")
    d = fixture_docker(ns)
    cmds = {**d.cmds, ("systemctl", "show", "ollama.service"): s.cmds[("systemctl", "show", "ollama.service")]}
    return FakeIO(ns, cmds=cmds, http=s.http_map, files={**s.files, **d.files})


def fixture_over_limits(ns):
    cids = ["%02d" % i * 32 for i in range(6)]
    env_files = ("/etc/default/ollama", "/etc/ollama/a.env", "/etc/ollama/b.env")
    s = fixture_systemd(ns, envfile=b"OLLAMA_KEEP_ALIVE=24h\n", proc=b"PATH=/usr/bin\x00", env_files=env_files)
    cmds = {**docker_cmds(ns, [(c, ["PATH=/usr/bin"], 200 + i) for i, c in enumerate(cids)]),
            ("systemctl", "show", "ollama.service"): s.cmds[("systemctl", "show", "ollama.service")],
            ("systemctl", "show", "bifrost.service"): ("ok", b"LoadState=not-found\n")}
    files = dict(s.files, **{"/proc/%d/environ" % (200 + i): ("ok", b"PATH=/usr/bin\x00") for i in range(6)})
    return FakeIO(ns, cmds=cmds, http=s.http_map, files=files)


def fixture_single_instance_skipped_file(ns):
    return fixture_systemd(ns, envfile=b"PATH=/usr/bin\n",
                           env_files=("/etc/default/ollama", "/etc/ollama/a.env", "/etc/ollama/b.env"))


def fixture_all_readable_unset(ns):
    return fixture_systemd(ns, envfile=b"PATH=/usr/bin\n", proc=b"PATH=/usr/bin\x00")


BUILDERS = [fixture_systemd, fixture_docker, fixture_denied, fixture_conflict, fixture_two_containers,
            fixture_partial_process, fixture_over_limits, fixture_single_instance_skipped_file, fixture_all_readable_unset]


def obs(out, key, layer):
    return [(o["instance"], o["source"], o["status"], o["value"])
            for o in out["cache_settings"]["keys"][key]["observations"] if o["layer"] == layer]


def summary(out, key, layer):
    return out["cache_settings"]["keys"][key][layer + "_summary"]


class OfflineTestCase(unittest.TestCase):
    """Any real subprocess launch or socket connection raises and fails the test."""

    def setUp(self):
        def boom(*a, **k):
            raise AssertionError("live subprocess/network call attempted in an offline test")
        self._saved = (subprocess.run, subprocess.Popen, socket.create_connection,
                       socket.socket.connect, socket.socket.connect_ex)
        subprocess.run = subprocess.Popen = socket.create_connection = boom
        socket.socket.connect = socket.socket.connect_ex = boom
        self.ns = bp.remote_namespace(MODEL)
        self.out = {f.__name__: self.ns["collect"](f(self.ns)) for f in BUILDERS}

    def tearDown(self):
        (subprocess.run, subprocess.Popen, socket.create_connection,
         socket.socket.connect, socket.socket.connect_ex) = self._saved


class SchemaAndSafety(OfflineTestCase):
    def test_static_checks_pass(self):
        self.assertTrue(all(bp.static_checks(MODEL, TARGET).values()))

    def test_every_field_has_status_and_validates(self):
        for name, out in self.out.items():
            with self.subTest(name):
                self.assertTrue(bp.every_field_has_status(out))
                self.assertIsNotNone(bp.validate_remote(out))

    def test_sanitization_canaries_never_leave_remote(self):
        for name, out in self.out.items():
            dumped = json.dumps(out)
            with self.subTest(name):
                for canary in CANARIES + ["OLLAMA_HOST", "PATH=/usr/bin", CID_U]:
                    self.assertNotIn(canary, dumped)
        self.assertEqual(self.out["fixture_docker"]["containers"]["value"]["unrelated_filtered"], 1)

    def test_gateway_link_history_and_seed_stay_unknown(self):
        for out in self.out.values():
            self.assertIs(out["gateway_backend_verified"], False)
            for key in ("gateway_route_link", "historical_state", "seed_forwarding", "route_topology"):
                self.assertEqual(out[key]["status"], "unknown")
            self.assertEqual(out["cache_settings"]["coverage"]["endpoint_association"]["status"], "unknown")
            for key in bp.CACHE_KEYS:
                self.assertEqual(out["cache_settings"]["keys"][key]["effective_runtime"]["status"], "unknown")

    def test_allowlists_reject_outside_commands_urls_paths(self):
        bad_argv = [["docker", "exec", CID_O, "env"], ["sh", "-c", "env"], ["systemctl", "cat", "ollama.service"],
                    ["docker", "inspect", "--type", "container", "--format", "{{json .Config}}", CID_O],
                    ["docker", "inspect", "--type", "container", "--format", self.ns["INSPECT_OLLAMA"], "abc;rm"],
                    ["docker", "image", "inspect", "--format", self.ns["IMAGE_FORMAT"], "ubuntu:latest"],
                    ["journalctl", "-u", "ollama"], ["ollama", "--version"]]
        bad_http = [("POST", "/api/chat", {"model": "x"}), ("POST", "/api/generate", {}),
                    ("POST", "/api/show", {"model": "other:latest"}), ("GET", "/api/ps", None),
                    ("GET", "/v1/models", None), ("DELETE", "/api/delete", None)]
        bad_paths = ["/proc/self/environ", "/root/.ssh/id_rsa", "/etc/../root/x", "/home/user/.env", "/proc/1/cmdline"]
        self.assertFalse(any(self.ns["allowed_argv"](x) for x in bad_argv))
        self.assertFalse(any(self.ns["allowed_http"](*x) for x in bad_http))
        self.assertFalse(any(self.ns["allowed_read"](p) for p in bad_paths))

    def test_guards_raise_before_io(self):
        cases = (("allowed_argv", lambda argv: argv[0] != "docker", lambda k, v: k == "cmd" and v[0] == "docker", fixture_docker),
                 ("allowed_http", lambda m, p, b: p != "/api/show", lambda k, v: (k, v) == ("http", "/api/show"), fixture_systemd),
                 ("allowed_read", lambda path: not path.startswith("/proc/"),
                  lambda k, v: k == "read" and v.startswith("/proc/"), fixture_systemd))
        for name, deny, leaked, builder in cases:
            with self.subTest(name):
                ns = bp.remote_namespace(MODEL)
                ns[name] = deny
                io = builder(ns)
                with self.assertRaises(PermissionError):
                    ns["collect"](io)
                self.assertFalse(any(leaked(k, v) for k, v in io.seen))

    def test_invalid_target_or_model_rejected(self):
        for bad in ("-oProxyCommand=x", "host;rm", "", "a b"):
            with self.assertRaises(ValueError):
                bp.ssh_argv(bad)
        for bad in ("x'); import os #", "", "a b"):
            with self.assertRaises(ValueError):
                bp.render_remote(bad)

    def test_validation_rejects_unexpected_output(self):
        a = self.out["fixture_systemd"]
        broken = json.loads(json.dumps(a))
        del broken["cache_settings"]["keys"]["OLLAMA_NUM_PARALLEL"]["observations"]
        self.assertIsNone(bp.validate_remote({**a, "env_dump": "x"}))
        self.assertIsNone(bp.validate_remote({**a, "gateway_backend_verified": True}))
        self.assertIsNone(bp.validate_remote(broken))


class CacheSettingAggregation(OfflineTestCase):
    def test_single_instance_values(self):
        a = self.out["fixture_systemd"]
        self.assertEqual(summary(a, "OLLAMA_NUM_PARALLEL", "configured")["status"], "verified")
        self.assertEqual(summary(a, "OLLAMA_NUM_PARALLEL", "configured")["value"], "4")
        self.assertIn("EnvironmentFile:/etc/default/ollama", summary(a, "OLLAMA_FLASH_ATTENTION", "configured")["source"])
        self.assertEqual(summary(a, "OLLAMA_KV_CACHE_TYPE", "process_environment")["value"], "q8_0")
        self.assertTrue(a["cache_settings"]["coverage"]["complete"]["value"])

    def test_conflicting_unit_and_environment_file_values_preserved(self):
        x = self.out["fixture_conflict"]
        s = summary(x, "OLLAMA_NUM_PARALLEL", "configured")
        self.assertEqual((s["status"], s["value"]), ("unknown", None))
        self.assertIn("conflicting", s["reason"])
        conf = obs(x, "OLLAMA_NUM_PARALLEL", "configured")
        self.assertIn(("systemd:ollama.service", "systemd:ollama.service/Environment", "verified", "4"), conf)
        self.assertIn(("systemd:ollama.service", "systemd:ollama.service/EnvironmentFile:/etc/default/ollama",
                       "verified", "8"), conf)

    def test_differing_container_and_process_values_kept_per_instance(self):
        x = self.out["fixture_two_containers"]
        for layer in ("configured", "process_environment"):
            self.assertEqual(summary(x, "OLLAMA_NUM_PARALLEL", layer)["status"], "unknown")
        self.assertEqual({(i, v) for i, _, _, v in obs(x, "OLLAMA_NUM_PARALLEL", "configured")},
                         {("container:" + "1a" * 6, "1"), ("container:" + "2b" * 6, "2")})
        self.assertEqual({(i, v) for i, _, _, v in obs(x, "OLLAMA_NUM_PARALLEL", "process_environment")},
                         {("container:" + "1a" * 6, "1"), ("container:" + "2b" * 6, "3")})

    def test_readable_unset_plus_inaccessible_is_not_absent(self):
        x = self.out["fixture_partial_process"]
        for key in bp.CACHE_KEYS:
            self.assertEqual(summary(x, key, "process_environment")["status"], "unknown")
        proc = obs(x, "OLLAMA_NUM_PARALLEL", "process_environment")
        self.assertIn(("systemd:ollama.service", "systemd:ollama.service/MainPID-environ", "absent", None), proc)
        self.assertIn(("container:" + "a" * 12, "container:" + "a" * 12 + "/pid-environ", "inaccessible", None), proc)
        self.assertFalse(x["cache_settings"]["coverage"]["complete"]["value"])

    def test_sources_omitted_at_caps_are_reported(self):
        x = self.out["fixture_over_limits"]
        skipped = x["cache_settings"]["coverage"]["skipped"]
        reasons = sorted(s["reason"].split(" (")[0] for s in skipped)
        self.assertEqual(reasons, ["EnvironmentFiles limit"] + ["matched-container limit"] * 4 + ["process-environment limit"])
        self.assertEqual(x["containers"]["value"]["over_limit_not_inspected"]["ollama"], 2)
        self.assertFalse(x["cache_settings"]["coverage"]["complete"]["value"])
        for key in bp.CACHE_KEYS:
            for layer in ("configured", "process_environment"):
                self.assertEqual(summary(x, key, layer)["status"], "unknown")

    def test_single_instance_skipped_file_blocks_absence(self):
        x = self.out["fixture_single_instance_skipped_file"]
        s = summary(x, "OLLAMA_KV_CACHE_TYPE", "configured")
        self.assertEqual(s["status"], "unknown")
        self.assertIn("coverage incomplete", s["reason"])

    def test_all_readable_unset_sources_give_scoped_absence(self):
        x = self.out["fixture_all_readable_unset"]
        s = summary(x, "OLLAMA_KV_CACHE_TYPE", "configured")
        self.assertEqual(s["status"], "absent")
        self.assertIn("says nothing about uninspected instances", s["reason"])
        self.assertIn("systemd:ollama.service/Environment", s["source"])
        self.assertEqual(summary(x, "OLLAMA_KV_CACHE_TYPE", "process_environment")["status"], "absent")

    def test_permission_denied_is_explicit(self):
        c = self.out["fixture_denied"]
        self.assertEqual(c["containers"]["status"], "inaccessible")
        for key in bp.CACHE_KEYS:
            s = summary(c, key, "configured")
            self.assertEqual(s["status"], "inaccessible")
            self.assertIn("docker/ps", s["source"])

    def test_identity_fields_and_declared_provenance(self):
        a, b = self.out["fixture_systemd"], self.out["fixture_docker"]
        self.assertEqual(a["ollama"]["tag"]["value"]["digest"], "e" * 64)
        self.assertEqual(a["ollama"]["capabilities"]["value"], ["completion", "tools", "thinking"])
        self.assertEqual(a["ollama"]["declared_from_blob"]["value"], ["d" * 64])
        self.assertNotIn("tokenizer.ggml.tokens", json.dumps(a["ollama"]["model_info"]))
        self.assertEqual(b["ollama"]["tag"]["status"], "absent")
        self.assertIn("only this fixed unit name was checked", b["services"]["ollama.service"]["reason"])
        self.assertEqual(b["bifrost_image_provenance"]["status"], "verified")
        self.assertIn("not an independently verified", b["bifrost_image_provenance"]["reason"])


class PlanAndAttemptGuards(OfflineTestCase):
    def fake_ssh_for(self, builder, calls):
        def fake(argv, input, capture_output, timeout):
            calls.append(argv)
            ns = {"__name__": "remote_under_test"}
            exec(compile(input.decode(), "<remote>", "exec"), ns)
            body = "BACKEND_V2_JSON " + json.dumps(ns["collect"](builder(ns)), sort_keys=True) + "\n"
            return subprocess.CompletedProcess(argv, 0, body.encode(), b"")
        return fake

    def test_plan_change_wrong_hash_and_single_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            digest = bp.prepare(out, TARGET, MODEL)
            plan = out / bp.PLAN_NAME
            text = plan.read_text()
            calls = []
            fake = self.fake_ssh_for(fixture_conflict, calls)
            plan.write_text(text.replace('"overall_timeout_s": 120', '"overall_timeout_s": 121'))
            self.assertEqual(bp.run(plan, digest, ssh=fake), "refused_plan")
            plan.write_text(text)
            self.assertEqual(bp.run(plan, "0" * 64, ssh=fake), "refused_plan")
            self.assertEqual(calls, [])
            self.assertEqual(bp.run(plan, digest, ssh=fake), "ok")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][-5:], [TARGET, "python3", "-I", "-B", "-"])
            report = (out / bp.REPORT_NAME).read_text()
            self.assertIn("conflicting values", report)
            self.assertIn("observations[0]", report)
            inspection = json.loads((out / bp.INSPECTION_NAME).read_text())
            self.assertIs(inspection["gateway_backend_verified"], False)
            for canary in CANARIES:
                self.assertNotIn(canary, report + json.dumps(inspection))
            self.assertEqual(bp.run(plan, digest, ssh=fake), "refused_prior_attempt")
            self.assertEqual(len(calls), 1)

    def test_prepare_refuses_existing_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                bp.prepare(Path(tmp), TARGET, MODEL)


if __name__ == "__main__":
    unittest.main()
