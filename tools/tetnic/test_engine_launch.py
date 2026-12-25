"""Tests for engine_launch.py: shared golden vectors (Amendment 2) + rendering rules (Amendment 3).

Run: python3 tools/tetnic/test_engine_launch.py   (stdlib only, like the launcher)
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import engine_launch as L  # noqa: E402

HERE = Path(__file__).parent


class GoldenVectors(unittest.TestCase):
    """Same file as the member's TestModelRoot: both sides must reproduce every hash."""

    def test_every_vector(self):
        v = L.parse_yaml((HERE / "testdata/active-config-vectors.yaml").read_text(encoding="utf-8"))
        n = int(v["count"])
        self.assertGreaterEqual(n, 6)
        for i in range(1, n + 1):
            doc = L.parse_yaml(v[f"case_{i}_yaml"])
            self.assertEqual(L.canonical_json(doc), v[f"case_{i}_canonical_json"], v[f"case_{i}_name"])
            self.assertEqual(L.content_hash(doc), v[f"case_{i}_content_hash"], v[f"case_{i}_name"])

    def test_int64_vector(self):
        doc = L.parse_yaml("serve:\n  kv-cache-memory-bytes: 5583457484\n")
        self.assertEqual(doc["serve"]["kv-cache-memory-bytes"], 5583457484)
        with self.assertRaises(L.ConfigError):
            L.parse_yaml("serve:\n  x: 9223372036854775808\n")


class Rendering(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "hf/o/r/rev").mkdir(parents=True)
        (self.root / "local/draft").mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def doc(self, serve="", model_extra="", env="", runtime_extra=""):
        return L.parse_yaml(
            "meta:\n  schema: tetnic-engine-config/1\n  config_id: c1\n  revision: 3\n"
            f"runtime:\n  python: {sys.executable}\n  entrypoint: vllm.entrypoints.openai.api_server\n{runtime_extra}"
            "model:\n  path: hf/o/r/rev\n  served_name: marvin\n  engine_model_name: qwen3.8-27b-fp8kv8\n"
            f"{model_extra}" + (f"serve:\n{serve}" if serve else "") + (f"env:\n{env}" if env else ""))

    def test_ai3_shape(self):
        argv, env, facts = L.render(self.doc(
            serve="  max-model-len: 262144\n  enforce-eager: true\n  disable-log-requests: false\n"
                  "  kv-cache-memory-bytes: 5583457484\n"
                  "  speculative-config: '{\"method\":\"dflash\",\"model\":\"${draft}\",\"num_speculative_tokens\":7}'\n",
            model_extra="  draft: local/draft\n  aliases: [qwen3.8-27b, marvin]\n",
            env="  VLLM_TETNIC_IPC_PORT: \"8112\"\n  HF_TOKEN: hf_x\n"), self.root)
        i = argv.index("--served-model-name")
        self.assertEqual(argv[i + 1:i + 4], ["marvin", "qwen3.8-27b-fp8kv8", "qwen3.8-27b"])  # dups dropped
        self.assertEqual(argv[argv.index("--model") + 1], str((self.root / "hf/o/r/rev").resolve()))
        self.assertIn("--enforce-eager", argv)
        self.assertNotIn("--disable-log-requests", argv)
        self.assertEqual(argv[argv.index("--kv-cache-memory-bytes") + 1], "5583457484")
        spec = json.loads(argv[argv.index("--speculative-config") + 1])
        self.assertEqual(spec["model"], str((self.root / "local/draft").resolve()))
        self.assertEqual(spec["num_speculative_tokens"], 7)
        self.assertEqual(env["VLLM_TETNIC_IPC_PORT"], "8112")
        self.assertEqual(L.redacted_env(env)["HF_TOKEN"], "***")
        self.assertEqual(env["TETNIC_ACTIVE_CONFIG_ID"], "c1")
        self.assertFalse(facts["drift"])

    def test_list_is_one_flag_then_values(self):
        argv, _, _ = L.render(self.doc(serve="  foo: [a, b]\n"), self.root)
        i = argv.index("--foo")
        self.assertEqual(argv[i:i + 3], ["--foo", "a", "b"])
        self.assertEqual(argv.count("--foo"), 1)

    def test_refusals(self):
        bad = [
            dict(serve="  served-model-name: x\n"),
            dict(serve="  Bad_Key: 1\n"),
            dict(serve="  x: 0.9\n"),
            dict(serve="  x: '${draft}'\n"),
            dict(model_extra="  draft: ../escape\n"),
            dict(env="  VLLM_PLUGINS: a\n", runtime_extra="  plugins: [b]\n"),
        ]
        for kw in bad:
            with self.subTest(**kw), self.assertRaises(L.ConfigError):
                L.render(self.doc(**kw), self.root)

    def test_unsupported_yaml_is_loud(self):
        for text in ("a: &x 1\n", "a: {b: 1}\n", "a: |\n  x\n", "---\na: 1\n", "a: !!str 1\n"):
            with self.subTest(text=text), self.assertRaises(L.ConfigError):
                L.parse_yaml(text)

    def write(self, name, text):
        (self.root / name).write_text(text, encoding="utf-8")

    def test_fallback_to_prev_and_drift(self):
        good = ("meta:\n  schema: tetnic-engine-config/1\n  config_id: c1\n  content_hash: \"sha256:00\"\n"
                f"runtime:\n  python: {sys.executable}\nmodel:\n  path: hf/o/r/rev\n  engine_model_name: e\n")
        self.write("active.yaml", "meta:\n  schema: nope\n")
        self.write("active.yaml.prev", good)
        src, argv, env, facts, fell_back = L.load(self.root)
        self.assertTrue(fell_back)
        self.assertEqual(src.name, "active.yaml.prev")
        self.assertTrue(facts["drift"], "a recorded hash that does not match is CONFIG-DRIFT")

    def test_dry_run_and_check_cli(self):
        doc = ("meta:\n  schema: tetnic-engine-config/1\n  config_id: c9\n"
               f"runtime:\n  python: {sys.executable}\nmodel:\n  path: hf/o/r/rev\n  engine_model_name: e\n"
               "env:\n  API_KEY: s3cret\n")
        self.write("active.yaml", doc)
        os.environ["TETNIC_MODEL_ROOT"] = str(self.root)
        try:
            self.assertEqual(L.main(["x", "--check"]), 0)
            import io
            from contextlib import redirect_stdout
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(L.main(["x", "--dry-run"]), 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["env"]["API_KEY"], "***")
            self.assertNotIn("s3cret", buf.getvalue())
            (self.root / "active.yaml").unlink()
            self.assertEqual(L.main(["x", "--check"]), 2)
        finally:
            del os.environ["TETNIC_MODEL_ROOT"]


if __name__ == "__main__":
    unittest.main(verbosity=1)
