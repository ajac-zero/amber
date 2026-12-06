"""Tests for amberlib.bootstrap: auto corpus, generic HF starter scaffolder, and package spec resolver.

Zero network access (urllib.request.urlopen is always mocked) and runnable with both:
    pytest tests/test_bootstrap.py
    PYTHONPATH=src python3 -m unittest tests/test_bootstrap.py
Torch-dependent runner tests are skipped when torch is not installed.
"""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
import zipfile
from email.message import Message
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from amberlib import bootstrap  # noqa: E402
from amberlib.bootstrap import (  # noqa: E402
    AUTO_CORPUS_DOCS,
    build_auto_corpus,
    parse_github_spec,
    resolve_package_spec,
    scaffold_hf_package,
)
from amberlib.corpus_nll import load_corpus_split, sha256_file  # noqa: E402
from amberlib.printed import REQUIRED_FILES  # noqa: E402

VOCAB = 5000


class MockTokenizer:
    """Deterministic regex tokenizer standing in for a real HF tokenizer (word/punctuation level)."""

    name_or_path = "mock/tokenizer"

    def __len__(self) -> int:
        return VOCAB

    def encode(self, text: str) -> list[int]:
        return [(sum(w.encode()) * 31 + len(w)) % (VOCAB - 1) + 1 for w in re.findall(r"\w+|[^\w\s]", text)]


class FakeResponse:
    def __init__(self, data: bytes):
        self._data = data

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def fake_urlopen(routes: dict[str, bytes], seen: list[str] | None = None):
    def _open(url: Any, *args: Any, **kwargs: Any) -> FakeResponse:
        key = url if isinstance(url, str) else url.full_url
        if seen is not None:
            seen.append(key)
        if key not in routes:
            import urllib.error

            raise urllib.error.HTTPError(key, 404, "Not Found", Message(), None)
        return FakeResponse(routes[key])

    return _open


def engine_files(name: str = "community_engine") -> dict[str, str]:
    return {
        "manifest.json": json.dumps({"schema_version": 2, "name": name, "checkpoint": "org/model"}),
        "loader.py": "def load_weights(**kw):\n    return {}\n",
        "kernels.py": "X = 1\n",
        "model.py": "def build_runner(**kw):\n    return None\n",
    }


def write_fake_checkpoint(path: Path, **overrides: Any) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    cfg = {"model_type": "fakelm", "vocab_size": 1234, "eos_token_id": [1, 107], "bos_token_id": 2}
    cfg.update(overrides)
    (path / "config.json").write_text(json.dumps(cfg))
    return path


class TmpDirCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)


class TestImportIsLight(unittest.TestCase):
    def test_import_pulls_no_heavy_dependencies(self) -> None:
        code = (
            "import sys; import amberlib.bootstrap; "
            "bad = [m for m in ('torch', 'transformers', 'huggingface_hub') if m in sys.modules]; "
            "assert not bad, bad"
        )
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
        res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)


class TestParseGithubSpec(unittest.TestCase):
    def test_with_ref_and_nested_subpath(self) -> None:
        self.assertEqual(
            parse_github_spec("github:owner/repo/engines/foo@main"), ("owner", "repo", "main", "engines/foo")
        )
        self.assertEqual(
            parse_github_spec("github:acme/engines/a/b/c@feature/x"), ("acme", "engines", "feature/x", "a/b/c")
        )

    def test_without_ref_defaults_to_main(self) -> None:
        self.assertEqual(parse_github_spec("github:owner/repo/engines/foo"), ("owner", "repo", "main", "engines/foo"))
        self.assertEqual(parse_github_spec("github:owner/repo"), ("owner", "repo", "main", ""))
        self.assertEqual(parse_github_spec("github:owner/repo/@v1.2"), ("owner", "repo", "v1.2", ""))

    def test_invalid(self) -> None:
        for bad in ("owner/repo", "github:owner", "github:", "github:o/r/../x@main"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_github_spec(bad)


class TestBuildAutoCorpus(TmpDirCase):
    def test_docs_layout(self) -> None:
        self.assertEqual(len(AUTO_CORPUS_DOCS), 12)
        for split in ("search", "validation"):
            docs = [d for d in AUTO_CORPUS_DOCS if d["split"] == split]
            self.assertEqual(len(docs), 6)
            for domain in ("code", "math", "prose"):
                self.assertEqual(sum(d["domain"] == domain for d in docs), 2, (split, domain))
        self.assertEqual(len({d["doc_id"] for d in AUTO_CORPUS_DOCS}), 12)
        self.assertEqual(len({d["text"] for d in AUTO_CORPUS_DOCS}), 12)
        for d in AUTO_CORPUS_DOCS:
            self.assertTrue(d["text"].isascii(), d["doc_id"])

    def test_schema_matches_corpus_nll_loader_and_sha(self) -> None:
        out = self.tmp / "corpus"
        res = build_auto_corpus(MockTokenizer(), out, max_tokens=10_000)
        self.assertEqual(set(res), {"splits", "sha256"})
        self.assertEqual(set(res["splits"]), {"search", "heldout"})
        self.assertEqual(Path(res["splits"]["search"]), out / "search.json")
        self.assertEqual(Path(res["splits"]["heldout"]), out / "validation.json")

        for key, split_name in (("search", "search"), ("heldout", "validation")):
            path = res["splits"][key]
            self.assertEqual(res["sha256"][key], sha256_file(path))
            raw = json.loads(Path(path).read_text())
            self.assertEqual(raw["schema_version"], 1)
            self.assertEqual(raw["split"], split_name)
            self.assertEqual(raw["tokenizer"], {"model_id": "mock/tokenizer", "vocab_size": VOCAB})
            for d in raw["documents"]:
                self.assertEqual(
                    set(d),
                    {"doc_id", "domain", "split", "token_ids", "num_tokens", "prefix_len", "decode_len"},
                )
                self.assertEqual(d["split"], split_name)
                self.assertEqual(d["num_tokens"], len(d["token_ids"]))
                self.assertTrue(256 <= d["num_tokens"] <= 700, (d["doc_id"], d["num_tokens"]))

            split = load_corpus_split(path, expected_sha256=res["sha256"][key], expected_vocab_size=VOCAB)
            self.assertEqual(split.vocab_size, VOCAB)
            self.assertEqual(len(split.documents), 6)
            self.assertEqual({d.domain for d in split.documents}, {"code", "math", "prose"})
            for doc in split.documents:
                self.assertEqual(doc.decode_len, 32)
                self.assertEqual(doc.prefix_len + doc.decode_len, len(doc.token_ids) - 1)

        with self.assertRaises(ValueError):
            load_corpus_split(res["splits"]["search"], expected_sha256="0" * 64)

    def test_deterministic_and_max_tokens_clip(self) -> None:
        a = build_auto_corpus(MockTokenizer(), self.tmp / "a", max_tokens=300, decode_len=16)
        b = build_auto_corpus(MockTokenizer(), self.tmp / "b", max_tokens=300, decode_len=16)
        self.assertEqual(a["sha256"], b["sha256"])
        for path in a["splits"].values():
            for doc in load_corpus_split(path).documents:
                self.assertLessEqual(len(doc.token_ids), 300)
                self.assertEqual(doc.decode_len, 16)

    def test_explicit_vocab_size_and_range_check(self) -> None:
        res = build_auto_corpus(MockTokenizer(), self.tmp / "ok", vocab_size=VOCAB + 10)
        self.assertEqual(load_corpus_split(res["splits"]["search"]).vocab_size, VOCAB + 10)
        with self.assertRaises(ValueError):
            build_auto_corpus(MockTokenizer(), self.tmp / "bad", vocab_size=100)

    def test_checkpoint_string_loads_auto_tokenizer(self) -> None:
        ckpt = write_fake_checkpoint(self.tmp / "ckpt", vocab_size=VOCAB)
        calls: list[tuple[str, bool]] = []

        class FakeAutoTokenizer:
            @staticmethod
            def from_pretrained(path: str, trust_remote_code: bool = False) -> MockTokenizer:
                calls.append((path, trust_remote_code))
                return MockTokenizer()

        fake_transformers = types.SimpleNamespace(AutoTokenizer=FakeAutoTokenizer)
        with mock.patch.dict(sys.modules, {"transformers": fake_transformers}):
            res = build_auto_corpus(str(ckpt), self.tmp / "out")
        self.assertEqual(calls, [(str(ckpt), True)])
        split = load_corpus_split(res["splits"]["search"], expected_vocab_size=VOCAB)
        raw = json.loads(Path(res["splits"]["search"]).read_text())
        self.assertEqual(raw["tokenizer"]["model_id"], str(ckpt))
        self.assertEqual(split.vocab_size, VOCAB)


class TestScaffoldHFPackage(TmpDirCase):
    def test_generates_valid_four_file_package(self) -> None:
        ckpt = write_fake_checkpoint(self.tmp / "My.Model-7B")
        out = scaffold_hf_package(str(ckpt), self.tmp / "pkg", quant="w4a16", dtype="float16", max_batch_size=8)
        self.assertEqual(out, self.tmp / "pkg")
        for fname in REQUIRED_FILES:
            self.assertTrue((out / fname).is_file(), fname)
        for fname in ("loader.py", "kernels.py", "model.py"):
            ast.parse((out / fname).read_text(), filename=fname)
        m = json.loads((out / "manifest.json").read_text())
        self.assertEqual(m["schema_version"], 2)
        self.assertEqual(m["name"], "My-Model-7B")
        self.assertEqual(m["checkpoint"], str(ckpt.resolve()))
        self.assertEqual(m["keys"], [[256, 1], [1024, 8]])
        self.assertEqual(set(m["regimes"]["uniform"]), {"256x1", "1024x8"})
        self.assertEqual((m["quant"], m["dtype"]), ("w4a16", "float16"))
        self.assertEqual(m["architecture"]["vocab_size"], 1234)
        self.assertEqual(m["architecture"]["eos_token_id"], [1, 107])
        self.assertEqual(m["architecture"]["bos_token_id"], 2)
        self.assertNotIn("corpus_splits", m)
        self.assertFalse((out / "corpus").exists())

        loader_src = (out / "loader.py").read_text()
        for needle in (
            "snapshot_download",
            "AutoModelForCausalLM",
            "AutoModelForImageTextToText",
            "AutoModel",
            "trust_remote_code",
        ):
            self.assertIn(needle, loader_src)
        self.assertIn("quantize_module_linears", loader_src)
        self.assertIn("scheme=quant", loader_src)
        kernels_src = (out / "kernels.py").read_text()
        self.assertIn("def extract_logits", kernels_src)
        self.assertIn("def apply_kv_step", kernels_src)
        model_src = (out / "model.py").read_text()
        for needle in (
            "class HFStarterRunner",
            "def build_runner",
            "def rebind_runner",
            "def new_state",
            "def forward",
            "def make_timed",
            "def teacher_forced",
            "def generate",
            "def zero_inplace",
        ):
            self.assertIn(needle, model_src)

    def test_nested_text_config_and_defaults(self) -> None:
        ckpt = self.tmp / "mm"
        ckpt.mkdir()
        (ckpt / "config.json").write_text(
            json.dumps({"model_type": "multimodal", "text_config": {"vocab_size": 262144, "eos_token_id": 1}})
        )
        m = json.loads((scaffold_hf_package(str(ckpt), self.tmp / "a") / "manifest.json").read_text())
        self.assertEqual(m["architecture"]["vocab_size"], 262144)
        self.assertEqual(m["architecture"]["eos_token_id"], 1)
        self.assertIsNone(m["architecture"]["bos_token_id"])

        # No local config (HF repo id): sensible defaults, checkpoint kept verbatim
        m2 = json.loads((scaffold_hf_package("org/some-model", self.tmp / "b") / "manifest.json").read_text())
        self.assertEqual(m2["checkpoint"], "org/some-model")
        self.assertEqual(m2["name"], "some-model")
        self.assertEqual(m2["architecture"]["vocab_size"], 32000)
        self.assertEqual((m2["quant"], m2["dtype"], m2["keys"]), ("none", "bfloat16", [[256, 1], [1024, 4]]))

    def test_rejects_bad_options(self) -> None:
        bad_options: list[dict[str, Any]] = [{"quant": "w3a16"}, {"dtype": "int7"}, {"max_batch_size": 0}]
        for kwargs in bad_options:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                scaffold_hf_package("org/m", self.tmp / "x", **kwargs)

    def test_build_corpus_wires_manifest(self) -> None:
        ckpt = write_fake_checkpoint(self.tmp / "ckpt", vocab_size=VOCAB)

        def fake_build(tok_or_ckpt: Any, out_dir: Any, **kw: Any) -> dict[str, Any]:
            self.assertEqual(tok_or_ckpt, str(ckpt.resolve()))
            self.assertEqual(kw.get("vocab_size"), VOCAB)
            return build_auto_corpus(MockTokenizer(), out_dir, **kw)

        with mock.patch.object(bootstrap, "build_auto_corpus", side_effect=fake_build) as spy:
            out = scaffold_hf_package(str(ckpt), self.tmp / "pkg", build_corpus=True)
        spy.assert_called_once()
        self.assertEqual(Path(spy.call_args.args[1]), out / "corpus")

        m = json.loads((out / "manifest.json").read_text())
        self.assertEqual(m["verifier"], "corpus_nll")
        self.assertEqual(m["corpus_splits"], {"search": "corpus/search.json", "heldout": "corpus/validation.json"})
        self.assertEqual(set(m["corpus_sha256"]), {"search", "heldout"})
        for key, rel in m["corpus_splits"].items():
            split = load_corpus_split(
                out / rel, expected_sha256=m["corpus_sha256"][key], expected_vocab_size=m["architecture"]["vocab_size"]
            )
            self.assertEqual(len(split.documents), 6)

    def test_build_corpus_without_config_adopts_tokenizer_vocab(self) -> None:
        def fake_build(tok_or_ckpt: Any, out_dir: Any, **kw: Any) -> dict[str, Any]:
            self.assertIsNone(kw.get("vocab_size"))
            return build_auto_corpus(MockTokenizer(), out_dir)

        with mock.patch.object(bootstrap, "build_auto_corpus", side_effect=fake_build):
            out = scaffold_hf_package("org/remote-model", self.tmp / "pkg", build_corpus=True)
        m = json.loads((out / "manifest.json").read_text())
        self.assertEqual(m["architecture"]["vocab_size"], VOCAB)


class TestResolvePackageSpec(TmpDirCase):
    def test_local_amber_package(self) -> None:
        pkg = self.tmp / "my_engine"
        pkg.mkdir()
        for fname, text in engine_files("local_engine").items():
            (pkg / fname).write_text(text)
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            res = resolve_package_spec(str(pkg), cache_dir=self.tmp / "cache")
        self.assertEqual(res, {"kind": "local_package", "package_dir": str(pkg.resolve()), "name": "local_engine"})
        self.assertFalse((self.tmp / "cache").exists())

    def test_partial_package_dir_is_an_error(self) -> None:
        pkg = self.tmp / "partial"
        pkg.mkdir()
        (pkg / "manifest.json").write_text("{}")
        with self.assertRaises(FileNotFoundError):
            resolve_package_spec(str(pkg), cache_dir=self.tmp / "cache")

    def test_github_engine_download(self) -> None:
        files = engine_files("foo_engine")
        base = "https://raw.githubusercontent.com/owner/repo/main/engines/foo/"
        seen: list[str] = []
        routes = {base + name: text.encode() for name, text in files.items()}
        cache = self.tmp / "cache"
        spec = "github:owner/repo/engines/foo@main"
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen(routes, seen)):
            res = resolve_package_spec(spec, cache_dir=cache)
        self.assertEqual(res["kind"], "remote_engine")
        self.assertEqual(res["source"], spec)
        self.assertEqual(res["name"], "foo_engine")
        dest = Path(res["package_dir"])
        self.assertEqual(dest.parent, cache / "engines")
        for name, text in files.items():
            self.assertEqual((dest / name).read_text(), text)
        self.assertEqual(sorted(seen), sorted(base + f for f in REQUIRED_FILES))
        self.assertEqual([p.name for p in (cache / "engines").iterdir()], [dest.name])  # no stale staging dirs

        # Re-resolving replaces the previous copy cleanly
        files["kernels.py"] = "X = 2\n"
        routes[base + "kernels.py"] = files["kernels.py"].encode()
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen(routes)):
            res2 = resolve_package_spec(spec, cache_dir=cache)
        self.assertEqual(res2["package_dir"], res["package_dir"])
        self.assertEqual((dest / "kernels.py").read_text(), "X = 2\n")

    def test_github_engine_fetches_relative_corpus_files(self) -> None:
        files = engine_files()
        manifest = json.loads(files["manifest.json"])
        manifest["corpus_splits"] = {"search": "corpus/search.json", "heldout": "/abs/ignored.json"}
        files["manifest.json"] = json.dumps(manifest)
        base = "https://raw.githubusercontent.com/o/r/v1/"
        routes = {base + n: t.encode() for n, t in files.items()}
        routes[base + "corpus/search.json"] = b"{}"
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen(routes)):
            res = resolve_package_spec("github:o/r@v1", cache_dir=self.tmp / "cache")
        self.assertEqual((Path(res["package_dir"]) / "corpus" / "search.json").read_bytes(), b"{}")

    def test_github_engine_missing_file_fails_cleanly(self) -> None:
        files = engine_files()
        base = "https://raw.githubusercontent.com/owner/repo/main/engines/foo/"
        routes = {base + n: t.encode() for n, t in files.items() if n != "model.py"}
        cache = self.tmp / "cache"
        with (
            mock.patch("urllib.request.urlopen", side_effect=fake_urlopen(routes)),
            self.assertRaises(RuntimeError),
        ):
            resolve_package_spec("github:owner/repo/engines/foo@main", cache_dir=cache)
        self.assertEqual(list((cache / "engines").iterdir()), [])

    def test_https_raw_base_and_github_tree_url(self) -> None:
        files = engine_files("raw_engine")
        for spec, base in (
            ("https://example.org/engines/foo", "https://example.org/engines/foo/"),
            ("https://example.org/engines/foo/manifest.json", "https://example.org/engines/foo/"),
            (
                "https://github.com/owner/repo/tree/dev/engines/foo",
                "https://raw.githubusercontent.com/owner/repo/dev/engines/foo/",
            ),
        ):
            with self.subTest(spec=spec):
                routes = {base + n: t.encode() for n, t in files.items()}
                with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen(routes)):
                    res = resolve_package_spec(spec, cache_dir=self.tmp / "cache")
                self.assertEqual(res["kind"], "remote_engine")
                self.assertTrue(all((Path(res["package_dir"]) / f).is_file() for f in REQUIRED_FILES))

    def test_https_archives(self) -> None:
        files = engine_files("archived_engine")
        tar_buf = io.BytesIO()
        with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
            for name, text in files.items():
                data = text.encode()
                info = tarfile.TarInfo(f"repo-main/engines/foo/{name}")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
            readme = tarfile.TarInfo("repo-main/README.md")
            readme.size = 2
            tf.addfile(readme, io.BytesIO(b"hi"))
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w") as zf:
            for name, text in files.items():
                zf.writestr(f"engine/{name}", text)
        for url, blob in (
            ("https://example.org/foo.tar.gz?download=1", tar_buf.getvalue()),
            ("https://example.org/foo.zip", zip_buf.getvalue()),
        ):
            with self.subTest(url=url):
                routes = {url: blob}
                with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen(routes)):
                    res = resolve_package_spec(url, cache_dir=self.tmp / "cache")
                self.assertEqual(res["kind"], "remote_engine")
                self.assertEqual(res["name"], "archived_engine")
                dest = Path(res["package_dir"])
                for name, text in files.items():
                    self.assertEqual((dest / name).read_text(), text)

    def test_archive_path_traversal_rejected(self) -> None:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            info = tarfile.TarInfo("../evil.txt")
            info.size = 1
            tf.addfile(info, io.BytesIO(b"x"))
        url = "https://example.org/evil.tgz"
        with (
            mock.patch("urllib.request.urlopen", side_effect=fake_urlopen({url: buf.getvalue()})),
            self.assertRaises(ValueError),
        ):
            resolve_package_spec(url, cache_dir=self.tmp / "cache")
        self.assertFalse((self.tmp / "cache" / "evil.txt").exists())

    def test_archive_without_package_rejected(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("only/manifest.json", "{}")
        url = "https://example.org/broken.zip"
        with (
            mock.patch("urllib.request.urlopen", side_effect=fake_urlopen({url: buf.getvalue()})),
            self.assertRaises(FileNotFoundError),
        ):
            resolve_package_spec(url, cache_dir=self.tmp / "cache")

    def test_local_hf_checkpoint_dir_scaffolds_and_reuses(self) -> None:
        ckpt = write_fake_checkpoint(self.tmp / "gemma-local")
        cache = self.tmp / "cache"
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            res = resolve_package_spec(str(ckpt), cache_dir=cache)
            self.assertEqual(res["kind"], "hf_starter")
            self.assertEqual(res["checkpoint"], str(ckpt))
            self.assertEqual(res["name"], "gemma-local")
            dest = Path(res["package_dir"])
            self.assertEqual(dest.parent, cache / "packages")
            self.assertTrue(all((dest / f).is_file() for f in REQUIRED_FILES))
            self.assertEqual(json.loads((dest / "manifest.json").read_text())["architecture"]["vocab_size"], 1234)

            # Matching quant/dtype -> reused untouched (agent edits survive)
            (dest / "kernels.py").write_text("# agent edit\n")
            again = resolve_package_spec(str(ckpt), cache_dir=cache)
            self.assertEqual(again["package_dir"], res["package_dir"])
            self.assertEqual((dest / "kernels.py").read_text(), "# agent edit\n")

            # Different quant -> re-scaffolded
            q = resolve_package_spec(str(ckpt), cache_dir=cache, quant="w8a16")
            self.assertEqual(q["package_dir"], res["package_dir"])
            self.assertNotEqual((dest / "kernels.py").read_text(), "# agent edit\n")
            self.assertEqual(json.loads((dest / "manifest.json").read_text())["quant"], "w8a16")

    def test_hf_repo_id_scaffolds_without_network(self) -> None:
        cache = self.tmp / "cache"
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            res = resolve_package_spec("google/gemma-4-e2b-it", cache_dir=cache, dtype="float16", max_batch_size=2)
        self.assertEqual(res["kind"], "hf_starter")
        self.assertEqual(res["checkpoint"], "google/gemma-4-e2b-it")
        dest = Path(res["package_dir"])
        self.assertEqual(dest.parent, cache / "packages")
        m = json.loads((dest / "manifest.json").read_text())
        self.assertEqual(m["checkpoint"], "google/gemma-4-e2b-it")
        self.assertEqual((m["dtype"], m["keys"]), ("float16", [[256, 1], [1024, 2]]))

    def test_hf_starter_with_corpus_rescaffolds_when_missing(self) -> None:
        ckpt = write_fake_checkpoint(self.tmp / "ckpt", vocab_size=VOCAB)
        cache = self.tmp / "cache"
        plain = resolve_package_spec(str(ckpt), cache_dir=cache)
        self.assertNotIn("corpus_splits", json.loads((Path(plain["package_dir"]) / "manifest.json").read_text()))
        with mock.patch.object(
            bootstrap,
            "build_auto_corpus",
            side_effect=lambda _c, out, **kw: build_auto_corpus(MockTokenizer(), out, **kw),
        ):
            res = resolve_package_spec(str(ckpt), cache_dir=cache, build_corpus=True)
        m = json.loads((Path(res["package_dir"]) / "manifest.json").read_text())
        self.assertEqual(m["verifier"], "corpus_nll")

    def test_unresolvable_specs(self) -> None:
        for bad in ("", "   ", "definitely-not-a-model", "./missing/dir", "/no/such/place"):
            with self.subTest(bad=bad), self.assertRaises((FileNotFoundError, ValueError)):
                resolve_package_spec(bad, cache_dir=self.tmp / "cache")

    def test_default_cache_dir_honours_env(self) -> None:
        with mock.patch.dict(os.environ, {"AMBER_CACHE_DIR": str(self.tmp / "envcache")}):
            res = resolve_package_spec("org/model")
        self.assertTrue(res["package_dir"].startswith(str(self.tmp / "envcache")))


def _load_module(path: Path, name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


if HAS_TORCH:

    class _Layer:
        def __init__(self, keys: torch.Tensor):
            self.keys = keys

    class _FakeCache:
        """Minimal stand-in for transformers' DynamicCache (layers with tensors, get_seq_length, crop)."""

        def __init__(self, keys: torch.Tensor):
            self.layers = [_Layer(keys)]

        def get_seq_length(self) -> int:
            return int(self.layers[0].keys.shape[1])

        def crop(self, n: int) -> None:
            self.layers[0].keys = self.layers[0].keys[:, :n].clone()

    class _FakeLM(torch.nn.Module):
        """Tiny causal LM whose next-token logits depend on the mean of all cached token embeddings."""

        config: Any = None

        def __init__(self, vocab: int = 16, dim: int = 8):
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, dim)
            self.head = torch.nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids, past_key_values=None, use_cache=True, logits_to_keep=None):
            x = self.emb(input_ids)  # [B, S, D]
            keys = x if past_key_values is None else torch.cat([past_key_values.layers[0].keys, x], dim=1)
            cum = keys.cumsum(dim=1) / torch.arange(1, keys.shape[1] + 1).view(1, -1, 1)
            hidden = cum[:, -x.shape[1] :]
            if logits_to_keep:
                hidden = hidden[:, -logits_to_keep:]
            return types.SimpleNamespace(logits=self.head(hidden), past_key_values=_FakeCache(keys))

    class _FakeLMv5(torch.nn.Module):
        """transformers>=5 spelling: forward(cache=...) returning an output with `.cache`."""

        def __init__(self, inner: _FakeLM):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, cache=None, use_cache=True, logits_to_keep=None):
            out = self.inner(input_ids, past_key_values=cache, use_cache=use_cache, logits_to_keep=logits_to_keep)
            return types.SimpleNamespace(logits=out.logits, cache=out.past_key_values)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestGeneratedRunner(TmpDirCase):
    def setUp(self) -> None:
        super().setUp()
        pkg = scaffold_hf_package("org/fake-lm", self.tmp / "pkg", context_length=64)
        self.manifest = json.loads((pkg / "manifest.json").read_text())
        self.manifest["architecture"]["eos_token_id"] = None
        self.kernels = _load_module(pkg / "kernels.py", "_bs_test_kernels")
        self.model_mod = _load_module(pkg / "model.py", "_bs_test_model")
        self.loader_mod = _load_module(pkg / "loader.py", "_bs_test_loader")
        torch.manual_seed(0)
        self.lm = _FakeLM().eval()
        weights = {"model": self.lm, "device": torch.device("cpu"), "vocab_size": 16}
        self.runner = self.model_mod.build_runner(weights=weights, kernels=self.kernels, manifest=self.manifest)

    def test_forward_prefill_vs_decode_parity_and_shapes(self) -> None:
        ids = torch.tensor([[1, 5, 3, 7, 2, 9]])
        st = self.runner.new_state()
        full = self.runner.forward(ids, [st], logits_for="all")
        self.assertEqual(tuple(full.shape), (1, 6, 16))
        self.assertEqual(st.pos, 6)

        st2 = self.runner.new_state()
        last = self.runner.forward(ids[:, :4], [st2], logits_for="last")
        self.assertEqual(tuple(last.shape), (1, 16))
        for t in range(4, 6):
            last = self.runner.forward(ids[:, t : t + 1], [st2], logits_for="last")
        torch.testing.assert_close(last, full[:, -1, :], atol=1e-5, rtol=1e-5)

    def test_cache_keyword_spelling_of_transformers_v5(self) -> None:
        ids = torch.tensor([[1, 5, 3, 7, 2, 9]])
        weights = {"model": _FakeLMv5(self.lm), "device": torch.device("cpu")}
        runner = self.model_mod.build_runner(weights=weights, kernels=self.kernels, manifest=self.manifest)
        st = runner.new_state()
        runner.forward(ids[:, :4], [st])
        last = runner.forward(ids[:, 4:5], [st])
        self.assertEqual(st.pos, 5)
        full = self.runner.forward(ids[:, :5], [self.runner.new_state()], logits_for="all")
        torch.testing.assert_close(last, full[:, -1, :], atol=1e-5, rtol=1e-5)

    def test_state_matters_and_zero_inplace(self) -> None:
        st = self.runner.new_state()
        self.runner.forward(torch.tensor([[1, 2, 3, 4]]), [st])
        before = self.runner.forward(torch.tensor([[5]]), [self.runner.new_state()]).clone()
        with_state = self.runner.forward(torch.tensor([[5]]), [st]).clone()
        self.assertFalse(torch.allclose(before, with_state))
        pos = st.pos
        st.zero_inplace()
        self.assertEqual(st.pos, pos)
        self.assertEqual(float(st.cache.layers[0].keys.abs().sum()), 0.0)

    def test_batched_states_list_and_single_batched_state(self) -> None:
        ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
        batched = self.runner.forward(ids, [self.runner.new_state()], logits_for="last")
        rows = self.runner.forward(ids, [self.runner.new_state(), self.runner.new_state()], logits_for="last")
        torch.testing.assert_close(batched, rows, atol=1e-5, rtol=1e-5)
        with self.assertRaises(ValueError):
            self.runner.forward(ids, [self.runner.new_state()] * 3)

    def test_teacher_forced_make_timed_generate(self) -> None:
        prompts = [[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]]
        outs = self.runner.teacher_forced(prompts, 4, None)
        self.assertEqual([tuple(o.shape) for o in outs], [(4, 2), (4, 2, 5), (4, 2, 5)])
        outs2 = self.runner.teacher_forced(prompts, 4, outs)
        for a, b in zip(outs, outs2, strict=True):
            torch.testing.assert_close(a.float(), b.float())

        step = self.runner.make_timed(prompts, 8)
        step.reset(4)
        for _ in range(80):  # exceeds context_length=64 -> exercises the automatic reset path
            step()

        gen = self.runner.generate([1, 2, 3], max_tokens=5)
        self.assertEqual(len(gen["token_ids"]), 5)
        self.assertEqual(gen["finish_reason"], "length")
        self.assertEqual(gen, self.runner.generate([1, 2, 3], max_tokens=5, temperature=0.0))
        self.runner.eos_ids = {gen["token_ids"][0]}
        stopped = self.runner.generate([1, 2, 3], max_tokens=5)
        self.assertEqual(stopped["finish_reason"], "stop")
        self.assertEqual(stopped["token_ids"], gen["token_ids"][:1])

    def test_rebind_runner(self) -> None:
        new_kernels = types.SimpleNamespace(apply_kv_step=self.kernels.apply_kv_step, marker=True)
        self.model_mod.rebind_runner(
            self.runner,
            weights={"model": self.lm, "device": torch.device("cpu")},
            kernels=new_kernels,
            manifest=self.manifest,
        )
        self.assertIs(self.runner.kernels, new_kernels)
        self.runner.forward(torch.tensor([[1, 2]]), [self.runner.new_state()])

    def test_loader_falls_back_across_auto_classes_and_applies_quant(self) -> None:
        calls: list[tuple[str, Any]] = []
        lm = _FakeLM()
        lm.config = types.SimpleNamespace(vocab_size=16)

        class CausalLM:
            @staticmethod
            def from_pretrained(path: str, trust_remote_code: bool = False, **kw: Any) -> None:
                calls.append(("causal", trust_remote_code))
                raise ValueError("Unrecognized configuration class")

        class ImageTextToText:
            @staticmethod
            def from_pretrained(path: str, trust_remote_code: bool = False, **kw: Any) -> torch.nn.Module:
                calls.append(("itt", trust_remote_code))
                calls.append(("kwargs", sorted(kw)))
                return lm

        fake_tf = types.SimpleNamespace(
            __version__="5.0.0", AutoModelForCausalLM=CausalLM, AutoModelForImageTextToText=ImageTextToText
        )
        quantized: list[tuple[Any, str]] = []

        def fake_quant(model: Any, *, scheme: str) -> dict[str, Any]:
            quantized.append((model, scheme))
            return {"scheme": scheme, "quantized_layers": 1}

        fake_quant_mod = types.SimpleNamespace(quantize_module_linears=fake_quant)
        downloads: list[str] = []
        fake_hub = types.SimpleNamespace(snapshot_download=lambda repo: downloads.append(repo) or str(self.tmp))
        manifest = {**self.manifest, "quant": "w4a16", "dtype": "bf16"}
        mods = {"transformers": fake_tf, "amberlib.quant": fake_quant_mod, "huggingface_hub": fake_hub}
        with mock.patch.dict(sys.modules, mods):
            weights = self.loader_mod.load_weights(
                checkpoint="org/fake-lm", cache_dir=self.tmp, device="cpu", manifest=manifest
            )
        self.assertEqual(downloads, ["org/fake-lm"])
        self.assertEqual(calls, [("causal", False), ("causal", True), ("itt", False), ("kwargs", ["dtype"])])
        self.assertIs(weights["model"], lm)
        self.assertEqual(quantized, [(lm, "w4a16")])
        self.assertEqual(weights["quant_stats"]["quantized_layers"], 1)
        self.assertEqual(weights["dtype"], torch.bfloat16)
        self.assertEqual(weights["checkpoint"], str(self.tmp))
        self.assertEqual(weights["vocab_size"], 16)

        class Broken:
            @staticmethod
            def from_pretrained(*a: Any, **k: Any) -> None:
                raise OSError("nope")

        with mock.patch.dict(
            sys.modules, {"transformers": types.SimpleNamespace(__version__="5.0", AutoModelForCausalLM=Broken)}
        ):
            with self.assertRaises(RuntimeError) as ctx:
                self.loader_mod.load_weights(checkpoint=str(self.tmp), device="cpu", manifest=self.manifest)
            self.assertIn("OSError", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
