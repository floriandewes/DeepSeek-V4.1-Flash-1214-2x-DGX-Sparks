#!/usr/bin/env python3
"""Unit tests for the bounded CPU LRU embedding cache in tools/vision/vision_encoder.py.

Runs on plain host Python (no GPU, PyTorch, or Pillow required) by stubbing the
torch/PIL/model imports around an isolated load of vision_encoder.py.
"""

import hashlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ENCODER_PATH = Path(__file__).resolve().with_name("vision_encoder.py")


class _FakeTypes:
    def __init__(self, n: int):
        self._n = n

    def numel(self) -> int:
        return self._n


class _FakeSpan:
    def __init__(self, n: int, blob: bytes):
        self.shape = (n, 5120)
        self._blob = blob

    def view(self, _dtype):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self

    def tobytes(self) -> bytes:
        return self._blob


def _load_encoder(argv):
    """Load vision_encoder.py in isolation with lightweight torch/PIL stubs."""
    fake_torch = types.ModuleType("torch")
    fake_torch.int16 = "int16"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.inference_mode = lambda: (lambda fn: fn)
    fake_torch.cuda = types.SimpleNamespace(
        synchronize=lambda: None,
        empty_cache=lambda: None,
        memory_allocated=lambda: 0,
    )
    fake_nn = types.ModuleType("torch.nn")
    fake_f = types.ModuleType("torch.nn.functional")
    fake_f.scaled_dot_product_attention = lambda *a, **kw: None
    fake_nn.functional = fake_f
    fake_torch.nn = fake_nn

    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = types.SimpleNamespace(MAX_IMAGE_PIXELS=0)

    fake_ip = types.ModuleType("image_processor")
    fake_ip.__file__ = "image_processor.py"
    fake_vision = types.ModuleType("vision")
    fake_vision.__file__ = "vision.py"
    fake_vision.Aligner = object
    fake_vision.ViT = object

    stubs = {
        "torch": fake_torch,
        "torch.nn": fake_nn,
        "torch.nn.functional": fake_f,
        "PIL": fake_pil,
        "image_processor": fake_ip,
        "vision": fake_vision,
    }
    spec = importlib.util.spec_from_file_location("vision_encoder_under_test", ENCODER_PATH)
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs), patch.object(sys, "argv", ["vision_encoder.py", *argv]), patch.object(sys, "path", sys.path.copy()):
        spec.loader.exec_module(mod)
    return mod


class VisionLruCacheTests(unittest.TestCase):
    def _wire_stubs(self, mod, blob_size=400 << 10, rows=10):
        encode_calls = []
        empty_cache_calls = []
        mod.fetch = lambda rec: rec["raw"]
        mod.measure = lambda raw: (None, _FakeTypes(rows), (1, 1, 2, 4))

        def fake_encode(_patches, _types, grid):
            encode_calls.append(len(encode_calls) + 1)
            payload = bytes([encode_calls[-1] & 0xFF]) * blob_size
            return _FakeSpan(rows, payload), grid

        mod.encode = fake_encode
        mod.torch.cuda.synchronize = lambda: None
        mod.torch.cuda.empty_cache = lambda: empty_cache_calls.append(1)
        return encode_calls, empty_cache_calls

    def test_hit_miss_lru_eviction_and_cuda_skip(self):
        mod = _load_encoder(["--model", str(ENCODER_PATH.parent), "--cache-mib", "1"])
        enc, cuda_flush = self._wire_stubs(mod, blob_size=400 << 10, rows=10)

        # Cold miss -> encodes and flushes CUDA cache
        out1, b1 = mod.handle({"images": [{"raw": b"imgA"}]})
        self.assertEqual(len(enc), 1)
        self.assertEqual(len(cuda_flush), 1)
        self.assertEqual(len(b1), 400 << 10)
        self.assertEqual(mod._cache_bytes, 400 << 10)

        # Repeat -> cache hit, no ViT call, no CUDA flush, identical bytes & hash
        out2, b2 = mod.handle({"images": [{"raw": b"imgA"}]})
        self.assertEqual(len(enc), 1)
        self.assertEqual(len(cuda_flush), 1)
        self.assertEqual(b2, b1)
        self.assertEqual(out2[0]["hash"], out1[0]["hash"])
        self.assertEqual(out2[0]["rows"], 10)

        # Second image fits inside 1 MiB (800 KiB total)
        mod.handle({"images": [{"raw": b"imgB"}]})
        self.assertEqual(len(enc), 2)
        self.assertEqual(mod._cache_bytes, 800 << 10)

        # Touch imgA so imgB becomes LRU; adding imgC (400 KiB) must evict imgB, keeping imgA + imgC
        mod.handle({"images": [{"raw": b"imgA"}]})
        self.assertEqual(len(enc), 2)
        mod.handle({"images": [{"raw": b"imgC"}]})
        self.assertEqual(len(enc), 3)
        self.assertEqual(mod._cache_bytes, 800 << 10)
        self.assertIn(hashlib.sha256(b"imgA").digest(), mod._cache)
        self.assertNotIn(hashlib.sha256(b"imgB").digest(), mod._cache)
        self.assertIn(hashlib.sha256(b"imgC").digest(), mod._cache)

    def test_too_many_rows_enforced_on_cached_entries(self):
        mod = _load_encoder(["--model", str(ENCODER_PATH.parent), "--cache-mib", "1"])
        self._wire_stubs(mod, blob_size=100 << 10, rows=10)

        mod.handle({"images": [{"raw": b"imgA"}, {"raw": b"imgB"}]})
        with self.assertRaises(mod.TooManyRows):
            mod.handle({"images": [{"raw": b"imgA"}, {"raw": b"imgB"}], "max_rows": 15})

    def test_oversized_entry_does_not_exceed_cap_or_evict_cache(self):
        mod = _load_encoder(["--model", str(ENCODER_PATH.parent), "--cache-mib", "1"])
        enc, _ = self._wire_stubs(mod, blob_size=400 << 10, rows=10)

        mod.handle({"images": [{"raw": b"small"}]})
        self.assertEqual(mod._cache_bytes, 400 << 10)

        # Switch stub to return a 2 MiB blob (> 1 MiB cap)
        def huge_encode(_p, _t, grid):
            enc.append(len(enc) + 1)
            return _FakeSpan(10, b"\xaa" * (2 << 20)), grid

        mod.encode = huge_encode
        _, blob = mod.handle({"images": [{"raw": b"huge"}]})
        self.assertEqual(len(blob), 2 << 20)
        # Existing entry retained, oversized entry not cached, byte count unchanged
        self.assertIn(hashlib.sha256(b"small").digest(), mod._cache)
        self.assertNotIn(hashlib.sha256(b"huge").digest(), mod._cache)
        self.assertEqual(mod._cache_bytes, 400 << 10)

    def test_zero_cache_mib_disables_cache(self):
        mod = _load_encoder(["--model", str(ENCODER_PATH.parent), "--cache-mib", "0"])
        enc, _ = self._wire_stubs(mod, blob_size=100 << 10, rows=10)

        mod.handle({"images": [{"raw": b"same"}]})
        mod.handle({"images": [{"raw": b"same"}]})
        self.assertEqual(len(enc), 2)
        self.assertEqual(len(mod._cache), 0)
        self.assertEqual(mod._cache_bytes, 0)

    def test_negative_cache_mib_clamps_to_disabled(self):
        mod = _load_encoder(["--model", str(ENCODER_PATH.parent), "--cache-mib", "-5"])
        self.assertEqual(mod._cache_max_bytes, 0)


    def test_default_disabled_and_idle_clear_and_mixed_batch(self):
        # Default without --cache-mib or env is disabled (0)
        mod0 = _load_encoder(["--model", str(ENCODER_PATH.parent)])
        self.assertEqual(mod0._cache_max_bytes, 0)

        # Mixed hit + miss in one request encodes only the miss and flushes CUDA
        mod = _load_encoder(["--model", str(ENCODER_PATH.parent), "--cache-mib", "1"])
        enc, cuda_flush = self._wire_stubs(mod, blob_size=200 << 10, rows=10)
        mod.handle({"images": [{"raw": b"imgA"}]})
        self.assertEqual((len(enc), len(cuda_flush)), (1, 1))
        out, blob = mod.handle({"images": [{"raw": b"imgA"}, {"raw": b"imgB"}]})
        self.assertEqual((len(enc), len(cuda_flush)), (2, 2))
        self.assertEqual(len(out), 2)
        self.assertEqual(len(blob), 400 << 10)

        # Idle unload clears cached embeddings
        with mod._lock:
            mod._cache_clear()
        self.assertEqual(len(mod._cache), 0)
        self.assertEqual(mod._cache_bytes, 0)


if __name__ == "__main__":
    unittest.main()
