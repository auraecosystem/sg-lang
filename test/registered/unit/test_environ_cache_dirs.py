"""Tests for routing third-party JIT caches under SGLANG_CACHE_DIR.

`_redirect_third_party_caches` runs as an import-time side effect, so these
call it directly against a controlled environment instead of re-importing the
module.
"""

import os
import unittest
from unittest import mock

from sglang.srt.environ import _redirect_third_party_caches, envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

REDIRECTED_KEYS = (
    "TRITON_CACHE_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "CUDA_CACHE_PATH",
    "FLASHINFER_WORKSPACE_BASE",
)


class TestThirdPartyCacheRedirect(CustomTestCase):
    def _run_with_clean_env(self, cache_dir, preset=None):
        env = {k: v for k, v in os.environ.items() if k not in REDIRECTED_KEYS}
        env.update(preset or {})
        env["SGLANG_CACHE_DIR"] = cache_dir
        with mock.patch.dict(os.environ, env, clear=True):
            _redirect_third_party_caches()
            return {k: os.environ.get(k) for k in REDIRECTED_KEYS}

    def test_unset_keys_are_filled_under_cache_dir(self):
        result = self._run_with_clean_env("/tmp/sgl-home")
        self.assertEqual(result["TRITON_CACHE_DIR"], "/tmp/sgl-home/triton")
        self.assertEqual(result["TORCHINDUCTOR_CACHE_DIR"], "/tmp/sgl-home/inductor")
        self.assertEqual(result["CUDA_CACHE_PATH"], "/tmp/sgl-home/nv")
        # FlashInfer appends ".cache/flashinfer" to this value itself, so
        # handing it a subdirectory would bury the cache one level too deep.
        self.assertEqual(result["FLASHINFER_WORKSPACE_BASE"], "/tmp/sgl-home")

    def test_user_set_values_are_never_overwritten(self):
        result = self._run_with_clean_env(
            "/tmp/sgl-home",
            preset={
                "TRITON_CACHE_DIR": "/custom/triton",
                "FLASHINFER_WORKSPACE_BASE": "/custom/fi",
            },
        )
        self.assertEqual(result["TRITON_CACHE_DIR"], "/custom/triton")
        self.assertEqual(result["FLASHINFER_WORKSPACE_BASE"], "/custom/fi")
        # Keys the user did not set still get the default.
        self.assertEqual(result["CUDA_CACHE_PATH"], "/tmp/sgl-home/nv")

    def test_redirects_exactly_the_known_keys(self):
        # A key added to _redirect_third_party_caches without being listed
        # here gets no coverage, and _run_with_clean_env stops isolating it
        # from whatever the developer has set.
        env = {k: v for k, v in os.environ.items() if k not in REDIRECTED_KEYS}
        env["SGLANG_CACHE_DIR"] = "/tmp/sgl-home"
        with mock.patch.dict(os.environ, env, clear=True):
            before = set(os.environ)
            _redirect_third_party_caches()
            added = set(os.environ) - before
        self.assertEqual(added, set(REDIRECTED_KEYS))

    def test_cache_dir_is_expanded(self):
        result = self._run_with_clean_env("~/sgl-home")
        self.assertTrue(result["CUDA_CACHE_PATH"].startswith(os.path.expanduser("~")))
        self.assertNotIn("~", result["CUDA_CACHE_PATH"])


class TestDeepGemmCacheDefault(CustomTestCase):
    def test_default_resolves_lazily_against_cache_dir(self):
        # Freezing the default at class-definition time would leave the second
        # override reading the first one's value.
        with envs.SGLANG_CACHE_DIR.override("/tmp/a"):
            self.assertEqual(envs.SGLANG_DG_CACHE_DIR.get(), "/tmp/a/deep_gemm")
        with envs.SGLANG_CACHE_DIR.override("/tmp/b"):
            self.assertEqual(envs.SGLANG_DG_CACHE_DIR.get(), "/tmp/b/deep_gemm")

    def test_explicit_value_wins(self):
        with envs.SGLANG_CACHE_DIR.override(
            "/tmp/sgl-home"
        ), envs.SGLANG_DG_CACHE_DIR.override("/custom/dg"):
            self.assertEqual(envs.SGLANG_DG_CACHE_DIR.get(), "/custom/dg")


if __name__ == "__main__":
    unittest.main()
