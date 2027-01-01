# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU contract tests for PIX-paired DCP2 topology discovery and cubin caching."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types


def _load_pcie_dcp_pix_merge():
    """Import pcie_dcp_pix_merge without requiring a live CUDA driver on CPU CI."""
    mod_path = (
        Path(__file__).resolve().parents[4]
        / "flashinfer"
        / "experimental"
        / "b12x"
        / "comm"
        / "pcie"
        / "pcie_dcp_pix_merge.py"
    )
    if "torch" not in sys.modules:
        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = object
        fake_torch.device = lambda d: d
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            get_device_properties=lambda _d: None,
        )
        fake_torch.distributed = types.SimpleNamespace()

        def _custom_op(_name, mutates_args=()):
            def _dec(fn):
                fn.register_fake = lambda fake_fn: fake_fn
                return fn

            return _dec

        fake_torch.library = types.SimpleNamespace(custom_op=_custom_op)
        sys.modules["torch"] = fake_torch
        sys.modules["torch.distributed"] = fake_torch.distributed

    if "cuda" not in sys.modules:
        fake_cuda = types.ModuleType("cuda")
        fake_bindings = types.ModuleType("cuda.bindings")
        fake_driver = types.ModuleType("cuda.bindings.driver")
        sys.modules["cuda"] = fake_cuda
        sys.modules["cuda.bindings"] = fake_bindings
        sys.modules["cuda.bindings.driver"] = fake_driver

    pkg_name = "_b12x_test_pcie_pkg"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(mod_path.parent)]
    sys.modules[pkg_name] = pkg
    fake_ipc = types.ModuleType(f"{pkg_name}._cuda_ipc")
    fake_ipc.CudaRTLibrary = object
    sys.modules[f"{pkg_name}._cuda_ipc"] = fake_ipc

    spec = importlib.util.spec_from_file_location(f"{pkg_name}.pcie_dcp_pix_merge", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_discover_dcp_groups_pairs_pix_siblings(monkeypatch):
    mod = _load_pcie_dcp_pix_merge()
    fake_bus = {i: f"0000:{0x10 + i:02x}:00.0" for i in range(8)}
    fake_numa = {fake_bus[i]: (0 if i < 4 else 1) for i in range(8)}
    fake_switch = {fake_bus[i]: f"/sys/devices/pci/sw{i // 2}" for i in range(8)}

    monkeypatch.setattr(mod, "_pci_bus_id", lambda d: fake_bus[d])
    monkeypatch.setattr(mod, "_numa_node_for_pci", lambda b: fake_numa[b])
    monkeypatch.setattr(mod, "_pcie_switch_parent", lambda b: fake_switch[b])

    groups = mod.discover_dcp_groups([7, 5, 3, 1, 6, 4, 2, 0], dcp_size=2)
    assert groups == [[0, 1], [2, 3], [4, 5], [6, 7]]
    assert mod.discover_dcp_groups([0, 1, 2, 3], dcp_size=1) == [[0], [1], [2], [3]]


def test_cubin_source_and_cache_path_deterministic(monkeypatch, tmp_path):
    mod = _load_pcie_dcp_pix_merge()
    cu_path = mod._default_cu_path()
    assert cu_path.is_file()
    source = cu_path.read_text(encoding="utf-8")
    for kernel in (
        "dcp2_pix_topk_pack_and_signal",
        "dcp2_pix_topk_wait_and_merge",
        "dcp2_pix_q_pack_and_signal",
        "dcp2_pix_q_wait_and_gather",
    ):
        assert kernel in source

    monkeypatch.setenv("FLASHINFER_CACHE_DIR", str(tmp_path))
    p1 = mod._cubin_cache_path(cu_path, "sm_89")
    p2 = mod._cubin_cache_path(cu_path, "sm_89")
    p3 = mod._cubin_cache_path(cu_path, "sm_90")
    assert p1 == p2
    assert p1 != p3
    assert p1.parent == tmp_path / "b12x"
