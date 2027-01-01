# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Dynamic PIX-paired DCP2 Fused Deterministic Top-512 Merge & Q-Exchange over PCIe P2P.

Zero hardcoded GPU IDs or topologies:
  - Discovers PIX switch siblings via Linux sysfs upstream PCIe bridge path
    and NUMA affinity, matching Helios `ClusterMemoryTopology::discover`.
  - Allocates double-buffered Top-512 staging + double-buffered Q/W exchange
    staging + monotonic control words through `core_storage.peer_storage` so
    Heliopause records and relocates them as `Memory::Peer` in exported Cores.
  - Compiles `dcp_pix_topk_merge.cu` on demand (with SHA-256 content-addressed
    cache and atomic install) or loads a precompiled cubin via CUDA Driver API
    at init time so `cuModuleLoadData` never serializes behind a spinning peer.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Sequence
import weakref

import cuda.bindings.driver as cu
import torch
import torch.distributed as dist

from ._cuda_ipc import CudaRTLibrary


_IPC_ALIGN = 256
_CTRL_BYTES = 256
_Q_CTRL_OFFSET = 64  # ctrl[16..20], separate cacheline from TopK ctrl[0..4]
_K_TOP = 512
_THREADS = 256
# Upper bound per row for [32, 128] bf16 iq (8192B) + [32] fp32/bf16 iw (<=128B)
_DEFAULT_MAX_Q_ROW_BYTES = 32 * 128 * 2 + 32 * 4

_MERGERS: weakref.WeakValueDictionary[int, "PCIeDCPTopKMerge"] = weakref.WeakValueDictionary()
_NEXT_HANDLE = 1


def _align_up(value: int, align: int = _IPC_ALIGN) -> int:
    return (int(value) + align - 1) // align * align


def _cu_check(res: Any, op: str) -> Any:
    if isinstance(res, tuple):
        status = res[0]
        rest = res[1:]
    else:
        status = res
        rest = ()
    if int(status) != 0:
        raise RuntimeError(f"CUDA driver {op} failed with status {status}")
    if len(rest) == 0:
        return None
    if len(rest) == 1:
        return rest[0]
    return rest


def _pci_bus_id(device_id: int) -> str:
    props = torch.cuda.get_device_properties(int(device_id))
    return f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"


def _pcie_switch_parent(pci_bus_id: str) -> str | None:
    norm = pci_bus_id.strip().lower()
    if not norm:
        return None
    sys_path = f"/sys/bus/pci/devices/{norm}"
    if not os.path.exists(sys_path):
        return None
    try:
        resolved = os.path.realpath(sys_path)
        return os.path.dirname(resolved)
    except OSError:
        return None


def _numa_node_for_pci(pci_bus_id: str) -> int:
    norm = pci_bus_id.strip().lower()
    path = f"/sys/bus/pci/devices/{norm}/numa_node"
    try:
        val = int(Path(path).read_text().strip())
        return val if val >= 0 else 0
    except OSError:
        return 0
    except ValueError:
        return 0


def discover_dcp_groups(devices: Sequence[int], dcp_size: int) -> list[list[int]]:
    """Dynamically group local CUDA devices by (numa_id, pcie_switch_parent).

    Matches Rust `ClusterMemoryTopology::discover` deterministically so
    Python export and Helios runtime always agree on PIX pairings and
    `dcp_rank` assignments without any hardcoded GPU IDs.
    """
    dcp_size = max(1, int(dcp_size))
    by_switch: dict[tuple[int, str], list[int]] = {}
    for dev in devices:
        dev_i = int(dev)
        bus = _pci_bus_id(dev_i)
        nid = _numa_node_for_pci(bus)
        parent = _pcie_switch_parent(bus) or f"numa_{nid}"
        by_switch.setdefault((nid, parent), []).append(dev_i)

    ordered: list[int] = []
    for key in sorted(by_switch.keys()):
        ordered.extend(sorted(by_switch[key]))

    if dcp_size > 1 and len(ordered) % dcp_size == 0:
        return [ordered[i : i + dcp_size] for i in range(0, len(ordered), dcp_size)]
    return [[d] for d in ordered]


def _default_cubin_path() -> Path:
    return Path(__file__).resolve().with_name("dcp_pix_topk_merge.cubin")


def _default_cu_path() -> Path:
    return Path(__file__).resolve().with_name("dcp_pix_topk_merge.cu")


def _cubin_cache_path(cu_path: Path, arch: str) -> Path:
    digest = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:16]
    cache_root = os.environ.get("FLASHINFER_CACHE_DIR")
    if cache_root:
        base = Path(cache_root)
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        base = Path(xdg) / "flashinfer" if xdg else Path.home() / ".cache" / "flashinfer"
    return base / "b12x" / f"dcp_pix_topk_merge_{arch}_{digest}.cubin"


def _find_nvcc() -> str:
    env_nvcc = os.environ.get("NVCC")
    if env_nvcc and Path(env_nvcc).is_file():
        return env_nvcc
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home:
        cand = Path(cuda_home) / "bin" / "nvcc"
        if cand.is_file():
            return str(cand)
    found = shutil.which("nvcc")
    if found:
        return found
    default = Path("/usr/local/cuda/bin/nvcc")
    if default.is_file():
        return str(default)
    raise FileNotFoundError(
        "nvcc not found; install CUDA toolkit or set NVCC/CUDA_HOME to compile dcp_pix_topk_merge.cu"
    )


def _cu_sha256(cu_path: Path) -> str:
    return hashlib.sha256(cu_path.read_bytes()).hexdigest()


def _cubin_meta_path(cubin_path: Path) -> Path:
    return cubin_path.with_suffix(cubin_path.suffix + ".meta")


def _resolve_target_arch(arch: str | None, device: torch.device | int | None) -> str:
    if arch is not None:
        return arch.strip()
    if device is not None and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(device)
        return f"sm_{major}{minor}"
    return os.environ.get("FLASHINFER_DCP_CUDA_ARCH", "sm_89").strip()


def ensure_dcp_pix_cubin(
    *,
    arch: str | None = None,
    device: torch.device | int | None = None,
    output_path: str | Path | None = None,
) -> Path:
    """Return a compiled `dcp_pix_topk_merge.cubin`, compiling from `.cu` on cache miss."""
    arch = _resolve_target_arch(arch, device)

    cu_path = _default_cu_path()
    if not cu_path.is_file():
        raise FileNotFoundError(f"missing DCP2 merge CUDA source: {cu_path}")

    cu_digest = _cu_sha256(cu_path)
    expected_meta = f"{arch}:{cu_digest}\n"

    target = Path(output_path) if output_path is not None else _cubin_cache_path(cu_path, arch)
    meta_path = _cubin_meta_path(target)
    if target.is_file() and target.stat().st_size > 0:
        if output_path is None:
            return target
        if meta_path.is_file() and meta_path.read_text(encoding="utf-8") == expected_meta:
            return target

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    nvcc = _find_nvcc()
    cmd = [nvcc, "--cubin", f"-arch={arch}", "-O3", str(cu_path), "-o", str(tmp_path)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        os.replace(tmp_path, target)
        if output_path is not None:
            meta_path.write_text(expected_meta, encoding="utf-8")
    except subprocess.CalledProcessError as exc:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"failed to compile {cu_path} with {' '.join(cmd)}: {exc.stderr or exc.stdout}"
        ) from exc
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def _resolve_cubin_bytes(device: torch.device, cubin_path: str | Path | None) -> bytes:
    if cubin_path is not None:
        path = Path(cubin_path)
        if not path.is_file():
            raise FileNotFoundError(f"missing DCP2 merge cubin: {path}")
        return path.read_bytes()

    cu_path = _default_cu_path()
    bundled = _default_cubin_path()
    if bundled.is_file() and bundled.stat().st_size > 0 and cu_path.is_file():
        target_arch = _resolve_target_arch(None, device)
        expected_meta = f"{target_arch}:{_cu_sha256(cu_path)}\n"
        meta_path = _cubin_meta_path(bundled)
        if meta_path.is_file() and meta_path.read_text(encoding="utf-8") == expected_meta:
            return bundled.read_bytes()

    compiled = ensure_dcp_pix_cubin(device=device)
    return compiled.read_bytes()


def _zero_cuda_ptr(ptr: int, nbytes: int, device: torch.device) -> None:
    storage = torch._C._construct_storage_from_data_pointer(int(ptr), device, int(nbytes))
    t = torch._C._construct_CUDA_Tensor_From_Storage_And_Metadata(
        {"dtype": torch.uint8, "size": (int(nbytes),), "stride": (1,), "storage_offset": 0},
        storage,
    )
    t.zero_()


@torch.library.custom_op("flare::dcp2_pix_topk_merge", mutates_args=("out_indices",))
def _dcp2_pix_topk_merge_op(
    local_indices: torch.Tensor,
    local_scores: torch.Tensor,
    shard_lengths: torch.Tensor | None,
    out_indices: torch.Tensor,
    page_size: int,
    handle: int,
) -> None:
    merger = _MERGERS.get(int(handle))
    if merger is None:
        raise RuntimeError(f"PCIeDCPTopKMerge handle {handle} is no longer live")
    merger.launch(local_indices, local_scores, shard_lengths, out_indices, page_size=int(page_size))


@_dcp2_pix_topk_merge_op.register_fake
def _dcp2_pix_topk_merge_fake(
    local_indices: torch.Tensor,
    local_scores: torch.Tensor,
    shard_lengths: torch.Tensor | None,
    out_indices: torch.Tensor,
    page_size: int,
    handle: int,
) -> None:
    pass


@torch.library.custom_op("flare::dcp2_pix_q_exchange", mutates_args=("out_iq", "out_iw"))
def _dcp2_pix_q_exchange_op(
    iq_sh: torch.Tensor,
    iw_sh: torch.Tensor,
    out_iq: torch.Tensor,
    out_iw: torch.Tensor,
    handle: int,
) -> None:
    merger = _MERGERS.get(int(handle))
    if merger is None:
        raise RuntimeError(f"PCIeDCPTopKMerge handle {handle} is no longer live")
    merger.launch_q_exchange(iq_sh, iw_sh, out_iq, out_iw)


@_dcp2_pix_q_exchange_op.register_fake
def _dcp2_pix_q_exchange_fake(
    iq_sh: torch.Tensor,
    iw_sh: torch.Tensor,
    out_iq: torch.Tensor,
    out_iw: torch.Tensor,
    handle: int,
) -> None:
    pass


class PCIeDCPTopKMerge:
    """Two-kernel deadlock-free PIX Top-512 merge and Q-exchange over peer-mapped PCIe IPC storage."""

    def __init__(
        self,
        *,
        device: torch.device | int,
        dcp_size: int,
        dcp_rank: int,
        peer_device: int,
        pair_ranks: tuple[int, int],
        max_rows: int,
        max_q_rows: int,
        max_q_row_bytes: int,
        local_ptr: int,
        peer_ptr: int,
        slab_bytes: int,
        own_offset: int,
        stage0_offset: int,
        stage1_offset: int,
        q_stage0_offset: int,
        q_stage1_offset: int,
        ipc: Any = None,
        cudart: CudaRTLibrary | None = None,
        cubin_path: str | Path | None = None,
    ) -> None:
        global _NEXT_HANDLE
        if int(dcp_size) != 2:
            raise ValueError(f"PCIeDCPTopKMerge currently supports dcp_size=2, got {dcp_size}")
        self.device = torch.device(device)
        self.dcp_size = int(dcp_size)
        self.dcp_rank = int(dcp_rank)
        self.peer_device = int(peer_device)
        self.pair_ranks = (int(pair_ranks[0]), int(pair_ranks[1]))
        self.max_rows = int(max_rows)
        self.max_q_rows = int(max_q_rows)
        self.max_q_row_bytes = int(max_q_row_bytes)
        self.local_ptr = int(local_ptr)
        self.peer_ptr = int(peer_ptr)
        self.slab_bytes = int(slab_bytes)
        self.local_ctrl = self.local_ptr
        self.peer_ctrl = self.peer_ptr
        self.local_q_ctrl = self.local_ptr + _Q_CTRL_OFFSET
        self.peer_q_ctrl = self.peer_ptr + _Q_CTRL_OFFSET
        self.local_own = self.local_ptr + int(own_offset)
        self.local_stage0 = self.local_ptr + int(stage0_offset)
        self.local_stage1 = self.local_ptr + int(stage1_offset)
        self.peer_stage0 = self.peer_ptr + int(stage0_offset)
        self.peer_stage1 = self.peer_ptr + int(stage1_offset)
        self.local_q_stage0 = self.local_ptr + int(q_stage0_offset)
        self.local_q_stage1 = self.local_ptr + int(q_stage1_offset)
        self.peer_q_stage0 = self.peer_ptr + int(q_stage0_offset)
        self.peer_q_stage1 = self.peer_ptr + int(q_stage1_offset)
        self._ipc = ipc
        self._cudart = cudart
        self._closed = False

        cubin_bytes = _resolve_cubin_bytes(self.device, cubin_path)
        with torch.cuda.device(self.device):
            self._module = _cu_check(cu.cuModuleLoadData(cubin_bytes), "cuModuleLoadData")
            self._fn_pack = _cu_check(
                cu.cuModuleGetFunction(self._module, b"dcp2_pix_topk_pack_and_signal"),
                "cuModuleGetFunction(pack)",
            )
            self._fn_merge = _cu_check(
                cu.cuModuleGetFunction(self._module, b"dcp2_pix_topk_wait_and_merge"),
                "cuModuleGetFunction(merge)",
            )
            self._fn_q_pack = _cu_check(
                cu.cuModuleGetFunction(self._module, b"dcp2_pix_q_pack_and_signal"),
                "cuModuleGetFunction(q_pack)",
            )
            self._fn_q_gather = _cu_check(
                cu.cuModuleGetFunction(self._module, b"dcp2_pix_q_wait_and_gather"),
                "cuModuleGetFunction(q_gather)",
            )

        self.handle = _NEXT_HANDLE
        _NEXT_HANDLE += 1
        _MERGERS[self.handle] = self

    @classmethod
    def from_world_group(
        cls,
        world_group: Any,
        devices: Sequence[int],
        rank: int,
        device: torch.device | int,
        *,
        dcp_size: int = 2,
        max_rows: int = 2048,
        max_q_rows: int = 512,
        max_q_row_bytes: int = _DEFAULT_MAX_Q_ROW_BYTES,
        ipc: Any = None,
        cubin_path: str | Path | None = None,
    ) -> "PCIeDCPTopKMerge":
        if int(dcp_size) != 2:
            raise ValueError(f"PCIeDCPTopKMerge requires dcp_size=2, got {dcp_size}")
        dev_list = [int(d) for d in devices]
        if len(dev_list) % dcp_size != 0:
            raise ValueError(f"world size {len(dev_list)} must be divisible by dcp_size={dcp_size}")
        groups = discover_dcp_groups(dev_list, dcp_size)
        my_dev = dev_list[int(rank)]
        dev_to_rank = {d: r for r, d in enumerate(dev_list)}
        my_group = next((g for g in groups if my_dev in g), None)
        if my_group is None or len(my_group) != 2:
            raise RuntimeError(f"failed to pair device {my_dev} in DCP groups {groups}")
        dcp_rank = my_group.index(my_dev)
        peer_dev = my_group[1 - dcp_rank]
        peer_global_rank = dev_to_rank[peer_dev]
        pair_ranks = (dev_to_rank[my_group[0]], dev_to_rank[my_group[1]])

        slot_bytes = _align_up(int(max_rows) * _K_TOP * 8, _IPC_ALIGN)
        q_row_aligned = _align_up(int(max_q_row_bytes), 16)
        q_slot_bytes = _align_up(max(1, int(max_q_rows)) * q_row_aligned, _IPC_ALIGN)
        own_offset = _align_up(_CTRL_BYTES, _IPC_ALIGN)
        stage0_offset = own_offset + slot_bytes
        stage1_offset = stage0_offset + slot_bytes
        q_stage0_offset = stage1_offset + slot_bytes
        q_stage1_offset = q_stage0_offset + q_slot_bytes
        slab_bytes = q_stage1_offset + q_slot_bytes

        dev_obj = torch.device(device)
        with torch.cuda.device(dev_obj):
            cudart = None if ipc is not None else CudaRTLibrary()
            alloc = ipc if ipc is not None else cudart
            local_ptr = int(alloc.cudaMalloc(slab_bytes))
            _zero_cuda_ptr(local_ptr, slab_bytes, dev_obj)
            torch.cuda.synchronize(dev_obj)
            local_handle = alloc.cudaIpcGetMemHandleBytes(local_ptr)
            all_handles: list[Any] = [None] * len(dev_list)
            dist.all_gather_object(all_handles, local_handle, group=world_group)
            peer_ptr = int(alloc.cudaIpcOpenMemHandleBytes(all_handles[peer_global_rank]))
            dist.barrier(group=world_group)

        return cls(
            device=dev_obj,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
            peer_device=peer_dev,
            pair_ranks=pair_ranks,
            max_rows=max_rows,
            max_q_rows=max_q_rows,
            max_q_row_bytes=q_row_aligned,
            local_ptr=local_ptr,
            peer_ptr=peer_ptr,
            slab_bytes=slab_bytes,
            own_offset=own_offset,
            stage0_offset=stage0_offset,
            stage1_offset=stage1_offset,
            q_stage0_offset=q_stage0_offset,
            q_stage1_offset=q_stage1_offset,
            ipc=ipc,
            cudart=cudart,
            cubin_path=cubin_path,
        )

    def reset_ctrl(self) -> None:
        """Zero monotonic step/ready/done control words (both TopK and Q-exchange) before capture."""
        if self._closed:
            return
        with torch.cuda.device(self.device):
            _zero_cuda_ptr(self.local_ctrl, _CTRL_BYTES, self.device)
            torch.cuda.synchronize(self.device)

    def launch(
        self,
        local_indices: torch.Tensor,
        local_scores: torch.Tensor,
        shard_lengths: torch.Tensor | None,
        out_indices: torch.Tensor,
        *,
        page_size: int,
    ) -> None:
        if self._closed:
            raise RuntimeError("PCIeDCPTopKMerge is closed")
        rows = int(local_indices.shape[0])
        if rows <= 0:
            return
        if rows > self.max_rows:
            raise ValueError(f"DCP2 merge rows {rows} exceeds configured max_rows {self.max_rows}")
        if not (local_indices.is_contiguous() and local_scores.is_contiguous() and out_indices.is_contiguous()):
            raise ValueError("DCP2 merge requires contiguous [rows, 512] tensors")
        slen_ptr = 0 if shard_lengths is None else int(shard_lengths.data_ptr())
        stream_ptr = int(torch.cuda.current_stream(self.device).cuda_stream)

        a_idx = ctypes.c_uint64(int(local_indices.data_ptr()))
        a_scr = ctypes.c_uint64(int(local_scores.data_ptr()))
        a_len = ctypes.c_uint64(slen_ptr)
        a_own = ctypes.c_uint64(self.local_own)
        a_ps0 = ctypes.c_uint64(self.peer_stage0)
        a_ps1 = ctypes.c_uint64(self.peer_stage1)
        a_lc = ctypes.c_uint64(self.local_ctrl)
        a_pc = ctypes.c_uint64(self.peer_ctrl)
        a_rows = ctypes.c_int32(rows)
        a_ps = ctypes.c_int32(int(page_size))
        a_rank = ctypes.c_int32(self.dcp_rank)
        pack_params = (ctypes.c_void_p * 11)(
            ctypes.addressof(a_idx),
            ctypes.addressof(a_scr),
            ctypes.addressof(a_len),
            ctypes.addressof(a_own),
            ctypes.addressof(a_ps0),
            ctypes.addressof(a_ps1),
            ctypes.addressof(a_lc),
            ctypes.addressof(a_pc),
            ctypes.addressof(a_rows),
            ctypes.addressof(a_ps),
            ctypes.addressof(a_rank),
        )
        _cu_check(
            cu.cuLaunchKernel(
                self._fn_pack,
                rows, 1, 1,
                _THREADS, 1, 1,
                0,
                stream_ptr,
                ctypes.addressof(pack_params),
                0,
            ),
            "cuLaunchKernel(dcp2_pix_topk_pack_and_signal)",
        )

        a_ls0 = ctypes.c_uint64(self.local_stage0)
        a_ls1 = ctypes.c_uint64(self.local_stage1)
        a_out = ctypes.c_uint64(int(out_indices.data_ptr()))
        merge_params = (ctypes.c_void_p * 7)(
            ctypes.addressof(a_own),
            ctypes.addressof(a_ls0),
            ctypes.addressof(a_ls1),
            ctypes.addressof(a_lc),
            ctypes.addressof(a_pc),
            ctypes.addressof(a_out),
            ctypes.addressof(a_rows),
        )
        _cu_check(
            cu.cuLaunchKernel(
                self._fn_merge,
                rows, 1, 1,
                _THREADS, 1, 1,
                0,
                stream_ptr,
                ctypes.addressof(merge_params),
                0,
            ),
            "cuLaunchKernel(dcp2_pix_topk_wait_and_merge)",
        )

    def launch_q_exchange(
        self,
        iq_sh: torch.Tensor,
        iw_sh: torch.Tensor,
        out_iq: torch.Tensor,
        out_iw: torch.Tensor,
    ) -> None:
        if self._closed:
            raise RuntimeError("PCIeDCPTopKMerge is closed")
        rows = int(iq_sh.shape[0])
        if rows <= 0:
            return
        if rows > self.max_q_rows:
            raise ValueError(f"DCP2 Q-exchange rows {rows} exceeds configured max_q_rows {self.max_q_rows}")
        if (
            int(iw_sh.shape[0]) != rows
            or int(out_iq.shape[0]) != rows * self.dcp_size
            or int(out_iw.shape[0]) != rows * self.dcp_size
        ):
            raise ValueError("DCP2 Q-exchange row count mismatch between inputs and outputs")
        if not (
            iq_sh.is_contiguous()
            and iw_sh.is_contiguous()
            and out_iq.is_contiguous()
            and out_iw.is_contiguous()
        ):
            raise ValueError("DCP2 Q-exchange requires contiguous tensors")
        iq_row_bytes = (iq_sh.numel() // rows) * iq_sh.element_size()
        iw_row_bytes = (iw_sh.numel() // rows) * iw_sh.element_size()
        if (iq_row_bytes % 16) != 0 or (iw_row_bytes % 16) != 0:
            raise ValueError(
                f"DCP2 Q-exchange row byte sizes must be 16B-aligned, got iq={iq_row_bytes}, iw={iw_row_bytes}"
            )
        if iq_row_bytes + iw_row_bytes > self.max_q_row_bytes:
            raise ValueError(
                f"DCP2 Q-exchange row bytes {iq_row_bytes + iw_row_bytes} exceeds max_q_row_bytes {self.max_q_row_bytes}"
            )
        iq_row_u4 = iq_row_bytes // 16
        iw_row_u4 = iw_row_bytes // 16
        stream_ptr = int(torch.cuda.current_stream(self.device).cuda_stream)

        a_iq = ctypes.c_uint64(int(iq_sh.data_ptr()))
        a_iw = ctypes.c_uint64(int(iw_sh.data_ptr()))
        a_pqs0 = ctypes.c_uint64(self.peer_q_stage0)
        a_pqs1 = ctypes.c_uint64(self.peer_q_stage1)
        a_oiq = ctypes.c_uint64(int(out_iq.data_ptr()))
        a_oiw = ctypes.c_uint64(int(out_iw.data_ptr()))
        a_lqc = ctypes.c_uint64(self.local_q_ctrl)
        a_pqc = ctypes.c_uint64(self.peer_q_ctrl)
        a_rows = ctypes.c_int32(rows)
        a_iqu4 = ctypes.c_int32(iq_row_u4)
        a_iwu4 = ctypes.c_int32(iw_row_u4)
        a_rank = ctypes.c_int32(self.dcp_rank)
        q_pack_params = (ctypes.c_void_p * 12)(
            ctypes.addressof(a_iq),
            ctypes.addressof(a_iw),
            ctypes.addressof(a_pqs0),
            ctypes.addressof(a_pqs1),
            ctypes.addressof(a_oiq),
            ctypes.addressof(a_oiw),
            ctypes.addressof(a_lqc),
            ctypes.addressof(a_pqc),
            ctypes.addressof(a_rows),
            ctypes.addressof(a_iqu4),
            ctypes.addressof(a_iwu4),
            ctypes.addressof(a_rank),
        )
        _cu_check(
            cu.cuLaunchKernel(
                self._fn_q_pack,
                rows, 1, 1,
                _THREADS, 1, 1,
                0,
                stream_ptr,
                ctypes.addressof(q_pack_params),
                0,
            ),
            "cuLaunchKernel(dcp2_pix_q_pack_and_signal)",
        )

        a_lqs0 = ctypes.c_uint64(self.local_q_stage0)
        a_lqs1 = ctypes.c_uint64(self.local_q_stage1)
        q_gather_params = (ctypes.c_void_p * 10)(
            ctypes.addressof(a_lqs0),
            ctypes.addressof(a_lqs1),
            ctypes.addressof(a_lqc),
            ctypes.addressof(a_pqc),
            ctypes.addressof(a_oiq),
            ctypes.addressof(a_oiw),
            ctypes.addressof(a_rows),
            ctypes.addressof(a_iqu4),
            ctypes.addressof(a_iwu4),
            ctypes.addressof(a_rank),
        )
        _cu_check(
            cu.cuLaunchKernel(
                self._fn_q_gather,
                rows, 1, 1,
                _THREADS, 1, 1,
                0,
                stream_ptr,
                ctypes.addressof(q_gather_params),
                0,
            ),
            "cuLaunchKernel(dcp2_pix_q_wait_and_gather)",
        )

    def exchange_q(
        self,
        iq_sh: torch.Tensor,
        iw_sh: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        iq_c = iq_sh.contiguous()
        iw_c = iw_sh.contiguous()
        out_iq = torch.empty((iq_c.shape[0] * self.dcp_size, *iq_c.shape[1:]), dtype=iq_c.dtype, device=iq_c.device)
        out_iw = torch.empty((iw_c.shape[0] * self.dcp_size, *iw_c.shape[1:]), dtype=iw_c.dtype, device=iw_c.device)
        torch.ops.flare.dcp2_pix_q_exchange(iq_c, iw_c, out_iq, out_iw, self.handle)
        return out_iq, out_iw

    def __getstate__(self) -> dict[str, Any]:
        # Strictly rank-invariant state so cross-rank forward_metadata matches identically.
        return {
            "handle": int(self.handle),
            "dcp_size": int(self.dcp_size),
            "max_rows": int(self.max_rows),
            "max_q_rows": int(self.max_q_rows),
            "_closed": True,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._module = None
        self._fn_pack = None
        self._fn_merge = None
        self._fn_q_pack = None
        self._fn_q_gather = None
        self._ipc = None
        self._cudart = None

    def __call__(
        self,
        local_indices: torch.Tensor,
        local_scores: torch.Tensor,
        shard_lengths: torch.Tensor | None,
        out_indices: torch.Tensor,
        *,
        page_size: int,
    ) -> torch.Tensor:
        torch.ops.flare.dcp2_pix_topk_merge(
            local_indices,
            local_scores,
            shard_lengths,
            out_indices,
            int(page_size),
            self.handle,
        )
        return out_indices

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _MERGERS.pop(self.handle, None)
        with torch.cuda.device(self.device):
            alloc = self._ipc if self._ipc is not None else self._cudart
            if alloc is not None:
                alloc.cudaIpcCloseMemHandle(self.peer_ptr)
                alloc.cudaFree(self.local_ptr)
            if self._module is not None:
                try:
                    cu.cuModuleUnload(self._module)
                except Exception:
                    pass
                self._module = None
