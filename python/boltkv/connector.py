"""High-level PyTorch / LLM KV-cache offload connector for boltkv."""

from __future__ import annotations

from typing import Sequence

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from . import BoltKVEngine, StorageBackend, StorageConfig


class BoltKVConnector:
    """Offloads PyTorch KV-cache tensors to local NVMe SSD with predictive prefetching."""

    def __init__(
        self,
        num_layers: int,
        block_bytes: int = 65536,
        ssd_path: str = "./boltkv_cache",
        max_bytes: int = 64 * 1024**3,
        lookahead: int = 1,
        backend: str = "local",
    ) -> None:
        if BoltKVEngine is None:
            raise RuntimeError("boltkv native extension (_boltkv) is not built.")

        cfg = StorageConfig()
        cfg.backend = (
            StorageBackend.RawNvme if backend == "raw_nvme" else StorageBackend.LocalFile
        )
        cfg.ssd_path = ssd_path
        cfg.block_bytes = block_bytes
        cfg.max_bytes = max_bytes

        self.block_bytes = block_bytes
        self.engine = BoltKVEngine(cfg, num_layers=num_layers, lookahead=lookahead)

    def offload_tensor(
        self, seq_id: int, layer_id: int, block_id: int, tensor: "torch.Tensor"
    ) -> bool:
        """Write a contiguous KV tensor block to SSD."""
        if torch is None:
            raise RuntimeError("PyTorch is required for tensor offloading.")
        cpu_view = tensor.detach().to("cpu", non_blocking=False).contiguous().view(torch.uint8)
        return bool(self.engine.put_tensor(seq_id, layer_id, block_id, cpu_view.numpy()))

    def set_heavy_hitters(self, seq_id: int, block_ids: Sequence[int]) -> None:
        """Prioritize heavy-hitter attention blocks during lookahead prefetch."""
        self.engine.set_heavy_hitters(seq_id, list(block_ids))

    def begin_layer(self, seq_id: int, layer_id: int, active_block_ids: Sequence[int]) -> None:
        """Signal start of layer `layer_id` compute to prefetch `layer_id + lookahead`."""
        self.engine.on_layer_compute(seq_id, layer_id, list(active_block_ids))

    def load_prefetched_tensor(
        self,
        seq_id: int,
        layer_id: int,
        block_id: int,
        shape: tuple[int, ...],
        dtype: "torch.dtype",
        device: str = "cuda",
    ) -> "torch.Tensor":
        """Retrieve a prefetched KV block directly into a PyTorch tensor on `device`."""
        if torch is None:
            raise RuntimeError("PyTorch is required for tensor loading.")
        buf = torch.empty(self.block_bytes, dtype=torch.uint8, pin_memory=(device != "cpu"))
        ok = self.engine.take_prefetched_into(seq_id, layer_id, block_id, buf.numpy())
        if not ok:
            ok = self.engine.get_tensor_into(seq_id, layer_id, block_id, buf.numpy())
        if not ok:
            raise KeyError(f"KV block not found: seq={seq_id}, layer={layer_id}, block={block_id}")

        out = buf.view(dtype).reshape(shape)
        return out.to(device, non_blocking=True) if device != "cpu" else out
