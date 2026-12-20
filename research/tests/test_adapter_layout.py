"""Verify layout checks fail on truncated or mismatched model data."""

import json
from pathlib import Path
import struct

import pytest

from research.tests.check_adapter_shapes import layout, check_shapes


def test_header_can_span_a_prefix_without_loading_the_weight_body():
    table = {
        "w": {"dtype": "BF16", "shape": [5, 8], "data_offsets": [0, 80]},
        "b": {"dtype": "BF16", "shape": [5], "data_offsets": [80, 90]},
    }

    def prefix():
        raw = json.dumps(table).encode()
        return struct.pack("<Q", len(raw)) + raw

    block = prefix()
    tensors = layout(block, len(block) + 90)
    check_shapes(tensors, {"w": [5, 8], "b": [5]}, "BF16")
    with pytest.raises(ValueError, match="names"):
        check_shapes(tensors, {"w": [5, 8]}, "BF16")
    with pytest.raises(ValueError, match="Incompatible"):
        check_shapes(tensors, {"w": [8, 5], "b": [5]}, "BF16")
    with pytest.raises(ValueError, match="size"):
        layout(block, len(block) + 89)
    with pytest.raises(ValueError, match="Incomplete"):
        layout(block[:-1], len(block) + 90)
    table["b"]["data_offsets"] = [78, 88]
    with pytest.raises(ValueError, match="range"):
        layout(prefix(), len(prefix()) + 88)


@pytest.mark.parametrize("name,n", [("0.5B", 24), ("1.5B", 16), ("topics", 16)])
def test_all_published_adapter_tensors(name, n):
    path = Path(__file__).resolve().parents[1] / "models" / name
    raw = (path / "adapter_model.safetensors").read_bytes()
    contents = layout(raw, len(raw))
    assert len(contents) == n
    assert all(v["dtype"] == "F32" for v in contents.values())
