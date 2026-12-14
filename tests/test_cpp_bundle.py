"""The language bundle of the C++ core ends with a checksum of the file (scripts/export_cpp_bundle.py;
read by cpp/pronunciada/csrc/pronunciation-bundle.cc)."""
import importlib.util
import struct
import zlib
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "export_cpp_bundle", Path(__file__).resolve().parents[1] / "scripts" / "export_cpp_bundle.py")


def _entries(data: bytes) -> dict:
    assert data[:8] == b"PRNCBNDL" and struct.unpack_from("<I", data, 8)[0] == 1
    out, i = {}, 16
    for _ in range(struct.unpack_from("<I", data, 12)[0]):
        n = struct.unpack_from("<H", data, i)[0]
        name = data[i + 2:i + 2 + n].decode()
        i += 2 + n
        ndim = data[i + 1]
        i += 2 + 4 * ndim
        out[name] = struct.unpack_from("<QQ", data, i)
        i += 16
    return out


def test_bundle_ends_with_a_checksum_of_the_file(tmp_path):
    mod = importlib.util.module_from_spec(_SPEC)
    _SPEC.loader.exec_module(mod)
    b = mod.Bundle()
    b.text("meta/lang", "en")
    b.array("x/values", np.arange(7, dtype=np.float32))
    b.scalar("x/one", 1.0)
    b.write(tmp_path / "t.bin")
    data = (tmp_path / "t.bin").read_bytes()
    ent = _entries(data)
    assert list(ent)[-1] == "meta/checksum" and ent["meta/checksum"][1] == 4
    at = ent["meta/checksum"][0]
    stored = struct.unpack_from("<I", data, at)[0]
    assert stored == zlib.crc32(data[:at] + b"\0" * 4 + data[at + 4:]) & 0xFFFFFFFF
    # any other byte changes it
    off = ent["x/values"][0]
    damaged = data[:off] + bytes([data[off] ^ 1]) + data[off + 1:]
    assert stored != zlib.crc32(damaged[:at] + b"\0" * 4 + damaged[at + 4:]) & 0xFFFFFFFF
    # writing twice gives the same file (no second checksum entry)
    b.write(tmp_path / "u.bin")
    assert (tmp_path / "u.bin").read_bytes() == data
