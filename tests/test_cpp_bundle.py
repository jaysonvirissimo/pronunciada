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


def _read(data: bytes) -> dict:
    """name -> (type code, raw bytes) of a bundle."""
    out, i = {}, 16
    for _ in range(struct.unpack_from("<I", data, 12)[0]):
        n = struct.unpack_from("<H", data, i)[0]
        name = data[i + 2:i + 2 + n].decode()
        i += 2 + n
        code, ndim = data[i], data[i + 1]
        i += 2 + 4 * ndim
        off, size = struct.unpack_from("<QQ", data, i)
        i += 16
        out[name] = (code, data[off:off + size])
    return out


def _exporter():
    mod = importlib.util.module_from_spec(_SPEC)
    _SPEC.loader.exec_module(mod)
    return mod


def test_ipa_bundle_has_the_universal_models_and_nothing_of_a_language(tmp_path):
    """--lang ipa (docs/LANGUAGES.md): what Scorer("ipa") loads, read under the config key
    pronunciada.scorer.GENERIC, and none of the per-language data."""
    import json

    import pronunciada
    from pronunciada.scorer import GENERIC

    mod = _exporter()
    mod.build("ipa").write(tmp_path / "ipa.bin")
    data = (tmp_path / "ipa.bin").read_bytes()
    ent = _read(data)
    text = lambda k: ent[k][1].decode()                                # noqa: E731
    f8 = lambda k: float(np.frombuffer(ent[k][1], "<f8")[0])           # noqa: E731
    i4 = lambda k: int(np.frombuffer(ent[k][1], "<i4")[0])             # noqa: E731
    cfg = json.loads((Path(pronunciada.__file__).parent / "data" / "calib" / "config.json").read_text(encoding="utf-8"))
    assert text("meta/lang") == "ipa"
    assert text("model/universal/name") == cfg["universal_sound_model"]
    assert text("model/sentence/name") == cfg["sentence_model"][GENERIC]
    assert text("model/word_score/name") == cfg["word_score_model"][GENERIC]
    assert text("model/word/name") == "word" and text("model/word_reg/name") == "word_reg"
    assert f8("meta/universal_bias") == cfg["bias"][GENERIC] and f8("meta/sound_bias") == cfg["bias"][GENERIC]
    for k in ("meta/tokens", "dist", "omission/coef", "layers/keys", "word_score_proj/W", "pitch/resample_taps"):
        assert k in ent, k
    # nothing fitted to a language
    absent = ("adapter/", "native/", "model/sound/", "model/sound_score/", "model/sound_rank/", "model/char/",
              "prosody/", "prosody_word/", "stress_rel/", "identity/", "lang_id/", "length/", "word_lone/",
              "word_lang/", "word_step/", "nativeness/", "seq/", "sentence_proj/", "sentence_recal/",
              "contrast_word/", "heads/0/", "caps/0/", "carrier/0")
    assert not [k for k in ent if k.startswith(absent)]
    assert i4("caps/count") == 0 and i4("heads/count") == 0 and i4("carrier/count") == 0
    assert i4("meta/word_alternatives") == 0
    assert np.isnan(f8("meta/uncertain_shift"))
    # an alias gives the same file; the same input gives the same bytes
    mod.build("und").write(tmp_path / "und.bin")
    assert (tmp_path / "und.bin").read_bytes() == data


def test_a_core_bundle_reads_its_own_config_keys():
    """The IPA tier's config key must not leak into a core language's bundle."""
    import json

    import pronunciada

    cfg = json.loads((Path(pronunciada.__file__).parent / "data" / "calib" / "config.json").read_text(encoding="utf-8"))
    b = _exporter().build("es")
    ent = {name: data for name, _, _, data in b.entries}
    assert ent["meta/lang"] == b"es"
    assert float(np.frombuffer(ent["meta/universal_bias"], "<f8")[0]) == cfg["bias"]["es"]
    assert ent["model/word_score/name"].decode() == cfg["word_score_model"]["es"]
    assert "adapter/kind" in ent and "native/keys" in ent


def test_an_unknown_language_is_refused():
    import pytest

    with pytest.raises(ValueError, match="unsupported language"):
        _exporter().build("xx")
