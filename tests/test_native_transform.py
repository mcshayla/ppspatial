"""Plain C ABI shared-library tests for the Rotation quaternion kernels.

Like tests/test_native_distance.py, but for the ``_transform`` kernels, whose
outputs are arrays (length-4 quaternions, length-3 vectors) rather than
scalars. Each compiled ``pp_*`` result is checked against the interpreted
kernel, proving the two execution modes agree.

C ABI (from the generated header)::

    void pp_compose(__pp_array* a, __pp_array* b, __pp_array* out, int64 q);
    void pp_inverse(__pp_array* q, __pp_array* out, int64 q);
    void pp_apply(__pp_array* q, __pp_array* v, __pp_array* out, int64 q, int64 v);
"""

from __future__ import annotations

import ctypes
import json
import shutil
from pathlib import Path

import pytest

import ppspatial

cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")

pytestmark = pytest.mark.skipif(cc is None, reason="No C compiler available")


class PPArray(ctypes.Structure):
    """Mirror of the generated __pp_array struct (spec §9.2)."""

    _fields_ = [
        ("data", ctypes.c_void_p),
        ("ndim", ctypes.c_int64),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("offset_bytes", ctypes.c_int64),
    ]


def _pp_array(values):
    """Wrap a list of floats as a 1-D __pp_array; returns (struct, keepalives)."""
    n = len(values)
    buf = (ctypes.c_double * n)(*values)
    shape = (ctypes.c_int64 * 1)(n)
    strides = (ctypes.c_int64 * 1)(8)  # float64 = 8 bytes
    arr = PPArray(
        data=ctypes.cast(buf, ctypes.c_void_p),
        ndim=1,
        shape=shape,
        strides=strides,
        offset_bytes=0,
    )
    return arr, (buf, shape, strides)


@pytest.fixture(scope="module")
def native_artifact(tmp_path_factory):
    from postpyc.build import build_file

    out_dir = tmp_path_factory.mktemp("ppspatial-native-transform")
    lib_path = build_file(
        Path(ppspatial.__file__),
        output=out_dir / "ppspatial.so",
        emit_header=True,
        emit_manifest=True,
    )
    return {
        "path": lib_path,
        "lib": ctypes.CDLL(str(lib_path)),
        "header": lib_path.with_suffix(".h").read_text(),
        "manifest": json.loads(lib_path.with_suffix(".json").read_text()),
    }


def _call_binary(lib, name, a_vals, b_vals, out_len):
    """Call a two-input array->array kernel; trailing args are the core dim sizes."""
    fn = getattr(lib, f"pp_{name}")
    fn.restype = None
    fn.argtypes = [
        ctypes.POINTER(PPArray),
        ctypes.POINTER(PPArray),
        ctypes.POINTER(PPArray),
        ctypes.c_int64,
        ctypes.c_int64,
    ][: 3 + _n_core_dims(name)]
    a, _ka = _pp_array(a_vals)
    b, _kb = _pp_array(b_vals)
    out, keep = _pp_array([0.0] * out_len)
    out_buf = keep[0]
    dims = _core_dims(name, a_vals, b_vals)
    fn(ctypes.byref(a), ctypes.byref(b), ctypes.byref(out), *dims)
    return list(out_buf)


def _call_unary(lib, name, a_vals, out_len):
    fn = getattr(lib, f"pp_{name}")
    fn.restype = None
    fn.argtypes = [
        ctypes.POINTER(PPArray),
        ctypes.POINTER(PPArray),
        ctypes.c_int64,
    ]
    a, _ka = _pp_array(a_vals)
    out, keep = _pp_array([0.0] * out_len)
    out_buf = keep[0]
    fn(ctypes.byref(a), ctypes.byref(out), len(a_vals))
    return list(out_buf)


def _n_core_dims(name):
    # compose has one shared core dim q; apply has two (q and v)
    return {"compose": 1, "apply": 2}[name]


def _core_dims(name, a_vals, b_vals):
    if name == "compose":
        return (len(a_vals),)          # single q dim
    return (len(a_vals), len(b_vals))  # apply: q then v


QUATS = [
    [0.0, 0.0, 0.7071067811865475, 0.7071067811865476],   # z90
    [1.0, 0.0, 0.0, 0.0],                                  # x180
    [0.23426064283290907, -0.39043440472151514,
     0.5466081666101211, 0.7027819284987272],              # general
]
VECS = [
    [1.0, 0.0, 0.0],
    [1.0, 2.0, 3.0],
    [-0.5, 0.25, 2.0],
]


@pytest.mark.parametrize("q", QUATS, ids=lambda p: str(p))
@pytest.mark.parametrize("v", VECS, ids=lambda p: str(p))
def test_native_apply_matches_interpreted(native_artifact, q, v):
    interpreted = list(ppspatial.apply(q, v))
    native = _call_binary(native_artifact["lib"], "apply", q, v, out_len=3)
    assert native == pytest.approx(interpreted, rel=1e-15, abs=1e-15)


@pytest.mark.parametrize("a", QUATS, ids=lambda p: str(p))
@pytest.mark.parametrize("b", QUATS, ids=lambda p: str(p))
def test_native_compose_matches_interpreted(native_artifact, a, b):
    interpreted = list(ppspatial.compose(a, b))
    native = _call_binary(native_artifact["lib"], "compose", a, b, out_len=4)
    assert native == pytest.approx(interpreted, rel=1e-15, abs=1e-15)


@pytest.mark.parametrize("q", QUATS, ids=lambda p: str(p))
def test_native_inverse_matches_interpreted(native_artifact, q):
    interpreted = list(ppspatial.inverse(q))
    native = _call_unary(native_artifact["lib"], "inverse", q, out_len=4)
    assert native == pytest.approx(interpreted, rel=1e-15, abs=1e-15)


def test_header_declares_transform_exports(native_artifact):
    header = native_artifact["header"]
    assert "void pp_compose(__pp_array* a, __pp_array* b, __pp_array* out" in header
    assert "void pp_inverse(__pp_array* q, __pp_array* out" in header
    assert "void pp_apply(__pp_array* q, __pp_array* v, __pp_array* out" in header


def test_manifest_describes_transform_abi(native_artifact):
    exports = {e["name"]: e for e in native_artifact["manifest"]["exports"]}
    assert exports["compose"]["ufunc"]["signature"] == "(q),(q)->(q)"
    assert exports["inverse"]["ufunc"]["signature"] == "(q)->(q)"
    assert exports["apply"]["ufunc"]["signature"] == "(q),(v)->(v)"
    for name in ("compose", "inverse", "apply"):
        assert exports[name]["kind"] == "ufunc"
        assert exports[name]["c_symbol"] == f"pp_{name}"
