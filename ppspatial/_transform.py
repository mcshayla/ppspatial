"""Rotation transforms — ppspatial._transform

Public API
----------
compose(q1, q2)  — quaternion product: the rotation "q1 after q2"
inverse(q)       — inverse rotation quaternion
apply(q, v)      — rotate a 3-vector ``v`` by quaternion ``q``

Core operations of ``scipy.spatial.transform.Rotation`` expressed on raw
quaternions. Quaternions use scipy's **scalar-last** layout ``[x, y, z, w]``
(the ordering returned by ``Rotation.as_quat()``); vectors are ``[x, y, z]``.

Each kernel is a ``@guvectorize`` function; the runtime broadcasts it over
batches automatically (the trailing axis is the core dimension). ``compose``
and ``inverse`` operate on length-4 quaternions, ``apply`` on a length-4
quaternion and a length-3 vector.

``compose`` and ``inverse`` are raw quaternion algebra (no normalization), so
for **unit** quaternions they agree with ``scipy`` exactly; a quaternion and
its negation denote the same rotation, so ``compose``/``inverse`` may differ
from ``scipy.as_quat()`` by an overall sign while acting identically on
vectors. ``apply`` is sign-invariant and matches scipy componentwise. Results
are exact up to floating-point rounding, so tests compare against hardcoded
reference values.

Signature note
--------------
The natural layout signatures here are ``(4),(4)->(4)`` and ``(4),(3)->(3)``
with NumPy *frozen* (fixed-size) core dimensions. The postpyc reference
compiler's layout-signature parser currently accepts symbolic dimension names
only (``[a-z][a-z0-9_]*``), not integer literals, so these kernels use
symbolic names (``(q),(q)->(q)``, ``(q),(v)->(v)``) meanwhile. This does not
enforce length 4/3 at the NumPy level — the kernels assume it. Filed upstream;
see ROADMAP.md.
"""

from postyp import Array, Float64
from postpyc import guvectorize


@guvectorize([], "(q),(q)->(q)")
def compose(a: Array[Float64], b: Array[Float64], out: Array[Float64]) -> None:
    """Quaternion (Hamilton) product ``a ⊗ b`` — the rotation applying ``b`` then ``a``.

    Matches ``(scipy Rotation a) * (scipy Rotation b)`` as a rotation.
    Inputs are scalar-last ``[x, y, z, w]``.
    """
    x1: Float64 = a[0]
    y1: Float64 = a[1]
    z1: Float64 = a[2]
    w1: Float64 = a[3]
    x2: Float64 = b[0]
    y2: Float64 = b[1]
    z2: Float64 = b[2]
    w2: Float64 = b[3]
    out[0] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    out[1] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    out[2] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    out[3] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2


@guvectorize([], "(q)->(q)")
def inverse(q: Array[Float64], out: Array[Float64]) -> None:
    """Inverse rotation quaternion: conjugate ``[-x, -y, -z, w]`` over squared norm.

    For a unit quaternion this is the conjugate, matching ``Rotation.inv()``.
    A zero quaternion divides by zero (inf/NaN).
    """
    x: Float64 = q[0]
    y: Float64 = q[1]
    z: Float64 = q[2]
    w: Float64 = q[3]
    n2: Float64 = x * x + y * y + z * z + w * w
    out[0] = -x / n2
    out[1] = -y / n2
    out[2] = -z / n2
    out[3] = w / n2


@guvectorize([], "(q),(v)->(v)")
def apply(q: Array[Float64], v: Array[Float64], out: Array[Float64]) -> None:
    """Rotate 3-vector ``v`` by quaternion ``q`` (scalar-last ``[x, y, z, w]``).

    Uses ``t = 2 (u × v)``; ``v' = v + w t + u × t`` with ``u`` the vector part
    of ``q``. Exact for unit quaternions; matches ``Rotation.from_quat(q).apply(v)``.
    """
    ux: Float64 = q[0]
    uy: Float64 = q[1]
    uz: Float64 = q[2]
    w: Float64 = q[3]
    vx: Float64 = v[0]
    vy: Float64 = v[1]
    vz: Float64 = v[2]
    tx: Float64 = 2.0 * (uy * vz - uz * vy)
    ty: Float64 = 2.0 * (uz * vx - ux * vz)
    tz: Float64 = 2.0 * (ux * vy - uy * vx)
    out[0] = vx + w * tx + (uy * tz - uz * ty)
    out[1] = vy + w * ty + (uz * tx - ux * tz)
    out[2] = vz + w * tz + (ux * ty - uy * tx)
