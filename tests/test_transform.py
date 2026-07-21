"""Tests for ppspatial Rotation quaternion kernels — validated against scipy.

Reference values are hardcoded (scipy is never imported at runtime, per the
PostSciPy working rules) and were derived offline from
``scipy.spatial.transform.Rotation`` with scalar-last quaternions
``[x, y, z, w]``. ``apply`` matches scipy componentwise; ``compose`` and
``inverse`` are raw quaternion algebra that acts identically to scipy on
vectors (a quaternion and its negation are the same rotation). Tolerances are
tight — the kernels are exact up to floating-point rounding.
"""

import math

from ppspatial import compose, inverse, apply


def close(a, b, rtol=1e-12, atol=1e-12):
    return abs(a - b) <= atol + rtol * abs(b)


def vclose(a, b, rtol=1e-12, atol=1e-12):
    return len(a) == len(b) and all(close(x, y, rtol, atol) for x, y in zip(a, b))


# Unit quaternions, scalar-last [x, y, z, w] (scipy Rotation.as_quat convention).
SQRT_HALF = math.sqrt(0.5)
Z90 = [0.0, 0.0, SQRT_HALF, SQRT_HALF]        # 90deg about +z
X180 = [1.0, 0.0, 0.0, 0.0]                    # 180deg about +x
Y45 = [0.0, math.sin(math.pi / 8), 0.0, math.cos(math.pi / 8)]
GEN = [0.23426064283290907, -0.39043440472151514,
       0.5466081666101211, 0.7027819284987272]
IDENTITY = [0.0, 0.0, 0.0, 1.0]


class TestApply:
    def test_z90_rotates_x_to_y(self):
        # 90deg about z sends +x to +y
        assert vclose(list(apply(Z90, [1.0, 0.0, 0.0])), [0.0, 1.0, 0.0], atol=1e-9)

    def test_x180_flips_y_and_z(self):
        assert vclose(list(apply(X180, [1.0, 2.0, 3.0])), [1.0, -2.0, -3.0])

    def test_general_quaternion(self):
        assert vclose(
            list(apply(GEN, [1.0, 2.0, 3.0])),
            [-2.6829268292682915, -1.097560975609755, 2.3658536585365857],
        )

    def test_y45_on_x(self):
        assert vclose(
            list(apply(Y45, [1.0, 0.0, 0.0])),
            [SQRT_HALF, 0.0, -SQRT_HALF],
        )

    def test_identity_is_noop(self):
        assert vclose(list(apply(IDENTITY, [1.5, -2.5, 3.5])), [1.5, -2.5, 3.5])

    def test_preserves_norm(self):
        # a rotation is an isometry: |apply(q, v)| == |v| for unit q
        v = [1.0, 2.0, 3.0]
        r = list(apply(GEN, v))
        assert close(math.sqrt(sum(x * x for x in r)),
                     math.sqrt(sum(x * x for x in v)))


class TestCompose:
    def test_hamilton_product_values(self):
        assert vclose(
            list(compose(Z90, GEN)),
            [0.4417261042993861, -0.11043152607484658,
             0.8834522085987722, 0.11043152607484663],
        )

    def test_compose_with_inverse_is_identity(self):
        # q * q^-1 == identity rotation [0,0,0,1] for a unit quaternion
        assert vclose(list(compose(GEN, list(inverse(GEN)))), IDENTITY)

    def test_matches_sequential_apply(self):
        # apply(compose(a,b), v) == apply(a, apply(b, v))
        v = [0.5, -1.0, 2.0]
        seq = list(apply(Z90, list(apply(X180, v))))
        comp = list(apply(list(compose(Z90, X180)), v))
        assert vclose(comp, seq)


class TestInverse:
    def test_inverse_of_unit_is_conjugate(self):
        # for a unit quaternion, inverse == conjugate [-x,-y,-z,w]
        assert vclose(
            list(inverse(GEN)),
            [-GEN[0], -GEN[1], -GEN[2], GEN[3]],
        )

    def test_roundtrip_rotation(self):
        # apply(inverse(q), apply(q, v)) == v
        v = [1.0, 2.0, 3.0]
        assert vclose(list(apply(list(inverse(GEN)), list(apply(GEN, v)))), v)

    def test_double_inverse(self):
        # inverse(inverse(q)) == q for a unit quaternion
        assert vclose(list(inverse(list(inverse(GEN)))), GEN)
