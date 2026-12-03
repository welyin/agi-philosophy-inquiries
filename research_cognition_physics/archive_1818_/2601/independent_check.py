"""Signed preloads of a free square-pyramid frame. Standard library only."""

import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path


NODES = [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0), (0, 0, -2)]
# Last coordinate is (t_e/L_e)/(t/(2a)) for the positive preparation.
EDGES = [
    (0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1), (0, 2, -1), (1, 3, -1),
    (0, 4, 0), (1, 4, 0), (2, 4, 0), (3, 4, 0),
]


def frame(preparation):
    """Use a=k=1, t=0.01; axial node stiffness with geometric prestress."""
    t = F(1, 100)
    force = [[F(0)] * 3 for _ in NODES]
    virial = [[F(0)] * 3 for _ in range(3)]
    hessian = [[F(0)] * 15 for _ in range(15)]
    elastic_energy = F(0)
    for i, j, signed_weight in EDGES:
        v = [NODES[j][a] - NODES[i][a] for a in range(3)]
        l2 = sum(x * x for x in v)
        tau_over_length = preparation * t * signed_weight / 2
        elastic_energy += tau_over_length ** 2 * l2 / 2
        for a in range(3):
            force[i][a] += tau_over_length * v[a]
            force[j][a] -= tau_over_length * v[a]
            for b in range(3):
                virial[a][b] -= tau_over_length * v[a] * v[b]
                axial = F(v[a] * v[b], l2)
                k = axial + tau_over_length * (int(a == b) - axial)
                for node1, sign1 in ((i, 1), (j, -1)):
                    for node2, sign2 in ((i, 1), (j, -1)):
                        hessian[3 * node1 + a][3 * node2 + b] += sign1 * sign2 * k
    assert all(x == 0 for row in force + virial for x in row)
    # Quotient six rigid directions using a nonsingular local coordinate slice.
    removed = {0, 1, 2, 4, 5, 11}
    free = [i for i in range(15) if i not in removed]
    m = [[hessian[i][j] for j in free] for i in free]
    pivots = []
    for d in range(len(free)):
        pivot = m[d][d]
        assert pivot > 0
        pivots.append(pivot)
        for r in range(d + 1, len(m)):
            for c in range(d + 1, len(m)):
                m[r][c] -= m[r][d] * m[d][c] / pivot
    return {
        "sum_rod_elastic_energy_over_k_a2": str(elastic_energy),
        "exact_positive_stiffness_pivots_on_nine_free_coordinates": len(pivots),
        "smallest_ldl_pivot_over_k": round(float(min(pivots)), 9),
        "all_node_forces_and_all_integrated_spatial_stresses_zero": True,
    }


def line_kernel_derivative(z):
    """d[I/(t)]/d(z/a), evaluated at dimensionless z."""
    return -8 / (z * (z * z + 1) * math.sqrt(z * z + 2))


def integrate_edges(z, energy_loads=None):
    """Independently sum d(1/r)/dz on all physical line segments, a=t=1."""
    integral = 0.0
    steps = 768
    for edge_index, (i, j, weight) in enumerate(EDGES):
        if not weight and (energy_loads is None or not energy_loads[edge_index]):
            continue
        start, end = NODES[i], NODES[j]
        vec = [end[axis] - start[axis] for axis in range(3)]
        l2 = sum(x * x for x in vec)
        source_integral = -weight * l2 / 2
        if energy_loads is not None:
            source_integral += energy_loads[edge_index]
        values = []
        for step in range(steps + 1):
            f = step / steps
            x, y, zz = (start[a] + f * vec[a] for a in range(3))
            rz = z - zz
            grad = -rz / (x * x + y * y + rz * rz) ** 1.5
            factor = 1 if step in (0, steps) else 4 if step % 2 else 2
            values.append(factor * grad)
        integral += source_integral * math.fsum(values) / (3 * steps)
    return integral


def finite_gradiometer(z, h, derivative):
    return (derivative(z + h) - derivative(z - h)) / (2 * h)


def calculate():
    h = 0.1
    heights = [2, 3]
    tidal = [finite_gradiometer(z, h, line_kernel_derivative) for z in heights]
    independent = [finite_gradiometer(z, h, integrate_edges) for z in heights]
    assert max(abs(x - y) for x, y in zip(tidal, independent)) < 1e-9
    plus, minus = frame(1), frame(-1)
    assert plus["sum_rod_elastic_energy_over_k_a2"] == minus["sum_rod_elastic_energy_over_k_a2"]
    # Half-difference energy density +t_e along each prestressed rod, in units t*a.
    active_reservoir = [2, 2, 2, 2, -4, -4, 0, 0, 0, 0]
    assert sum(active_reservoir) == 0
    for axis in range(3):
        first_moment_twice = sum(
            energy * (NODES[i][axis] + NODES[j][axis])
            for (i, j, _), energy in zip(EDGES, active_reservoir)
        )
        assert first_moment_twice == 0
    screened = [
        finite_gradiometer(z, h, lambda height: integrate_edges(height, active_reservoir))
        for z in heights
    ]
    assert all(x == 0 for x in screened)
    # Analytic continuum roots, finite aperture, as a dimensional example only.
    grav_unit = 6.67430e-11 * 10 / (299792458 ** 2 * 0.1 ** 2)
    return {
        "positive_preload": plus, "negative_preload": minus,
        "finite_sensor": {
            "center_heights_over_a": heights, "sensor_half_distance_over_a": h,
            "tidal_half_difference_in_Gt_over_c2a2": [round(x, 11) for x in tidal],
            "ratio_far_over_near": round(tidal[1] / tidal[0], 11),
            "sample_tidal_s_minus2_at_a_0p1m_t_10N": [float(f"{grav_unit * x:.9e}") for x in tidal],
            "error_over_signal_per_unit_unchecked_signed_energy_L1_over_ta":
                [round(2 / ((z - h) ** 3 * x), 9) for z, x in zip(heights, tidal)],
        },
        "screening_control": {
            "rod_reservoir_energy_half_differences_over_ta_by_edge": active_reservoir,
            "sum_reservoir_energy_half_difference_over_ta": sum(active_reservoir),
            "compensated_clock_tidal_signal": screened,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = Path(__file__).with_name("independent_results.json")
    payload = (json.dumps(calculate(), ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if args.check:
        if output.read_bytes() != payload:
            raise SystemExit("stored results differ")
    else:
        output.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
