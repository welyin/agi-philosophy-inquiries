"""Cross-check fixed-geometry Higgs projections and bound paired-channel nonreciprocity."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def unit(vec):
    x = np.asarray(vec, dtype=complex)
    return x / np.linalg.norm(x)


def project(vertices, direction):
    x, y, z = direction
    return vertices * np.array([[0, x, y], [x, 0, z], [y, z, 0]], dtype=complex)


def phase_on_families(phases):
    a, b, c = phases
    return np.diag(np.exp(.5j*np.array([a+b-c, a+c-b, b+c-a])))


def lower_relative(singular):
    t, c, u = singular
    return max(0.0, (t-c-u)/(2*t))


def verify_texture(first, second):
    # Arbitrary validation data; the six unpublished microscopic amplitudes
    # of the benchmark are not inferred from these matrices.
    rng = np.random.default_rng(3165)
    for _ in range(48):
        vertices = rng.normal(size=(3,3)) + 1j*rng.normal(size=(3,3))
        np.fill_diagonal(vertices, 0)
        a = project(vertices, first)
        b = project(vertices, second)
        sa = np.linalg.svd(a, compute_uv=False)
        sb = np.linalg.svd(b, compute_uv=False)
        expected_ratio = abs(np.prod(second)/np.prod(first))
        assert math.isclose(np.prod(sb)/np.prod(sa), expected_ratio, rel_tol=2e-12)
        ps = rng.uniform(-math.pi, math.pi, size=3)
        d = phase_on_families(ps)
        phased = project(vertices, first*np.exp(1j*ps))
        assert np.allclose(phased, d@a@d)
        assert np.allclose(sa, np.linalg.svd(phased, compute_uv=False))
        assert np.linalg.matrix_rank(project(vertices, unit([1,0,1]))) <= 2
        left, right = (np.diag(np.exp(1j*rng.uniform(-math.pi, math.pi, 3))) for _ in range(2))
        relabelled = left@a@right
        for order in itertools.permutations(range(3)):
            permuted = relabelled[np.ix_(order,order)]
            anti = (permuted-permuted.T)/2
            av = np.linalg.svd(anti, compute_uv=False)
            assert math.isclose(av[0], av[1], rel_tol=1e-12)
            assert av[0] + 1e-12 >= sa[0]*lower_relative(sa)
    sharp = np.zeros((3,3))
    sharp[0,1] = 1
    assert np.linalg.norm((sharp-sharp.T)/2, 2) == lower_relative((1,0,0)) == .5


def calculate(data):
    v1 = unit(data["printed_up_Higgs_direction"])
    v2 = unit(data["second_direction_before_normalization"])
    verify_texture(v1, v2)
    masses = np.array(data["table7_GUT_Yv_GeV_order_t_c_u"])
    err = np.array(data["table7_seed_widths_GeV_order_t_c_u"])
    factor = float(abs(np.prod(v2)/np.prod(v1)))
    prod0 = float(np.prod(masses))
    corner_data = [masses + np.array(s)*err for s in itertools.product((-1,1), repeat=3)]
    products = [float(np.prod(m))*factor for m in corner_data]
    lower = [lower_relative(m) for m in corner_data]
    gap = float(masses[0]-sum(masses[1:]))
    low = np.array(data["table7_matched_low_values_GeV"])
    empirical = np.array(data["table7_empirical_comparison_GeV"])
    ratios = low/empirical
    common_scale = float(1/math.sqrt(ratios.max()*ratios.min()))
    minimax = float(math.sqrt(ratios.max()/ratios.min()))
    assert math.isclose(max(np.maximum(ratios*common_scale, 1/(ratios*common_scale))), minimax)
    return {
        "projected_vertex_at_fixed_benchmark_geometry": {
            "norm_of_original_rounded_direction": round(float(np.linalg.norm(data["printed_up_Higgs_direction"])), 9),
            "democratic_over_original_product": round(factor, 9),
            "original_GeV3": round(prod0, 12),
            "predicted_democratic_GeV3": round(factor*prod0, 12),
            "printed_seed_width_corner_window_GeV3": [round(min(products), 9), round(max(products), 9)]
        },
        "paired_charge_basis_bound": {
            "anti_operator_over_top_at_least": round(lower_relative(masses), 9),
            "seed_width_corner_bound_range": [round(min(lower),9), round(max(lower),9)],
            "anti_operator_norm_GeV_at_least": round(gap/2, 9),
            "largest_unprojected_pair_difference_GeV_at_least": round(gap, 9)
        },
        "postfit_low_energy_diagnostic": {
            "relative_to_empirical_centres_t_c_u_b": [round(float(x), 8) for x in ratios],
            "best_common_rescaling_at_low_energy": round(common_scale, 8),
            "smallest_worst_multiplicative_discrepancy": round(minimax, 8)
        },
        "synthetic_validation_matrices": 48
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    cfg = parser.parse_args()
    result = calculate(json.loads((HERE/"inputs.json").read_bytes()))
    target = HERE/"results.json"
    if cfg.check:
        assert result == json.loads(target.read_bytes())
        print("3165 OK: Higgs determinant transfer, fixed-phase spectrum, sharp directed-amplitude bound and table 7 audit")
    else:
        target.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
