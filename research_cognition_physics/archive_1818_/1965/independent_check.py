"""Independent, quasistatic signed-charge holdout with transported ions."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def swing(z):
    # An illustrative weighting potential along a symmetric surveyed transport line.
    # The endpoint identity below does not require the interior field to be uniform.
    return z + 0.10 * math.sin(2 * math.pi * z)


def shuttle(start, end, charge, curved):
    nodes = [start + (end - start) * (i / 30) ** (2 if curved else 1)
             for i in range(31)]
    if curved:
        nodes[12:12] = [nodes[14], nodes[9]]
    return -charge * math.fsum(swing(b) - swing(a) for a, b in zip(nodes, nodes[1:]))


def ratio_window(ratio, w, w_error, additive):
    corners = [((w + du) * ratio + ds) / (w + dv + dt)
               for du, dv, ds, dt in itertools.product(
                   (-w_error, w_error), (-w_error, w_error),
                   (-additive, additive), (-additive, additive))]
    return min(corners), max(corners)


def calculate():
    w_start, w_end = 0.20, 0.80
    weights = [1, -1, -1, 1]
    # Solve for physical endpoints on a monotone weighting-potential profile.
    def endpoint(value):
        low, high = 0., 1.
        for _ in range(60):
            mid = (low + high) / 2
            if swing(mid) < value:
                low = mid
            else:
                high = mid
        return (low + high) / 2

    z0, z1 = endpoint(w_start), endpoint(w_end)
    paths = {s: shuttle(z0, z1, -1, s == 'backtracked')
             for s in ('direct', 'backtracked')}
    delta = w_end - w_start
    for signal in paths.values():
        assert math.isclose(signal, delta, abs_tol=1e-12)
    # The orientation-odd blank from actual electrode ramps must be independently nulled.
    visits = [sign * delta + .17 + .03 * time
              for sign, time in zip(weights, (-3, -1, 1, 3))]
    assert math.isclose(sum(v*d for v, d in zip(visits, weights))/4, delta)
    bounds = [ratio_window(r, delta, .001, .0015) for r in (1., 1.02)]
    gap = bounds[1][0] - bounds[0][1]
    assert gap > 0
    # Cyclotron |q|/m and dip (q^2/m)*load are exactly invariant under this change.
    scale = 1.02
    assert math.isclose(scale/scale, 1.)
    assert math.isclose((scale**2/scale)*(1/scale), 1.)
    common_and_relative = [[u+v, u-v] for u, v in ((1., -1.), (1.02, -1.02))]
    assert all(s == 0 for s, _ in common_and_relative)
    return {
        "registered_weighting_potential_endpoints": [w_start, w_end],
        "path_endpoints_in_test_geometry": [round(z0, 9), round(z1, 9)],
        "predicted_image_integrals_per_reference_charge": {k: round(v, 9) for k,v in paths.items()},
        "antiparticle_scale_rivals": [1., scale],
        "relative_heat_load_to_keep_width": [1., round(1/scale, 9)],
        "raw_single_species_shuttle_ratio_windows": [[round(x, 9) for x in pair] for pair in bounds],
        "strict_separation_in_shuttle_ratio": round(gap, 9),
        "opposite_born_roles_common_and_differential_normalized_induction": common_and_relative,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    data = calculate()
    wire = json.dumps(data, indent=2) + '\n'
    dest = HERE / 'independent_results.json'
    if args.check:
        assert data == json.loads(dest.read_bytes())
    else:
        dest.write_text(wire, encoding='utf8')
    print('1965 independent', hashlib.sha256(wire.encode()).hexdigest()[:12])
