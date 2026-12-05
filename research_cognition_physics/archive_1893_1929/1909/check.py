"""Recover Ricci scalar on an internal source using two paid velocity shells."""
import argparse
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def stored(name):
    return json.loads((HERE/name).read_bytes())


def exact_moment(directions, counts):
    total = sum(counts)
    matrix = [[sum(Fraction(w*p[i]*p[j], total*sum(k*k for k in p))
                   for p,w in zip(directions, counts)) for j in range(3)] for i in range(3)]
    assert matrix == [[Fraction(i==j, 3) for j in range(3)] for i in range(3)]


def no_four_pair_menu():
    # Two active coordinate planes, two unoriented lines in each; each off-diagonal must cancel.
    # The unshared axis receives a per-plane mean squared component 1, 17/2 or 16.
    entries = [Fraction(1),Fraction(17,2),Fraction(16)]
    required_totals = {Fraction(17,3)/a + Fraction(17,3)/b for a,b in itertools.product(entries, repeat=2)}
    assert Fraction(1) not in required_totals
    return sorted(str(x) for x in required_totals)


def averaged_tide(ricci, directions, counts):
    runs = []
    for p in directions:
        e = math.sqrt(1+sum(k*k for k in p))
        plus = np.array([e, *p])
        minus = np.array([e, *(-np.array(p))])
        runs.append((plus @ ricci @ plus + minus @ ricci @ minus)/2)
    return np.average(runs, weights=counts)


def run():
    cfg = stored("inputs.json")
    material = stored(cfg["mass_and_box"])
    assert material["positive_masses_scalar_dirac"][0] == 1
    low, high = cfg["low_axis_pairs"], cfg["high_axis_pairs"]
    weights = cfg["high_pair_weights"]
    assert sum(weights) == cfg["weight_sum"] and stored(cfg["shells"])["common_N_through_30"][:2] == [3,9]
    exact_moment(low,[1]*3)
    exact_moment(high,weights)
    for beam, energy in zip([low,high],stored(cfg["shells"])["field_pair_energies_in_EKG"][::2]):
        assert all(math.isclose(math.sqrt(1+sum(k*k for k in p))*6, energy) for p in beam)
    g = np.diag([-1.,1.,1.,1.])
    def read(tensor):
        a = averaged_tide(tensor,low,[1]*3)
        b = averaged_tide(tensor,high,weights)
        total = (7*b-71*a)/16
        assert np.isclose(total, np.trace(g @ tensor), rtol=1e-12,atol=1e-12)
        return a,b,total
    for i,j in itertools.combinations_with_replacement(range(4),2):
        element = np.zeros((4,4))
        element[i,j] = element[j,i] = 1
        read(element)
    # Reuse the actual equal-energy coherence of the outgoing neutral scalar.
    src = stored(cfg["source_modes"])
    modes = np.asarray(src["source_modes"])
    xi = src["source_curvature_coupling_example"]
    curvature_rows = []
    for k in modes[1:]:
        p = np.r_[-math.sqrt(18),modes[0]]
        other = np.r_[p[0],k]
        q = p-other
        q2 = int(q @ g @ q)
        stress = (np.outer(p,other)+np.outer(other,p))/2 + q2*g/4 + xi*(np.outer(q,q)-q2*g)
        ricci = stress - g*np.trace(g@stress)/2
        a,b,total = read(ricci)
        assert abs(total -(1+(3*xi-.5)*q2)) < 1e-12
        curvature_rows.append(dict(q_squared=q2, low_average=round(float(a),8),
                                   high_average=round(float(b),8), scalar=round(float(total),8)))
    null_change = np.diag([-.5,1.,1.,1.])
    assert abs(averaged_tide(null_change,low,[1]*3)) < 1e-12
    assert math.isclose(read(null_change)[2], 3.5, abs_tol=1e-12)
    return dict(checked_symmetric_curvature_components=10, signed_velocity_pairs=[3,5],
                four_pair_required_total_weights=no_four_pair_menu(),
                normalized_source_readings=curvature_rows,
                worst_scalar_error=round(78./16*cfg["raw_geodesic_volume_error_per_signed_source_difference"],8),
                single_low_speed_unchanged_scalar_shift=3.5)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    data=run()
    path=HERE/"results.json"
    if args.check:
        assert json.loads(path.read_bytes()) == data
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print("1909: paid directional moments, ten curvature components and material source holds verified")
