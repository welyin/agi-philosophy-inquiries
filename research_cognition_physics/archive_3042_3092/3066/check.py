"""Finite-support decomposition for the three-dimensional lattice scalar curvature."""
import argparse
import cmath
import itertools
import json
import math
import random
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ZERO = (0, 0, 0)
AXES = list(range(3))
PAIRS = list(itertools.combinations_with_replacement(AXES, 2))


def add_value(field, pos, value):
    field[pos] = field.get(pos, 0) + value
    if not field[pos]:
        del field[pos]


def accumulate(dest, field, scale=1):
    for p, value in field.items():
        add_value(dest, p, value*scale)


def offset(pos, axis, amount=1):
    result = list(pos)
    result[axis] += amount
    return tuple(result)


def translate(field, axis, amount=1):
    return {offset(p, axis, amount): v for p, v in field.items()}


def difference(field, axis):
    out = translate(field, axis)
    accumulate(out, field, -1)
    return out


def second(field, axis):
    out = translate(field, axis)
    accumulate(out, translate(field, axis, -1))
    accumulate(out, field, -2)
    return out


def moments(field):
    return [sum(field.values())] + [sum(p[i]*v for p, v in field.items()) for i in AXES]


def first_factors(field):
    """Represent f - sum(f)e_0 as sum_i (T_i-1) g_i via finite lattice paths."""
    factors = [{} for _ in AXES]
    for p, weight in field.items():
        cursor = ZERO
        for i in AXES:
            step = 1 if p[i] >= 0 else -1
            for _ in range(abs(p[i])):
                new = offset(cursor, i, step)
                add_value(factors[i], cursor if step > 0 else new, step*weight)
                cursor = new
    return factors


def second_factors(field):
    if moments(field) != [0, 0, 0, 0]:
        raise ValueError("Incompatible total or first moment")
    polys = {pair: {} for pair in PAIRS}
    for i, initial in enumerate(first_factors(field)):
        for j, g in enumerate(first_factors(initial)):
            accumulate(polys[tuple(sorted((i, j)))], g)
    return polys


def tensor_for(polys):
    b = [translate(polys[i, i], i) for i in AXES]
    common = {}
    for item in b:
        accumulate(common, item, Fraction(-1, 2))
    tensor = {pair: {} for pair in PAIRS}
    for i in AXES:
        tensor[i, i] = common.copy()
        accumulate(tensor[i, i], b[i])
    for i, j in PAIRS:
        if i != j:
            accumulate(tensor[i, j], polys[i, j], Fraction(1, 2))
    return tensor


def curvature(tensor):
    result = {}
    for i in AXES:
        for j in AXES:
            if i != j:
                accumulate(result, second(tensor[j, j], i), -1)
    for i, j in PAIRS:
        if i < j:
            accumulate(result, difference(difference(tensor[i, j], i), j), 2)
    return result


def buffer_for_schedule(polys, initial):
    """Minimum extra onsite stock for this ordering of indistinguishable packets."""
    stock = initial.copy()
    buffer = {}
    for (i, j), terms in sorted(polys.items()):
        for pos, coeff in sorted(terms.items()):
            stencil = difference(difference({pos: coeff}, i), j)
            accumulate(stock, stencil)
            for p in stencil:
                if stock.get(p, 0) < 0:
                    buffer[p] = max(buffer.get(p, 0), -stock[p])
    return sum(buffer.values()), len(buffer)


def readout(field, k):
    return sum(float(v)*cmath.exp(1j*sum(x*y for x, y in zip(p, k))) for p, v in field.items())


def run():
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    task = data["oblique_exchange"]
    r, u, v = [tuple(task[key]) for key in ("origin", "first_edge", "second_edge")]
    def corner(i, j):
        return tuple(r[d]+i*u[d]+j*v[d] for d in AXES)
    target = {corner(0,0):1, corner(1,1):1, corner(0,1):-1, corner(1,0):-1}
    polys = second_factors(target)
    tensor = tensor_for(polys)
    actual = curvature(tensor)
    assert actual == target
    k = [2*math.pi*n/task["fourier_period"] for n in task["fourier_wavevector_numerator"]]
    def phase(p):
        return cmath.exp(1j*sum(x*y for x,y in zip(p,k)))
    expected = phase(r)*(phase(u)-1)*(phase(v)-1)
    observed = readout(actual, k)
    assert abs(expected-observed) < 1e-12
    stock = {p: -v for p, v in target.items() if v < 0}
    buffer, sites = buffer_for_schedule(polys, stock)
    cases = random.Random(data["random_seed"])
    for _ in range(data["random_cases"]):
        source = {}
        for _ in range(3):
            a, b, step = [tuple(cases.randint(-2,2) for i in AXES) for _ in range(3)]
            q = cases.choice([1,2,3])
            for p in (a, b):
                add_value(source, p, -q)
            add_value(source, tuple(a[i]+step[i] for i in AXES), q)
            add_value(source, tuple(b[i]-step[i] for i in AXES), q)
        assert curvature(tensor_for(second_factors(source))) == source
    axial = second({ZERO:1}, 0)
    cross = difference(difference({ZERO:1}, 0), 1)
    def jet_residues(f):
        diag_trace = sum(q*sum(x*(x-1)//2 for x in p) for p,q in f.items())
        mixed = [sum(q*p[i]*p[j] for p,q in f.items()) for i,j in PAIRS if i<j]
        return [diag_trace%2]+[c%2 for c in mixed]
    angle = math.pi*data["rabi_angle_over_pi"]
    single_plaquette = readout(cross, k)*math.sin(angle)**2
    return dict(random_source_exact_reconstructions=data["random_cases"],
                source_moments=moments(target),
                oblique_nonzero_source_sites=len(target),
                tensor_material_sites=len(set().union(*(part.keys() for part in tensor.values()))),
                two_packet_moves_in_selected_factorization=sum(abs(c) for poly in polys.values() for c in poly.values()),
                ordered_schedule_extra_packets=buffer, extra_stock_sites=sites,
                curvature_monitor_re_im=[observed.real, observed.imag],
                direct_source_monitor_re_im=[expected.real, expected.imag],
                midway_exchange_probability=math.sin(angle)**2,
                single_xy_plaquette_midway_monitor_re_im=[single_plaquette.real, single_plaquette.imag],
                integer_register_jet_residues_axial=jet_residues(axial),
                integer_register_jet_residues_xy=jet_residues(cross))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run()
    if parser.parse_args().check:
        saved = json.loads((HERE/"results.json").read_text(encoding="utf8"))
        for key, v in result.items():
            ref = saved[key]
            if isinstance(v, list):
                assert len(v)==len(ref) and all(math.isclose(x,y,rel_tol=2e-12,abs_tol=2e-15) for x,y in zip(v,ref))
            else:
                assert math.isclose(v, ref, rel_tol=2e-12, abs_tol=2e-15)
        assert saved.keys()==result.keys()
        print("3066 exact tensor decompositions, matter buffers and held-out Fourier readout passed")
    else:
        print(json.dumps(result,indent=2))
