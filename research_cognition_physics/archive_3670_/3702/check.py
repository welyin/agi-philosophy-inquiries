"""Reachable single-particle transformations and a finite six-pulse witness."""
import argparse
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


P = read("inputs.json")
PORTS = read(P["physical_ports"])
LIFE = read(P["loss_and_rails"])["common_population_lifetime_s"]


def comm(a,b):
    r,s = a
    t,u = b
    return r@t-t@r-s@u+u@s, r@u-u@r+s@t-t@s


def algebra_dimension(mats):
    generators = [(np.zeros((3,3),dtype=int), -matrix) for matrix in mats]
    pivots = {}
    basis = []

    def extend(pair):
        real, imag = pair
        assert np.array_equal(real,-real.T) and np.array_equal(imag,imag.T)
        vector = [Fraction(int(z)) for z in
                  np.r_[np.diag(imag),real[np.triu_indices(3,1)],imag[np.triu_indices(3,1)]]]
        for index in sorted(pivots):
            if vector[index]:
                coef = vector[index]
                vector = [value-coef*p for value,p in zip(vector,pivots[index])]
        if any(vector):
            pivot = next(j for j,z in enumerate(vector) if z)
            pivots[pivot] = [z/vector[pivot] for z in vector]
            basis.append(pair)

    for generator in generators:
        extend(generator)
    for pair in basis:  # Expansion by brackets with all original generators.
        for gen in generators:
            extend(comm(gen,pair))
    return len(basis)


def calculate():
    old = read(P["ring_spectra"])
    rate = PORTS["link_frequency_Hz"]
    angles = [pi_units*math.pi for _, pi_units in P["reserved_pulses"]]
    times = [a/(2*math.pi*rate) for a in angles]
    p = math.exp(-sum(times)/LIFE)
    eps = PORTS["allowed_relative_pulse_area_error"]
    # A centred generator has eigenvalues +/-1. Discard its common phase.
    op_error = sum(2*math.sin(eps*a/2) for a in angles)
    allowance = (P["preparation_trace_distance_per_ready_start"]
                 +P["extra_channel_trace_distance_per_ready_start"]+P["read_probability_halfwidth"])
    yes = p*(1-op_error**2)-allowance
    no = p*2/3+allowance
    no_any_t = 2/3+allowance
    assert yes > no_any_t
    rows = []
    for signs in itertools.product((-1,1),repeat=3):
        chi = math.prod(signs)
        vecs = []
        for (a,b),sgn in zip(PORTS["edge_order"],signs):
            v = np.zeros(3,dtype=int)
            v[a],v[b] = 1,-sgn
            vecs.append(v)
        mats = [np.outer(v,v) for v in vecs]
        collapsed = np.linalg.eigvalsh(sum(mats))
        label = next(row for row in old["static_and_sequential"] if row["chi"]==chi)
        known = [shift*1e6/rate for shift,_ in label["R_peak_shift_MHz_and_residue"]]
        np.testing.assert_allclose(np.unique(np.round(collapsed,10)),known,atol=1e-12)
        dim = algebra_dimension(mats)
        assert dim == (4 if chi==1 else 9)
        bright = vecs[0]/math.sqrt(2)
        state = bright.astype(complex)
        for (name,_),angle in zip(P["reserved_pulses"],angles):
            index = P["allowed_controls"].index(name)
            op = np.eye(3)+(np.exp(-2j*angle)-1)*mats[index]/2
            state = op@state
        prob = np.abs(state)**2
        assert abs(sum(prob)-1)<1e-13
        if chi==1:
            dark = np.array([1,signs[0],signs[0]*signs[1]])/math.sqrt(3)
            np.testing.assert_allclose(np.array(mats)@dark,0,atol=1e-13)
            assert abs(np.vdot(dark,state)) < 1e-13 and prob[-1]<=2/3+1e-14
        else:
            np.testing.assert_allclose(prob,[0,0,1],atol=1e-13)
        rows.append({"signs":list(signs),"chi":chi,"real_Lie_dimension":dim,
                     "nominal_probability_R_A_B":prob.tolist(),"all_ready_B":p*prob[-1]})
    return {"carrier_Hz":old["common_carrier_Hz"],"preparation_upper_shift_Hz":2*rate,
            "stage_durations_ns":[t*1e9 for t in times],"total_duration_ns":sum(times)*1e9,
            "survival":p,"projective_operator_norm_error_bound":op_error,
            "trace_and_read_allowance":allowance,"negative_min_B_with_budgets":yes,
            "balanced_max_B_same_duration":no,"balanced_max_B_any_duration":no_any_t,
            "rows":rows}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            verify(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            verify(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-26)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        verify(result,read("results.json"))
        print("3702 fixed local switches, 8 sign configurations, 4/9 generators and finite witness verified")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
