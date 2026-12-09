"""Reconstruct both moving-block sources from work and contract the five BFSS terms."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations, product
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("work3336", HERE.parent / "3336/check.py")
work3336 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(work3336)
PAIRS = list(combinations(range(3), 2))


def spin(n):
    j = (n - 1) / 2
    m = np.arange(j, -j - 1, -1)
    plus = np.diag(np.sqrt((j - m[1:]) * (j + m[1:] + 1)), 1)
    return np.array([(plus + plus.T)/2, (plus - plus.T)/(2j), np.diag(m)])


def radial(block, time):
    state = np.array([block["radius_coordinate"], block["radial_speed"]])
    def derivative(y):
        return np.array([y[1], -2*y[0]**3])
    steps = max(1, math.ceil(abs(time)/0.002))
    dt = time/steps
    for _ in range(steps):
        a = derivative(state)
        b = derivative(state + dt*a/2)
        c = derivative(state + dt*b/2)
        d = derivative(state + dt*c)
        state += dt*(a+2*b+2*c+d)/6
    assert abs(state[1]**2+state[0]**4-block["radial_speed"]**2-block["radius_coordinate"]**4)<1e-12
    return state


def coordinates(block, time):
    q, p = radial(block, time)
    n = block["rank"]
    generators = spin(n)
    u = np.array(block["center_velocity"])[:,None,None]*np.eye(n)
    return q*generators + time*u, p*generators + u


def fields(block, time):
    x, e = coordinates(block, time)
    assert np.linalg.norm(sum(a@b-b@a for a,b in zip(x,e)))<1e-13
    return np.array([*e, *[1j*(x[i]@x[j]-x[j]@x[i]) for i,j in PAIRS]])


def single_column(xs, vs, cfg):
    n = len(xs[0])
    eps, offset, r = (cfg[k] for k in ("probe_displacement","local_probe_offset","R"))
    base = np.pad(xs, ((0,0),(0,1),(0,1)))
    readings = []
    differences = []
    for i in range(len(xs)):
        j = (i+1) % len(xs)
        work = []
        for sign in (1,-1):
            arr = np.repeat(base[:,None,:,:], len(vs), axis=1)
            arr[i,:,-1,-1] = sign*offset
            arr[j,:,:n,-1] = eps*vs
            arr[j,:,-1,:n] = eps*vs.conj()
            work.append(work3336.potential(arr, r)-work3336.potential(xs, r))
        delta = work[0]-work[1]
        differences.append(delta)
        readings.append(-r*delta/(4*offset*eps**2))
    return np.array(readings).T, np.array(differences).T


def expected(vs, matrices):
    return np.einsum("vi,aij,vj->va",vs.conj(),matrices,vs).real


def measure(block, h, cfg):
    n = block["rank"]
    vs, weights = work3336.exact_haar(n,cfg["simplex_order"],cfg["phase_order"])
    xs = [coordinates(block,t)[0] for t in (-h,0,h)]
    left, raw_left = single_column(xs[0], vs, cfg)
    right, raw_right = single_column(xs[2], vs, cfg)
    electric = (right-left)/(2*h)
    magnetic = work3336.receipts(xs[1], vs, cfg)
    direct = fields(block,0)
    oracle = np.concatenate([ (xs[2]-xs[0])/(2*h), direct[3:] ])
    read = np.column_stack([electric,magnetic])
    assert np.max(abs(read-expected(vs,oracle)))<2e-12
    residual = float(np.max(abs(electric-expected(vs,direct[:3]))))
    energy = block["radial_speed"]**2 + block["radius_coordinate"]**4
    assert residual <= h**2*energy*(n-1)/2+1e-12
    example = {"first_column_deltaW_plusB_minusB_at_minus_h":raw_left[0].tolist(),
               "first_column_deltaW_plusB_minusB_at_plus_h":raw_right[0].tolist(),
               "first_column_E_from_work":electric[0].tolist(),
               "first_column_E_instant":expected(vs,direct[:3])[0].tolist(),
               "max_electric_window_error":residual, "electric_uniform_bound":h*h*energy*(n-1)/2,
               "column_count":len(vs)}
    return n, read, weights, example


def trace_powers(source, direction):
    n, observations, weights = source[:3]
    linear = observations @ direction
    homogeneous, powers = [1.], [float(n)]
    for k in range(1,5):
        homogeneous.append(math.comb(n+k-1,k)*np.dot(weights,linear**k))
        powers.append(k*homogeneous[k]-sum(powers[j]*homogeneous[k-j] for j in range(1,k)))
    return np.array(powers)


def combined_fourth(a,b):
    return (a[4]*b[0]+a[0]*b[4]-4*(a[3]*b[1]+a[1]*b[3])+6*a[2]*b[2])


def membrane_current(source, r):
    unit = np.eye(6)
    value = 0.
    for i,j,sign in ((0,5,1),(1,4,-1),(2,3,1)):
        plus = trace_powers(source,unit[i]+unit[j])[2]
        minus = trace_powers(source,unit[i]-unit[j])[2]
        value += sign*(plus-minus)/4
    return -value/(6*r)


def measured_trace(source_a, source_b):
    @lru_cache(None)
    def quartic(direction):
        s = np.array(direction)
        return combined_fourth(trace_powers(source_a,s),trace_powers(source_b,s))
    @lru_cache(None)
    def polarized(indices):
        result = 0.
        for signs in product((-1,1),repeat=4):
            s = [0]*6
            for index,sign in zip(indices,signs):
                s[index] += sign
            result += math.prod(signs)*quartic(tuple(s))
        return result/(16*24)
    return polarized


def direct_trace(fs):
    @lru_cache(None)
    def sym(indices):
        a,*rest = indices
        return sum(np.trace(fs[a]@fs[b]@fs[c]@fs[d]).real
                   for b,c,d in permutations(rest))/6
    return sym


def relative_fields(a,b):
    return [np.kron(x,np.eye(b.shape[1]))-np.kron(np.eye(a.shape[1]),y.T) for x,y in zip(a,b)]


def coefficient_tables():
    tables = [Counter() for _ in range(5)]
    def field(i,j):
        if i==j:
            return (0,0)
        return (3+PAIRS.index((min(i,j),max(i,j))),1 if i<j else -1)
    def add(row,weight,*factors):
        coeff = weight*math.prod(x[1] for x in factors)
        if coeff:
            tables[row][tuple(sorted(x[0] for x in factors))] += coeff
    for i,j in product(range(3),repeat=2):
        ei,ej = (i,1),(j,1)
        add(0,24,ei,ei,ej,ej)
        for k in range(3):
            add(1,24,ei,ei,field(j,k),field(j,k))
            add(2,96,ei,ej,field(i,k),field(k,j))
            for l in range(3):
                add(3,24,field(i,j),field(j,k),field(k,l),field(l,i))
                add(4,-6,field(i,j),field(i,j),field(k,l),field(k,l))
    return tables


TABLES = coefficient_tables()


def contract(sym):
    return np.array([sum(val*sym(key) for key,val in row.items()) for row in TABLES])


def instant(a,b,t):
    return contract(direct_trace(relative_fields(fields(a,t),fields(b,t))))


def analyze(cfg):
    a,b = cfg["blocks"]
    sep = cfg["separation_at_zero"]
    exact = instant(a,b,0)
    speed2 = float(np.sum((np.array(a["center_velocity"])-b["center_velocity"])**2))
    def reduced_potential(t):
        return -5*np.sum(instant(a,b,t))/128/(1+speed2*t*t/sep**2)**3.5
    def average(order):
        x,w = np.polynomial.legendre.leggauss(order)
        lo,hi = cfg["time_average_interval"]
        return float(np.dot(w,[reduced_potential((lo+hi+(hi-lo)*s)/2) for s in x])/2)
    mean = average(12)
    assert abs(mean-average(8))<1e-9
    shots = []
    for h in cfg["half_windows"]:
        sources = [measure(block,h,cfg) for block in (a,b)]
        terms = contract(measured_trace(*sources))
        effective = [fields(block,0) for block in (a,b)]
        for block,fs in zip((a,b),effective):
            fs[:3] = (coordinates(block,h)[0]-coordinates(block,-h)[0])/(2*h)
        direct = contract(direct_trace(relative_fields(*effective)))
        assert np.max(abs(terms-direct))<8e-10
        traces = [trace_powers(s,np.array(cfg["moment_direction"])) for s in sources]
        for fs,p in zip(effective,traces):
            mat = np.tensordot(cfg["moment_direction"],fs,axes=1)
            assert max(abs(np.trace(np.linalg.matrix_power(mat,k)).real-p[k]) for k in range(5))<1e-10
        shots.append({"half_window":h, "blocks":[s[3] for s in sources],
                      "trace_p1_through_p4":[p[1:].tolist() for p in traces],
                      "five_terms_from_work":terms.tolist(),"W_sum":float(sum(terms)),
                      "relative_error_to_instant":float(sum(terms)/sum(exact)-1)})
    rev = dict(b,radius_coordinate=-b["radius_coordinate"],radial_speed=-b["radial_speed"])
    reversed_terms = instant(a,rev,0)
    currents = [d["radial_speed"]*d["radius_coordinate"]**2*d["rank"]*(d["rank"]**2-1)/(24*cfg["R"])
                for d in (a,b)]
    potential_difference = -5*sum(exact-reversed_terms)/128
    assert abs(potential_difference+2*45*6*cfg["R"]**2*math.prod(currents))<1e-10
    h = cfg["half_windows"][-1]
    original_sources = [measure(block,h,cfg) for block in (a,b)]
    reversed_source = measure(rev,h,cfg)
    reversed_work = contract(measured_trace(original_sources[0],reversed_source))
    work_currents = [membrane_current(s,cfg["R"]) for s in original_sources]
    contrast = -5*(shots[-1]["W_sum"]-sum(reversed_work))/128
    assert abs(contrast+2*45*6*cfg["R"]**2*math.prod(work_currents))<1e-10
    return {"five_terms_in_paper_order":exact.tolist(),"instant_W":float(sum(exact)),
            "instant_V_at_separation":float(-5*sum(exact)/(128*sep**7)),
            "instant_b7_times_V":reduced_potential(0),"window_mean_b7_times_V":mean,
            "relative_center_speed_squared":speed2,"finite_window_work_runs":shots,
            "clamped_work_values_per_window":18*sum(v["column_count"] for v in shots[0]["blocks"]),
            "orientation_control":{"opposite_B_W":float(sum(reversed_terms)),
                                   "J123_each":currents,"b7_delta_potential":float(potential_difference),
                                   "readout_half_window":h,"work_reconstructed_J123":work_currents,
                                   "reversed_B_W_from_work":float(sum(reversed_work)),
                                   "b7_delta_from_work":float(contrast)}}


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data = analyze(json.loads((HERE/"inputs.json").read_bytes()))
    path = HERE/"results.json"
    if parser.parse_args().check:
        assert work3336.same(data,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3337 moving-block work, Haar moments, five terms and membrane parity verified")
