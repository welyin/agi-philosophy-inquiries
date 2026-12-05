"""Finite cone-mode shapes, a real energy-transfer contact and a saturating competitor."""
import argparse
import hashlib
import json
import math
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))


def clean(x):
    return float(f"{x:.11g}") if abs(x) >= 1e-13 else 0.0


def field(c, x, azimuth=0.):
    modes = [3*i+c for i in range(CFG["orbitals_per_cone"])]
    return np.array([math.exp(-x/2)*math.sqrt(x**m/math.factorial(m))
                     *np.exp(1j*m*azimuth) for m in modes])


def area_count(c, xmax):
    total = 0.
    for j in range(CFG["orbitals_per_cone"]):
        m = 3*j+c
        total += 1-math.exp(-xmax)*sum(xmax**i/math.factorial(i) for i in range(m+1))
    nodes, weights = np.polynomial.legendre.leggauss(40)
    quadrature = sum(w*np.vdot(field(c,x),field(c,x)).real for x,w in
                     zip((nodes+1)*xmax/2,weights*xmax/2))
    assert abs(quadrature-total) < 1e-13
    return total


def basis(n, modes, saturation):
    result = []
    for occupied in combinations_with_replacement(range(modes),n):
        counts = tuple(occupied.count(i) for i in range(modes))
        if not saturation or max(counts) <= 1:
            result.append(counts)
    return result


def contact(amplitude, n, tau, saturation=False):
    modes = len(amplitude)
    left, right = basis(n,modes,saturation), basis(n+1,modes,saturation)
    index = {word:i for i,word in enumerate(right)}
    v = np.zeros((len(right),len(left)),dtype=complex)
    for j,word in enumerate(left):
        for k,value in enumerate(amplitude):
            after = list(word)
            after[k] += 1
            if tuple(after) in index:
                v[index[tuple(after)],j] = value*math.sqrt(after[k])
    generator = np.block([[np.zeros((len(left),len(left))),v.conj().T],
                          [v,np.zeros((len(right),len(right)))]])
    eig, vec = np.linalg.eigh(generator)
    u = (vec*np.exp(-1j*eig*tau))@vec.conj().T
    p = np.linalg.norm(u[len(left):,:len(left)],"fro")**2/len(left)
    q = np.linalg.norm(u[:len(left),len(left):],"fro")**2/len(right)
    assert abs(p*len(left)-q*len(right)) < 2.e-13
    return np.array([p,q])


def report():
    d = CFG["orbitals_per_cone"]
    x, tau = CFG["scan_X"], CFG["scan_pulse"]
    aperture=CFG["aperture_X"]
    records=[]
    for c in range(3):
        a = field(c,x,CFG["scan_azimuth"])
        angle = tau*np.linalg.norm(a)
        first = contact(a,0,tau)
        second = contact(a,1,tau)
        p0 = math.sin(angle)**2
        p1 = ((d-1)*p0+math.sin(math.sqrt(2)*angle)**2)/d
        assert np.allclose(first,[p0,p0/d]) and np.allclose(second,[p1,2*p1/(d+1)])
        records.append({"cone":c,"aperture_states_minus_X_over_3":clean(area_count(c,aperture)-aperture/3),
                        "local_weight":clean(np.linalg.norm(a)**2),
                        "vacuum_edge_conditional_in_out":list(map(clean,first)),
                        "one_photon_edge_conditional_in_out":list(map(clean,second))})
    a0 = field(0,0)
    boson = contact(a0,1,np.pi)
    limited = contact(a0,1,np.pi,True)
    assert np.max(limited)<1e-14 and abs(boson[0]-math.sin(math.pi*math.sqrt(2))**2/d)<1e-14
    xmax = CFG["position_X_upper"]
    # For c=0 the squared off-axis amplitude sums from orbital index 3 upward.
    vector_error = math.sqrt((1-math.exp(-xmax/2))**2+xmax**3/6)
    delta = math.pi*math.sqrt(2)*vector_error+CFG["other_isometry_error"]
    lower = max(0,math.sqrt(boson[0])-delta)**2
    upper = delta**2
    assert lower>0.1149 and upper<0.003
    for probe_x in np.linspace(0,xmax,6):
        trial = field(0,probe_x,.719)
        assert np.linalg.norm(trial-a0)<=vector_error+1.e-12
        assert contact(trial,1,np.pi)[0]>=lower and contact(trial,1,np.pi,True)[0]<=upper
    v = CFG["published_tip_excess"]
    errors = CFG["published_background_errors"]
    mu = CFG["thermal_prior_example"]
    original = json.loads((ROOT.parent/"2545"/"results.json").read_text(encoding="utf-8"))
    gain = d*boson[0]
    spin_routed = []
    for specimen in original["rows"]:
        eig = specimen["spin_eigenvalues"]
        paid_rates = [gain*p for p in eig]
        product = math.prod(paid_rates)/gain**2
        assert abs(product-specimen["both_at_same_receiver_given_two_hits"]) < 1e-9
        spin_routed.append({"gR":specimen["gR"],"bright_dark_reversed":list(map(clean,paid_rates)),
                            "normalized_product_from_rounded_input":clean(product)})
    return {"round":2547,"six_mode_predictions":records,
            "additional_paid_spin_router":spin_routed,
            "three_shell_dimensions_boson":[1,d,d*(d+1)//2],
            "three_shell_dimensions_saturating":[1,d,d*(d-1)//2],
            "source_second_difference_central":clean(v[0]-2*v[1]+v[2]),
            "marginal_error_sum_not_a_statistical_test":clean(errors[0]+2*errors[1]+errors[2]),
            "tip_revival":{"conditional_boson_in_out":list(map(clean,boson)),
                "conditional_saturating_in_out":list(map(clean,limited)),
                "bound_on_mode_vector_error":clean(vector_error),"evolution_error_allowance":clean(delta),
                "finite_position_boson_lower":clean(lower),"finite_position_saturating_upper":clean(upper),
                "raw_boson_lower_per_uniform_one_photon_start":clean(mu*lower),
                "raw_saturating_upper_per_uniform_one_photon_start":clean(mu*upper)}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=json.dumps(report(),indent=2,sort_keys=True)+"\n"
    output=ROOT/"results.json"
    if parser.parse_args().check:
        if result!=output.read_text(encoding="utf-8"):
            raise SystemExit("2547 main output differs")
    else:
        output.write_text(result,encoding="utf-8")
    print("2547 main",hashlib.sha256(result.encode()).hexdigest()[:12])
