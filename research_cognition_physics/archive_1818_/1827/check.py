"""Rebuild the physical spin carrier and propagate a probe on a finite transmission line."""

import argparse
import cmath
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE/"inputs.json").read_bytes())
SOURCE = runpy.run_path(str(HERE/SPEC["old_carrier"]))
HOP = float(SPEC["hopping_energy"])
LAMBDA = HOP * float(F(SPEC["pair_exchange_over_hopping"]))
TIME = np.pi/(np.sqrt(2)*HOP)
I = np.eye(7)
P4 = np.diag([1,1,0,0,0,0,0])
P6 = I-P4


def equal(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=3e-12)


def continuum_return(v):
    omega = np.sqrt(v*v+8*HOP*HOP)
    even = cmath.exp(-.5j*v*TIME) * (
        math.cos(omega*TIME/2)+1j*v/omega*math.sin(omega*TIME/2))
    return abs(1+even)**2/4


def return_effect(contact):
    hop = np.array([[0,1,0],[1,0,1],[0,1,0]])*HOP
    joint = np.kron(hop,I) + np.kron(np.diag([0,1,0]), LAMBDA*contact)
    energies, basis = np.linalg.eigh(joint)
    amplitudes = (basis*np.exp(-1j*TIME*energies)) @ basis.conj().T
    equal(amplitudes @ amplitudes.conj().T, np.eye(21))
    still_here = amplitudes[:7,:7]
    return still_here.conj().T @ still_here


def physical_spins():
    # Compress the actual rotation-invariant two-leg products, not single
    # angular momenta (each individual J has vanishing singlet compression).
    dims = [2,2,2,2,3,3]
    spins = SOURCE["local_spins"](dims)
    basis4, basis6 = SOURCE["singlet_basis"](4), SOURCE["singlet_basis"](6)
    embed = np.zeros((144,7),complex)
    for old in range(16):
        embed[9*old,:2] = basis4[old]
        for a in range(2):
            for b in range(2):
                embed[9*old+3*(a+1)+b+1,2:] = basis6[4*old+2*a+b]
    equal(embed.conj().T @ embed, I)
    restricted = {}
    # These products preserve physical singlets before any restriction.
    for i in range(6):
        for j in range(i,6):
            full = sum(u @ (v @ embed) for u,v in zip(spins[i],spins[j]))
            value = embed.conj().T @ full
            equal(full,embed @ value)
            restricted[i,j] = restricted[j,i] = value
    return restricted


def sqrt_near(q):
    scale = 10**13
    k = math.isqrt(q.numerator*scale**2//q.denominator)
    x = F(k,scale)
    assert x*x <= q < (x+F(1,scale))**2
    return x


def interval(v):
    # Pure rational certification at the dimensionless v/hopping.
    v=F(v)
    def atan_inv(k):
        return sum((-1)**n*F(1,(2*n+1)*k**(2*n+1)) for n in range(24))
    pi = 16*atan_inv(5)-4*atan_inv(239)
    assert 16*F(1,49*5**49)+4*F(1,49*239**49) < F(1,10**27)
    alpha = pi*sqrt_near(v*v/8)*(1 if v>=0 else -1)
    beta = pi*sqrt_near(1+v*v/8)
    q = sqrt_near(v*v/(v*v+8))*(1 if v>=0 else -1)
    # cos and sin are Lipschitz 1. Each rational angle is within 4e-13;
    # degree-42 remainders for both angles (|angle|<6) are < 1e-19.
    assert abs(alpha)<6 and abs(beta)<6 and F(6**43,math.factorial(43)) < F(1,10**19)
    def trig(z):
        c=sum((-1)**i*z**(2*i)/math.factorial(2*i) for i in range(22))
        s=sum((-1)**i*z**(2*i+1)/math.factorial(2*i+1) for i in range(21))
        return c,s
    ca,sa = trig(alpha)
    cb,sb = trig(beta)
    re = ca*cb+sa*q*sb
    im = ca*q*sb-sa*cb
    prob = ((1+re)**2+im**2)/4
    # Common radius accounts for both unit-norm factors and final squaring.
    pad = F(1,10**10)
    lo = (prob-pad)*10**8
    hi = (prob+pad)*10**8
    return [float(F(lo.__floor__(),10**8)),float(F(hi.__ceil__(),10**8))]


def run():
    assert HOP==1
    pair = physical_spins()
    models = [[],[],[]]
    for i in range(6):
        two = sum(pair[i,j] for j in range(6) if j!=i)
        assisted = sum(pair[i,j] @ pair[k,k] for j in range(6) if j!=i
                       for k in range(6) if k!=i and k!=j) * (2/3)
        defect = pair[4,5] if i in (4,5) else np.zeros_like(two)
        equal(two, -pair[i,i])
        equal(assisted,two @ (P4+2*P6))
        for accum, star in zip(models,(two,assisted,two+defect)):
            accum.append(return_effect(star))
        equal(assisted @ P4,two @ P4)
    primary, assisted, selected = [sum(m)/6 for m in models]
    standard, twice, weaker = [continuum_return(v) for v in (-2,-4,-4/3)]
    p_four=2*standard/3
    equal(primary,p_four*P4+standard*P6)
    equal(assisted,p_four*P4+twice*P6)
    # The old pair-56 singlet within the 6-leg carrier has rank 2.
    success56 = P6 @ (I/4 - pair[4,5])
    equal(success56 @ success56,success56)
    equal(np.trace(success56),2)
    eq_sing = (4*standard+2*twice)/6
    eq_trip = (4*standard+2*weaker)/6
    equal(selected,p_four*P4+eq_sing*success56+eq_trip*(P6-success56))
    old = json.loads((HERE/SPEC["mixed_histories"]).read_bytes())
    def rounded(x):
        return round(float(x),11)
    histories={}
    for r,row in old["areas_and_energy_bookkeeping"].items():
        b=[F(row["direct_activation_probability_and_gain_in_quanta"]),
           *map(F,row["after_analysis_activation_probabilities"])]
        histories[r] = [rounded(p_four+float(x)*(standard-p_four)) for x in b]
    n = SPEC["planned_trials_per_full_sector"]
    eta = float(F(SPEC["dimensionless_tail_confidence"]))
    radius=math.sqrt((1+1.5**2)*math.log(2/eta)/(2*n))
    running_budget=2.5*math.pi/SPEC["probe_hopping_over_running_boundary_program_gain"]
    assert 2*(radius+running_budget) < twice-standard
    return {
        "spin_kinematic_dimension":144,"spin_physical_dimension":7,
        "joint_line_per_slot_dimension":21,
        "analytic_certified_return_by_potential":{
            v:interval(F(v)) for v in ("-2","-4","-4/3")},
        "four_leg_return_all_three_models":rounded(p_four),
        "six_leg_two_body":rounded(standard),
        "six_leg_spectator_assisted":rounded(twice),
        "six_to_four_ratios":[1.5,rounded(twice/p_four)],
        "inhomogeneous_six_leg":{
            "singlet56_post_insertion":rounded(eq_sing),
            "completely_mixed_after_full_flag":rounded((2*eq_sing+3*eq_trip)/5),
            "pure_complement":rounded(eq_trip)},
        "old_heat_histories_primary_direct_and_both_analyzed":histories,
        "held_out_six_minus_1p5_times_four":rounded(twice-standard),
        "statistical_radius_ideal_two_bin_per_source":rounded(radius),
        "ongoing_autonomous_boundary_budget_in_held_out_difference":rounded(running_budget)
    }


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    results=run()
    data=(json.dumps(results,indent=2,ensure_ascii=False)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        if json.loads(path.read_bytes())!=results:
            raise SystemExit("1827 propagation result mismatch")
    else:
        with path.open("xb") as writer:
            writer.write(data)
    print("1827 PASS",hashlib.sha256(data).hexdigest()[:12])
