"""Filled-orbital virtual transitions, a finite determinant loop, and sphere count errors."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def orbital_generators(cutoff):
    a = np.diag(np.sqrt(np.arange(1, cutoff)), 1)
    a2 = a @ a
    return (a2.T + a2)/4, (a2.T - a2)/(4j)


def kubo(occupations):
    k1, k2 = orbital_generators(10)
    h = np.diag(np.arange(10) + 0.5)
    derivatives = [-1j*(gen @ h - h @ gen) for gen in (k1, k2)]
    f, dropped = 0.0, 0
    for i in occupations:
        for j in range(10):
            if i == j:
                continue
            prod = derivatives[0][i,j]*derivatives[1][j,i]
            if j in occupations:
                if abs(prod) > 1.e-12:
                    dropped += 1
                continue
            f -= 2 * prod.imag / (j-i)**2
    assert math.isclose(f, sum((2*i+1)/4 for i in occupations), abs_tol=1e-12)
    return f, dropped


def holonomy(occupations, limit, segments, side):
    k1, k2 = orbital_generators(limit)
    d1,t1 = np.linalg.eigh(k1)
    d2,t2 = np.linalg.eigh(k2)
    def frame(x, y):
        sub = t2 @ (np.exp(-1j*y*d2)[:,None] * t2.conj().T[:,occupations])
        return t1 @ (np.exp(-1j*x*d1)[:,None] * (t1.conj().T @ sub))
    corners = [(-side,-side), (side,-side), (side,side), (-side,side), (-side,-side)]
    frames = []
    for (x,y),(x1,y1) in zip(corners,corners[1:]):
        for t in np.arange(segments)/segments:
            frames.append(frame((1-t)*x+t*x1,(1-t)*y+t*y1))
    phase = 1.0+0j
    for left,right in zip(frames,frames[1:]+frames[:1]):
        determinant = np.linalg.det(left.conj().T @ right)
        phase *= determinant / abs(determinant)
    return float(-np.angle(phase))


def sphere(flux, delta, temperature=0.020):
    # Numerical suprema over independent marginal error budgets; directed common
    # errors need not realize these simultaneous extrema.
    uncertainty = .012 + .016/2 + .005
    particle, holes, particle2, holes2 = 0., 0., 0., 0.
    log_clean = 0.
    count = 0
    cutoff = 9
    min_gap = float('inf')
    for n in range(cutoff):
        deg = flux + 2*n + 1
        for sign in (-1,1):
            e = n + .5 + n*(n+1)/flux + sign*delta/2
            full = e < 1
            if full:
                count += deg
            gap = abs(e-1) - uncertainty
            assert gap > 0
            min_gap = min(gap,min_gap)
            boltz = math.exp(-gap/temperature)
            q = boltz/(1+boltz)
            log_clean += deg*math.log1p(-q)
            if full:
                holes += deg*q
                holes2 += deg*q*q
            else:
                particle += deg*q
                particle2 += deg*q*q
    min_truncated = cutoff+.5+cutoff*(cutoff+1)/flux-delta/2-1-uncertainty
    ratio = math.exp(-1/temperature)
    tail = 2*math.exp(-min_truncated/temperature)*((flux+2*cutoff+1)/(1-ratio)+2*ratio/(1-ratio)**2)
    # Union bound in the tail; second factorial moment (rather than integer rounding).
    wrong_side = (particle*particle-particle2)/2 + tail if delta<1 else (holes*holes-holes2)/2 + tail
    return {"zero_temperature_count":count,"perturbed_minimum_gap":min_gap,
            "expected_holes_upper":holes,"expected_particles_upper":particle+tail,
            "upper_any_orbital_thermal_defect":-math.expm1(log_clean)+tail,
            "upper_wrong_opposite_integer_only":wrong_side,
            "upper_wrong_acceptance_with_counter_error":wrong_side+.01,
            "first_omitted_shell_and_above_total_upper":tail}


def finite_rectangle(spinblocks, limit, x, y):
    # Solve Schrödinger evolution directly in each driven orbital Fock block.
    # No Bogoliubov/Metaplectic phase or adiabatic approximation is used.
    k1,k2=orbital_generators(limit)
    k0=np.diag((2*np.arange(limit)+1)/4)
    h0=2*k0
    t=40.0
    corners=[(0,0),(x,0),(x,y),(0,y),(0,0)]
    def traverse(path):
        matrix=np.eye(limit,dtype=complex)
        for (x0,y0),(x1,y1) in zip(path,path[1:]):
            vx,vy=(x1-x0)/t,(y1-y0)/t
            gen=h0-vx*(math.cosh(y0)*k1-math.sinh(y0)*k0)-vy*k2
            vals,vecs=np.linalg.eigh(gen)
            matrix=(vecs*np.exp(-1j*t*vals)) @ (vecs.conj().T @ matrix)
        return matrix
    forward,reverse=traverse(corners),traverse(corners[::-1])
    compare=reverse.conj().T @ forward
    overlap=np.prod([np.linalg.det(compare[np.ix_(s,s)]) for s in spinblocks])**20
    return float(np.angle(overlap)),float(abs(overlap))


def calculate():
    cases={"A":[[0],[0]],"B":[[0,1]]}
    result={}
    side=.04
    for key, spinblocks in cases.items():
        delta = .4 if key=="A" else 1.65
        per_cell=sum(kubo(a)[0] for a in spinblocks)
        mag=per_cell*4*side*math.sinh(side)
        phase=sum(holonomy(a,18,24,side) for a in spinblocks)
        refined=sum(holonomy(a,22,48,side) for a in spinblocks)
        assert abs(refined-mag)<1e-8 and abs(refined-mag)<abs(phase-mag)
        timed=finite_rectangle(spinblocks,16,.20,.16)
        ref_timed=finite_rectangle(spinblocks,22,.20,.16)
        assert max(abs(a-b) for a,b in zip(timed,ref_timed))<2e-9
        result[key]={"oriented_curvature_per_particle":per_cell/2,
                     "square_loop_halfwidth":side,
                     "berry_phase_per_guiding_center_two_occupied_orbitals_rad":mag,
                     "determinant_overlap_loop_24_and_48_steps": [phase, refined],
                     "80_particle_40_guiding_center_total_phase_rad":40*mag,
                     "registered_40_particle_20_guides_adiabatic_double_phase":40*per_cell*.20*math.sinh(.16),
                     "registered_finite_40_time_per_leg_relative_phase_visibility":ref_timed,
                     "sphere":{str(f):sphere(f,delta) for f in [40,61]}}
    f,dropped = kubo([0,1,2])
    result["Pauli_crosscheck_filling_three_in_same_label"]={"virtual_terms_dropped":dropped,"curvature":f}
    return result


def equal(a,b):
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-13)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=HERE/"independent_results.json"
    result=calculate()
    if args.write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        assert equal(result,json.loads(path.read_bytes()))
        print("2964 Pauli-projected curvature, determinant holonomy and finite-temperature sphere bounds verified")

