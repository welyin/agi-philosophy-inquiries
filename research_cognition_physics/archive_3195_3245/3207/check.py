"""Dyons for the five original fermionic ports. No empirical fitting or input from the audit."""
import argparse
import cmath
from fractions import Fraction
from itertools import combinations, product
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
CHARGES = INPUT["original_integer_electric_labels"]


def pairing(x, y):
    n, m = x
    k, l = y
    return n*l - k*m


def spin(x, pe, pm):
    n, m = x
    return (n*pe + m*pm + n*m) % 2


def force(x, y, alpha, theta_turns):
    n, m = x
    k, l = y
    return alpha*(n + theta_turns*m)*(k + theta_turns*l) + m*l/(4*alpha)


def classify(bound):
    ms = range(-bound,bound+1)
    rows = []
    for pe, pm in product(range(2),repeat=2):
        valid = [[m for m in ms if spin((n,m),pe,pm)] for n in CHARGES]
        count, neutral, symmetric, both, electric_frame = 0,0,0,0,0
        for charges in product(*valid):
            vec = list(zip(CHARGES,charges))
            ds = [pairing(x,y) for x,y in combinations(vec,2)]
            is_neutral = sum(charges) == 0
            equal_m = len(set(charges[:3])) == len(set(charges[3:])) == 1
            count += 1
            symmetric += equal_m
            neutral += is_neutral
            both += is_neutral and equal_m
            electric_frame += not any(ds)
            assert all(pairing(c,w)%2 for c in vec[:3] for w in vec[3:])
            assert spin((0,sum(charges)),pe,pm) == (5+sum(ds)) % 2
        rows.append(dict(unit_parities=[pe,pm], species_assignments=count,
                         neutral=neutral, equal_multiplets=symmetric,
                         both=both, common_electric_frame=electric_frame))
    return rows


def witness(ms):
    v = list(zip(CHARGES,ms))
    ds = [pairing(v[0],w) for w in v[3:]]
    alpha = Fraction(str(INPUT["force_test_alpha"]))
    gram = [[float(force(x,y,alpha,0)) for y in v] for x in v]
    holdouts = []
    for i in (3,4):
        d = pairing(v[0],v[i])
        val = gram[0][0]*gram[i][i] - gram[0][i]**2
        assert val == d*d/4
        holdouts.append(dict(D=d, force_determinant=val,
                             pair_field_helicity=d/2,
                             hemisphere_factor=round(cmath.exp(1j*d*math.pi).real),
                             quarter_sphere_imaginary=round(cmath.exp(1j*d*math.pi/2).imag)))
    return dict(magnetic=list(ms), magnetic_sum=sum(ms), individual_parities=[spin(x,1,1) for x in v],
                packet_fused_parity=spin((0,sum(ms)),1,1),
                pair_ds=ds, force_gram_at_design_alpha=gram, held_out=holdouts)


def verify_identities():
    points = list(product(range(-2,3),repeat=2))
    for x,y in product(points,repeat=2):
        d = pairing(x,y)
        xy = tuple(a+b for a,b in zip(x,y))
        for pe,pm in product(range(2),repeat=2):
            assert (spin(xy,pe,pm)-spin(x,pe,pm)-spin(y,pe,pm)-d)%2 == 0
        for alpha,t in [(Fraction(2,9),Fraction(1,3)), (Fraction(7,3),Fraction(-3,7))]:
            det = force(x,x,alpha,t)*force(y,y,alpha,t) - force(x,y,alpha,t)**2
            assert det == Fraction(d*d, 4)
    return len(points)**2


def shifted_charge_test():
    # The integer record may instead refer to Maxwell electric flux n + p m/d.
    rows = []
    for p,d in [(0,1),(1,3),(2,3),(1,2),(3,4)]:
        assert math.gcd(p,d)==1
        possible = []
        neutral = []
        for pe,pm in product(range(2),repeat=2):
            # k=m/d, k mod 2 suffices for parity. An even sum allows exact
            # cancellation by shifting one k by an even integer in its parity class.
            sets = [[k for k in (0,1) if spin((q-p*k,d*k),pe,pm)] for q in CHARGES]
            if all(sets):
                possible.append([pe,pm])
            if any(sum(ks)%2==0 for ks in product(*sets)):
                neutral.append([pe,pm])
        assert neutral == ([[1,1]] if d%2 else [])
        rows.append(dict(theta_turns=[p,d], all_fermions_possible=possible,
                         all_fermions_and_full_neutrality=neutral))
    return rows


def run():
    rows = classify(INPUT["finite_range_max_abs_m"])
    assert [r["species_assignments"] for r in rows[:3]] == [0,0,0]
    assert rows[-1]["neutral"] and not rows[-1]["both"] and not rows[-1]["common_electric_frame"]
    vis = INPUT["weak_doublet_visibility"]
    err = INPUT["design_phase_error_rad"]
    return dict(round=3207, finite_magnetic_search=rows, exact_gram_and_fusion_checks=verify_identities(),
                neutral_split_weak=witness(INPUT["neutral_example_m"]),
                multiplets_equal=witness(INPUT["equal_multiplet_example_m"]),
                rational_theta_crosscheck=shifted_charge_test(),
                bright_port_min=round((1+vis*math.cos(err))/2,9),
                dark_port_max=round((1-vis*math.cos(err))/2,9))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    target = HERE/"results.json"
    data = run()
    if parser.parse_args().check:
        assert data == json.loads(target.read_text(encoding="utf-8"))
        print("3207 lattice, two-port, signed force and theta checks passed")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
