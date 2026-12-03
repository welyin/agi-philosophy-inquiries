"""Check the two thermal words directly as products of real SU(2) quaternions."""
import argparse
import json
import math
from fractions import Fraction
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = json.loads((HERE.parent / "2225" / "inputs.json").read_bytes())
IDENTITY = (1., 0., 0., 0.)


def multiply(q, r):
    a, b, c, d = q
    e, f, g, h = r
    return (a*e-b*f-c*g-d*h, a*f+b*e+c*h-d*g,
            a*g-b*h+c*e+d*f, a*h+b*g-c*f+d*e)


def dagger(q):
    return (q[0], -q[1], -q[2], -q[3])


def squared_norm(q):
    return sum(component**2 for component in q)


def gate_pairs(t, sign):
    # AB has axis z; BA has a conjugate axis whose dot with z is -t/(1-t).
    axis_dot = max(-1., -t/(1-t))
    angle = math.acos(axis_dot)
    b_gate = (math.cos(angle/2), 0., math.sin(angle/2), 0.)
    ab = (math.sqrt(t), 0., 0., math.sqrt(1-t))
    a_gate = tuple(sign*x for x in multiply(ab, dagger(b_gate)))
    u, v = a_gate, b_gate
    levels = []
    for _ in range(3):
        u, v = multiply(u, v), multiply(v, u)
        assert abs(squared_norm(u)-1) < 1e-12 and abs(squared_norm(v)-1) < 1e-12
        levels.append((u, v))
    return levels


def x_readouts(pair, count):
    u, v = pair
    probabilities = {}
    for signs in product((1, -1), repeat=count):
        conditioned = IDENTITY
        for s in signs:
            kraus = tuple((a+s*b)/2 for a, b in zip(u, v))
            conditioned = multiply(kraus, conditioned)
        probabilities[signs] = squared_norm(conditioned)
    assert abs(sum(probabilities.values())-1) < 1e-12
    return probabilities


def clean(x):
    return round(float(x), 12) + 0.


def inspect(sectors):
    moments = [[0.]*3 for _ in range(3)]
    tags = []
    x_pair = x_triple = 0.
    for t, prob in sectors:
        for sign in (-1, 1):
            weight = prob/2
            levels = gate_pairs(t, sign)
            for depth, (u,v) in enumerate(levels):
                w = multiply(dagger(v),u)[0]
                for index, value in enumerate((u[0],v[0],w)):
                    moments[depth][index] += weight*value
            two = x_readouts(levels[1], 2)
            three = x_readouts(levels[1], 3)
            x_pair += weight*sum(a*b*p for (a,b),p in two.items())
            x_triple += weight*sum(a*b*c*p for (a,b,c),p in three.items())
            if sign == 1:
                tags.append({"t1":clean(t), "probability":clean(prob),
                             "third_both_identity":all(abs(q[0]-1.) < 1e-12 for q in levels[2])})
    w2 = moments[1][2]
    w3 = moments[2][2]
    assert abs(w2+x_pair-x_triple-w3) < 1e-12
    return {"tag_sectors":tags, "trU_trV_overlap_normalized":[[clean(x) for x in row] for row in moments],
            "four_payments_repeated_X_product":clean(x_pair),
            "four_payments_repeated_thrice_X_product":clean(x_triple),
            "repeat_X_agreement":clean((1+x_pair)/2), "eight_payment_Bell":clean((1+w3)/2)}


def budget(payments):
    levels = OLD["matter_levels"]
    debit = (levels["B_parent"]-levels["A_parent"] + levels["B_daughter"]-levels["A_daughter"])*payments//2
    credit = (levels["A_parent"]-levels["A_daughter"] + levels["B_parent"]-levels["B_daughter"])*payments//2
    top_w, top_r = OLD["work_top"], OLD["radiation_top"]
    qw = Fraction(*OLD["gibbs_ratio_work"])
    qr = Fraction(*OLD["gibbs_ratio_radiation"])
    work = sum(qw**n for n in range(debit,top_w+1))/sum(qw**n for n in range(top_w+1))
    radiation = sum(qr**n for n in range(top_r-credit+1))/sum(qr**n for n in range(top_r+1))
    return debit, credit, work*radiation


def check_first_generation_tolerance():
    for ai in range(1,9):
        for bi in range(1,10):
            u = (math.cos(ai*.32), math.sin(ai*.32), 0., 0.)
            v = (math.cos(bi*.37), 0., math.sin(bi*.37), 0.)
            overlap = []
            for _ in range(3):
                u,v = multiply(u,v),multiply(v,u)
                overlap.append(multiply(dagger(v),u)[0])
            x,y,z = overlap
            assert abs(z-(y+y**2-y**3)) <= 32*abs(x)+1e-13


def run():
    check_first_generation_tolerance()
    homogeneous = inspect(((.25,1.),))
    mixture = inspect(((0.,.5),(.5,.5)))
    early = "trU_trV_overlap_normalized"
    assert homogeneous[early][:2] == mixture[early][:2] == [[0.,0.,0.],[.5,.5,0.]]
    assert homogeneous["repeat_X_agreement"] == homogeneous["eight_payment_Bell"] == .5
    assert mixture["repeat_X_agreement"] == mixture["eight_payment_Bell"] == 1.
    boundaries = {}
    for c in (.125,.25,.5,.75,.875):
        low = inspect(((.5,c/(1+c)),((1-c)/4,1/(1+c))))
        high = inspect(((0.,c/(1+c)),((1+c)/4,1/(1+c))))
        for obj, expected in ((low,c*c),(high,2*c-c*c)):
            assert abs(obj["four_payments_repeated_X_product"]-c) < 1e-12
            assert abs(obj[early][2][2]-expected) < 1e-12
        boundaries[str(c)] = [low["eight_payment_Bell"],high["eight_payment_Bell"]]
    dw, cr, four = budget(4)
    assert (dw,cr) == (16,28) and budget(8) == (32,56,0)
    return {"homogeneous":homogeneous,"static_mixture":mixture,
            "sharp_Bell_limits_by_same_material_measured_C":boundaries,
            "old_bank_four_task_acceptance":clean(four),"one_old_bank_eight_task_acceptance":0,
            "two_old_banks_eight_task_acceptance":clean(four**2),
            "all_attempts_Bell_or_two_X_agree":[clean(four**2/2), clean(four**2)],
            "three_old_banks_twelve_task_acceptance":clean(four**3)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    results = run()
    if parser.parse_args().check:
        assert results == json.loads((HERE/"independent_results.json").read_bytes())
        print("2229 independent: direct pulse products, repeated receipts and sharp limits verified.")
    else:
        print(json.dumps(results,indent=2))
