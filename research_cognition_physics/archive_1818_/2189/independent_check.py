"""Exact collision probabilities in a finite same-material menu, using Eisenstein integers."""
import argparse
from collections import Counter, deque
from fractions import Fraction as F
import json
from math import ceil, log
from pathlib import Path


HERE = Path(__file__).resolve().parent
ZERO, ONE, OMEGA = (0,0), (1,0), (0,1)
ROOTS = (ONE, OMEGA, (-1,-1))


def mul(x, y):
    a,b = x
    c,d = y
    return (a*c-b*d, a*d+b*c-b*d)


def conjugate(x):
    return x[0]-x[1], -x[1]


def norm(x):
    a,b = x
    return a*a-a*b+b*b


def scalar_product(terms):
    a = b = 0
    for x,y in terms:
        z,w = mul(x,y)
        a += z
        b += w
    return a,b


def multiply(a,b):
    return tuple(scalar_product((a[3*i+k], b[3*k+j]) for k in range(3))
                 for i in range(3) for j in range(3))


def canonical(a):
    pivot = next(x for x in a if x != ZERO)
    d = norm(pivot)
    row = [mul(x,conjugate(pivot)) for x in a]
    assert all(u%d == 0 and v%d == 0 for u,v in row)
    return tuple((u//d, v//d) for u,v in row)


def build_menus():
    eye = tuple(ONE if i==j else ZERO for i in range(3) for j in range(3))
    shift = tuple(ONE if i==(j+1)%3 else ZERO for i in range(3) for j in range(3))
    phase = tuple([ONE,ONE,OMEGA][i] if i==j else ZERO for i in range(3) for j in range(3))
    fourier = tuple(ROOTS[(i*j)%3] for i in range(3) for j in range(3))
    depth, queue = {eye:0}, deque([eye])
    while queue:
        a = queue.popleft()
        for gate in (shift, phase, fourier):
            b = canonical(multiply(gate,a))
            if b not in depth:
                depth[b] = depth[a]+1
                queue.append(b)
    assert len(depth)==216
    return depth


def collision_histogram(menu, extra):
    phase = [1,1,-1] if extra else [1,1,1]
    scaled = [(a,sum(norm(a[3*i]) for i in range(3))) for a in menu]
    hist = Counter()
    for a, width_a in scaled:
        twisted = tuple(mul((phase[i]*phase[j],0),a[3*i+j]) for i in range(3) for j in range(3))
        for b,width_b in scaled:
            tr = scalar_product((twisted[3*i+j], b[3*j+i]) for i in range(3) for j in range(3))
            p = F(norm(tr), 9*width_a*width_b)
            assert 0 <= p <= 1
            hist[p] += 1
    return hist


def moment(hist, t):
    return sum(v*p**t for p,v in hist.items())/sum(hist.values())


def run():
    menu = build_menus()
    hist = collision_histogram(menu, True)
    old = collision_histogram(menu, False)
    moments = [moment(hist,t) for t in range(1,11)]
    first = next(t for t,v in enumerate(moments,1) if v < F(1,360))
    found = moments[first-1]
    assert moment(old,first) >= F(1,216)
    # One-sided Hoeffding for Bernoulli batches is conservative; also give a
    # finite Chernoff design for crossing the midpoint from either simple mean.
    lower,upper=float(found),1/360
    threshold=(lower+upper)/2
    def kl(q,p):
        return q*log(q/p)+(1-q)*log((1-q)/(1-p))
    trials=ceil(log(20)/min(kl(threshold,lower),kl(threshold,upper)))
    return {"exact_projective_baseline_size": len(menu),"maximum_BFS_word_length": max(menu.values()),
            "first_t_in_this_menu_below_one_over_360":first,
            "first_t_joint_Bell_probability":str(found),"decimal":round(float(found),12),
            "preceding_t_probability":str(moments[first-2]),
            "baseline_group_only_at_chosen_t":str(moment(old,first)),
            "t5_joint_Bell_probability":str(moments[4]),"t8_joint_Bell_probability":str(moments[7]),
            "simple_model_midpoint":round(threshold,12),
            "iid_Bernoulli_batches_for_each_one_sided_error_at_most_0_05":trials}


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=run()
    if args.check:
        assert result==json.loads((HERE/"independent_results.json").read_bytes())
        print("Exact projective menu, independent-word collision probability and finite-group lower bound verified")
    else:
        print(json.dumps(result,indent=2))
