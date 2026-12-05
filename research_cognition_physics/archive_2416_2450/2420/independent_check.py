"""Direct labelled-address row counts, full path bounds and the coherent shift twirl."""

from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from math import ceil, comb
from pathlib import Path
import argparse
import json

import numpy as np


def transpose(word, i, j):
    if ((word >> i) ^ (word >> j)) & 1:
        return word ^ (1 << i) ^ (1 << j)
    return word


def full_row(g, a, f):
    b = 6-a-f
    word = (1 << a)-1 | ((1 << b)-1) << 8 | ((1 << f)-1) << 16
    out=Counter()
    for i in range(16):
        for j in range(16):
            out[g,transpose(word,i,j)] += 1
    for i in range(8):
        for j in range(8):
            changed = transpose(word,i,16+j) if j<g else word
            out[g,changed] += 2
    out[10-g if f == 0 else g,word] += 128
    expected = 512 - 2*(6-f)*(16-(6-f))-2*(a*(g-f)+(8-a)*f)-128*(f==0)
    assert out[g,word] == expected
    assert sum(out.values()) == 512 and all(w.bit_count()==6 for _,w in out)
    return max(out.values())


def choi_small(d):
    # Check the dimension-independent Choi formula on two small cycles.
    phi=np.eye(d).reshape(-1)/np.sqrt(d)
    rho=np.zeros((d*d,d*d))
    for j in range(d):
        shifted=np.roll(phi.reshape(d,d),j,axis=0).reshape(-1)
        rho+=np.outer(shifted,shifted)/d
    eig=np.linalg.eigvalsh(rho-np.eye(d*d)/d**2)
    assert abs(sum(abs(eig))/2 - (1-1/d)) < 2e-12
    return round(sum(abs(eig))/2,12)


def solve():
    d=comb(20,6)+comb(22,6)
    assert d==113373 and F(comb(22,6),d)==F(77,117)
    assert comb(20,6)%969 == comb(22,6)%969 == 0
    rows={(g,a,f):full_row(g,a,f) for g in (4,6) for f in range(g+1)
          for a in range(7-f)}
    places=[list(s) for s,val in rows.items() if val==max(rows.values())]
    q=F(max(rows.values()),512)
    assert q == F(13,16) and places == [[6,0,6]]
    turnback=F(2*comb(16,6),d*16)
    assert turnback == F(1001,d)
    path=[]
    for k in (8,16,32,64):
        p=q**k
        path.append({"ticks":k,"max_single_history_probability":round(float(p),14),
                     "minimum_initial_pages_for_5percent_tv":ceil(F(95,100)/p),
                     "tv_floor_if_117_initial_pages":round(float(max(F(0),1-117*p)),12),
                     "strict_exact_support_at_least_from_empty_faces":2**k})
    return {"total_shell_states":d,"area_marginal_six":str(F(comb(22,6),d)),
            "traced_two_tick_out_and_back_probability_given_empty":"1/16",
            "traced_two_tick_out_and_back_probability_stationary":str(turnback),
            "largest_next_microstate_probability":str(q),
            "largest_probability_initial_shape_Ainventory_face_inventory":places,
            "paths":path,"coherent_cyclic_twirl_vs_depolarizing_choi_distance":str(F(d-1,d)),
            "perfect_random_unitary_replacement_minimum_distinct_unitaries":d*d,
            "smaller_direct_matrix_checks":{str(i):choi_small(i) for i in (3,7)}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    check=p.parse_args().check
    payload=(json.dumps(solve(),indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()
    out=Path(__file__).with_name("independent_results.json")
    if check or out.exists():
        if out.read_bytes()!=payload:
            raise SystemExit("2420 independent results differ")
    else:
        with out.open("xb") as f:
            f.write(payload)
    print("2420 independent",sha256(payload).hexdigest()[:12])
