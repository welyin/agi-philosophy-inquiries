"""Finite addressed contractions. Inputs are the original five spectral weights."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent


def diagonal_caps(coefficients):
    d = len(coefficients)
    return [[value if i == j else 0.0 for j in range(d)]
            for i,value in enumerate(coefficients)]


def transpose_root(source, cap):
    d=len(source)
    return [[sum(source[a][k]*cap[b][k]*source[b][j]
                 for k,b in product(range(d), repeat=2))
             for j in range(d)] for a in range(d)]


def cross_pair_check(sqrt_p):
    # Incoming 1, outgoing 1, incoming 2, outgoing 2, in this order.
    # Cross partners impose j=k, l=i. The two projections use the
    # original straight pairs after this replacement.
    omega=diagonal_caps(sqrt_p)
    d=len(omega)
    left=[[0.0]*d for _ in range(d)]
    for i,j,k,l in product(range(d),repeat=4):
        left[k][l]+=omega[i][j]*omega[i][l]*omega[k][j]
    p_first=sum(val*val for row in left for val in row)
    both=sum(left[k][l]*omega[k][l] for k,l in product(range(d),repeat=2))
    return p_first,both*both


def run(cfg):
    p=[F(x) for x in cfg["weights"]]
    assert sum(p)==1
    d=len(p)
    q=1/sum(1/x for x in p)
    s2=sum(x**2 for x in p)
    s3=sum(x**3 for x in p)
    w=[math.sqrt(float(x)) for x in p]
    f=[math.sqrt(float(q/x)) for x in p]
    assert abs(sum(x*x for x in f)-1)<1e-14
    omega,phi=map(diagonal_caps,(w,f))
    made=transpose_root(omega,phi)
    prep=sum(x*x for row in made for x in row)
    assert abs(prep-float(q))<1e-14
    assert max(abs(made[i][j]-math.sqrt(float(q))*omega[i][j])
               for i,j in product(range(d),repeat=2))<1e-14
    # Matrix of the non-normalized return operator on every basis vector.
    ret=[[sum(phi[i][k]*omega[j][k] for k in range(d)) for i in range(d)]
         for j in range(d)]
    assert max(abs(ret[i][j]-(math.sqrt(float(q)) if i==j else 0))
               for i,j in product(range(d),repeat=2))<1e-14
    first,both=cross_pair_check(w)
    assert abs(first-float(s3))<1e-14 and abs(both-float(s2**2))<1e-14
    rows=[]
    for length in cfg["cycle_lengths"]:
        assert length>=2
        rows.append({"length":length,"generated_ring_then_accept":str(q*q),
                     "given_ring_accept":str(q),"independent_given_material":str(q*s3**(length-1)),
                     "independent_given_material_decimal":round(float(q*s3**(length-1)),14)})
    return {"dimension":d,"q":str(q),"q_decimal":round(float(q),14),
            "q_squared":str(q**2),"purity":str(s2),"third_power_sum":str(s3),
            "complete_root_entanglement_fidelity_after_accept":1,
            "independent_output_entanglement_fidelity_Bell":str(F(1,d*d)),
            "crossed_first_vertex_accept":str(s3),
            "crossed_two_vertex_accept":str(s2**2),
            "crossed_second_given_first":str(s2**2/s3),
            "independent_two_vertex_accept":str(s3**2),
            "two_prepared_cycles_both_accept_after_cross":str(q**2 * s2**2),
            "two_newly_built_cycles_both_accept_after_cross":str(q**4 * s2**2),
            "rows":rows}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    result=run(cfg)
    data=(json.dumps(result,indent=2,sort_keys=True,ensure_ascii=False)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        assert data==path.read_bytes(),"archived mismatch"
    else:
        path.write_bytes(data)
    print("PASS 2627",hashlib.sha256(data).hexdigest()[:12])


if __name__=="__main__":
    main()
