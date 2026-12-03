"""Recover hidden pair probabilities from real two-shell endpoint mass data."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent


def pair_law(p, q, z):
    probabilities = [(0,0,1-p-q+z),(1,0,p-z),(0,1,q-z),(1,1,z)]
    assert min(v for _,_,v in probabilities)>=0 and sum(v for _,_,v in probabilities)==1
    return probabilities


def invert(M):
    size = len(M)
    mat = [row[:] + [F(i==j) for j in range(size)] for i,row in enumerate(M)]
    for col in range(size):
        pivot = next(j for j in range(col,size) if mat[j][col])
        mat[col],mat[pivot] = mat[pivot],mat[col]
        scale = mat[col][col]
        mat[col] = [x/scale for x in mat[col]]
        for j in range(size):
            if j!=col:
                factor=mat[j][col]
                mat[j]=[x-factor*y for x,y in zip(mat[j],mat[col])]
    return [row[size:] for row in mat]


def multiply(row, vec):
    return sum(a*b for a,b in zip(row,vec))


def matrix_norm(mat):
    return max(sum(map(abs,row)) for row in mat)


def entropy(p,q,z):
    return sum(float(v)*math.log(float(v/((p if x else 1-p)*(q if y else 1-q))))
               for x,y,v in pair_law(p,q,z) if v)


def measure(r,bins,priors,initial,p,q,zs):
    el,de,il,di = initial
    avg={"pre_out":0,"pre_in":0,"post_out":0,"post_in":0,
         "future_middle_mass":0,"future_expansion_product":0}
    for b,w,z in zip(bins,priors,zs):
        for x,y,prob in pair_law(p,q,z):
            e,h = el+de*x, il+di*y
            inside,between,outside = b-e,b,b+h
            assert 0<=inside and 2*outside<r
            # Infer the fourth independent mass from the four metric factors.
            Ffuture=(r-2*inside)*(r-2*outside)/(r*(r-2*between))
            middle=(1-Ffuture)*r/2
            out_post, in_post = outside-middle,middle-inside
            assert out_post>0 and in_post>0 and e+h==out_post+in_post
            assert e-out_post==2*e*h/(r-2*b)
            for k,val in dict(pre_out=e,pre_in=h,post_out=out_post,post_in=in_post,
                              future_middle_mass=middle,future_expansion_product=-2*Ffuture/r**2).items():
                avg[k]+=w*prob*val
    avg["half_transfer"]=(avg["pre_out"]-avg["post_out"])/2
    assert (avg["future_middle_mass"]-multiply(priors,bins)
            -avg["pre_in"]+avg["pre_out"])/2==avg["half_transfer"]
    return avg


def convert(obj):
    if isinstance(obj,dict):
        return {k:convert(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [convert(v) for v in obj]
    if isinstance(obj,F):
        return str(obj)
    if isinstance(obj,float):
        return round(obj,12)
    return obj


def run():
    cfg=json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    vec=lambda k:[F(a) for a in cfg[k]]
    b,prior,z=vec("mass_bins"),vec("prior"),vec("conditional_joint")
    p,q=F(cfg["p_out"]),F(cfg["p_in"])
    radii=vec("calibration_radii")
    held=F(cfg["held_radius"])
    initial=[F(cfg[k]) for k in ("outgoing_low","outgoing_increment","incoming_low","incoming_increment")]
    e0,de,i0,di=initial
    assert sum(prior)==1
    A=[[1/(r-2*m) for m in b] for r in radii]
    inverse=invert(A)
    observed=[measure(r,b,prior,initial,p,q,z) for r in radii]
    y=[rec["half_transfer"] for rec in observed]
    products=[multiply(row,y) for row in inverse]
    known=e0*i0+de*i0*p+di*e0*q
    zhat=[(a/w-known)/(de*di) for a,w in zip(products,prior)]
    assert zhat==z
    held_row=[1/(held-2*m) for m in b]
    weights=[multiply(held_row,list(col)) for col in zip(*inverse)]
    held_rec=measure(held,b,prior,initial,p,q,z)
    held_y=multiply(weights,y)
    assert held_y==held_rec["half_transfer"]
    polynomial=lambda r:math.prod(r-2*m for m in b)
    lagrange=[polynomial(r)/polynomial(held)*math.prod((held-other)/(r-other)
              for other in radii if other!=r) for r in radii]
    assert lagrange==weights
    z2=[x+d for x,d in zip(z,vec("comparison_change"))]
    assert multiply(prior,z)==multiply(prior,z2)
    second=[measure(r,b,prior,initial,p,q,z2) for r in radii+[held]]
    assert second[1]["half_transfer"]==y[1] and second[-1]["half_transfer"]!=held_y
    exact_err=F(cfg["error_y_abs"])
    er,eb=map(F,[cfg["bounded_errors"]["actual_area_radius"],cfg["bounded_errors"]["fitted_mass_b"]])
    max_product=(e0+de)*(i0+di)
    eta=er+2*eb
    kernel_input_err=max(sum(w*max_product*eta/((r-2*m)*(r-2*m-eta))
                         for w,m in zip(prior,b)) for r in radii)
    joint_err=matrix_norm(inverse)*(exact_err+kernel_input_err)/(min(prior)*de*di)
    return convert(dict(round=2611,model_only=True,
        calibration_records=observed,calibration_matrix=A,inverse=inverse,
        inverse_infty_norm=matrix_norm(inverse),condition_infty=matrix_norm(A)*matrix_norm(inverse),
        weighted_conditional_products=products,recovered_conditional_joint=zhat,
        heldout_weights=weights,heldout_weights_l1=sum(map(abs,weights)),
        predicted_half_transfer=held_y, independently_computed_heldout=held_rec,
        numerical_heldout={k:float(v) for k,v in held_rec.items()},
        conditional_information_nats=[entropy(p,q,u) for u in z],
        mean_conditional_information_nats=sum(float(w)*entropy(p,q,u) for w,u in zip(prior,z)),
        aggregate_information_nats=entropy(p,q,multiply(prior,z)),
        competitor=dict(z=z2,same_aggregate_joint=multiply(prior,z2),
            half_transfers_at_three_calibration_radii_then_held=[r["half_transfer"] for r in second],
            difference_in_held_postout=float(second[-1]["post_out"]-held_rec["post_out"])),
        error_budget=dict(exact_locations_joint_probability_bound=float(
            matrix_norm(inverse)*exact_err/(min(prior)*de*di)),
            kernel_systematic_before_inversion=float(kernel_input_err),
            joint_probability_error_with_location_errors=float(joint_err),
            minimum_exterior_horizon_margin=min(radii)-2*(max(b)+i0+di))))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    body=json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    dest=HERE/"results.json"
    if args.check:
        if json.loads(dest.read_text(encoding="utf8"))!=result:
            raise SystemExit("2611 primary reference differs")
    else:
        dest.write_text(body,encoding="utf8")
    print("2611 primary",hashlib.sha256(body.encode()).hexdigest()[:12])
