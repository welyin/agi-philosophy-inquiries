"""Can symmetric accidental counts alone dilute the same polarization fringe?"""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def clip(poly, n, c):
    if not poly: return []
    output=[]
    previous=poly[-1]; old=previous@n-c
    for current in poly:
        v=current@n-c
        if (old<=0)!=(v<=0):
            output.append(previous+(current-previous)*(old/(old-v)))
        if v<=0: output.append(current)
        previous,old=current,v
    return output


def ratio_interval(a,sa,b,sb,box,cap):
    xlo,xhi=a-1-box*sa,a-1+box*sa
    ylo,yhi=b-1-box*sb,b-1+box*sb
    if xlo<=0<=xhi and ylo<=0<=yhi: return (-cap,cap)
    verts=list(itertools.product([xlo,xhi],[ylo,yhi]))
    feasible=[(x-y)/(x+y) for x,y in verts if x+y>0]
    if not feasible: return None
    infpt=[x for x in [xlo,xhi] if ylo<=-x<=yhi]+[-y for y in [ylo,yhi] if xlo<=-y<=xhi]
    lo=-cap if any(x<0 for x in infpt) else max(-cap,min(feasible))
    hi=cap if any(x>0 for x in infpt) else min(cap,max(feasible))
    return (lo,hi) if lo<=hi else None


def distance_to_origin(poly):
    if len(poly)==0: return math.inf
    cross=lambda p,q:p[0]*q[1]-p[1]*q[0]
    sides=[cross(p,q) for p,q in zip(poly,poly[1:]+poly[:1])]
    if len(poly)>=3 and sum(sides)>0 and min(sides)>=0:
        return 0.
    best=math.inf
    for p,q in zip(poly,poly[1:]+poly[:1]):
        dv=q-p
        if dv@dv>0: near=p+np.clip(-p@dv/(dv@dv),0,1)*dv
        else: near=p
        best=min(best,float(np.linalg.norm(near)))
    return best


def polygon(table,f,box,cap):
    poly=[np.array(p,dtype=float) for p in [(-cap,-cap),(cap,-cap),(cap,cap),(-cap,cap)]]
    for t,a,sa,b,sb in table:
        inter=ratio_interval(a,sa,b,sb,box,cap)
        if inter is None: return []
        phi=2*np.pi*f*t
        n=np.array([np.cos(phi),np.sin(phi)])
        poly=clip(clip(poly,n,inter[1]),-n,-inter[0])
        if not poly:return []
    return poly


def min_box(rows,f,cap):
    def fits(v): return distance_to_origin(polygon(rows,f,v,cap)) <= cap+1.e-12
    lo,hi=0.,4.
    assert fits(hi)
    for _ in range(39):
        mid=(lo+hi)/2
        if fits(mid):hi=mid
        else:lo=mid
    return hi


def sample_requirement(a, b, error):
    # Pass the phase-only model if the number of ZZ mismatches is <= k.
    for n in range(1,401):
        for k in range(n+1):
            def prob_at_most_k(p):
                return sum(math.comb(n,i)*(1-p)**i*p**(n-i) for i in range(k+1))
            phase_error=1-prob_at_most_k(a)
            exchange_error=prob_at_most_k(b)
            if max(phase_error,exchange_error)<=error:
                return {"accepted_pairs":n,"max_mismatches_for_phase":k,
                        "worst_phase_error":phase_error,"worst_replacement_error":exchange_error}
    raise ValueError("decision threshold not found")


def compute(a):
    raw=np.asarray(json.loads((HERE/a["source"]).read_text(encoding="utf-8"))["sheets"][a["sheet"]]["data"])
    times=np.unique(raw[:,0])
    tab=np.asarray([raw[raw[:,0]==t].mean(axis=0) for t in times])
    low,mid=a["short_mid_end_us"]
    # Each setting and each original observable can move by its printed width.
    # Arithmetic means of their boxes give a conservative bound with unrestricted correlations.
    f=a["signed_frequency_MHz"]
    masks={"early":times<=low,"middle":(times>low)&(times<=mid),"late":times>mid,
           "early_middle":times<=mid,"all":np.ones(len(times),dtype=bool)}
    t,s,err_s,d,err_d=tab.T
    norm=s+d-2
    ratio=(s-d)/norm
    train=masks["early"]
    xy=np.array([np.cos(2*np.pi*f*t),np.sin(2*np.pi*f*t)]).T
    # Linear contrast least squares, never inverse-weight a vanishing denominator.
    fit=np.linalg.lstsq(norm[train,None]*xy[train],(s-d)[train],rcond=None)[0]
    candidate=1/(1-a["candidate_h"])
    widths={k:{"relaxed_amplitude":min_box(tab[mask],f,a["disk_envelope_for_h_free"]),
               "registered_h":min_box(tab[mask],f,candidate)} for k,mask in masks.items()}
    needed=[]
    for _,a0,sa,b0,sb in tab:
        left,right=ratio_interval(a0,sa,b0,sb,1.,10)
        needed.append(max(0,left,-right))
    min_amplitude=max(needed)
    nearest_frequency_cases={str(freq):{"registered_h":min_box(tab,freq,candidate),
                                        "relaxed_amplitude":min_box(tab,freq,10)}
                             for freq in [8.0,8.2,8.25]}
    summary={}
    for name in ("early","middle","late"):
        mask=masks[name]
        signed=norm*(xy@fit)
        sign=np.sign(signed[mask])
        summary[name]={"mean_same_plus_different_minus_two":np.mean(norm[mask]),
                       "correct_difference_signs":int(sum(sign*(s-d)[mask]>0)),
                       "prediction_signed_mean":np.mean(abs(signed[mask])),
                       "observed_signed_mean":np.mean(sign*(s-d)[mask]),
                       "locally_finite_ratio_intervals_at_one_box":int(sum(norm[mask]>(err_s+err_d)[mask]))}
    # Saturated probability ledger: two candidate channels agree on all measured transverse outcomes.
    params=a["illustration"]
    h,r,late_v=(params[k] for k in ("herald_probability","total_read_probability","late_retained_fraction"))
    raw_t, same, _, different, _=raw.T
    same_read=(same+different)*r/2
    untagged=(r-h*same_read)/(1-h)
    retained=np.where(raw_t<=mid,1.,late_v)
    cosphi=(same-different)/(same+different)/retained
    assert np.all(abs(cosphi)<=1) and np.all((untagged>=0)&(untagged<=1)) and np.all(same_read<=1)
    z=np.diag([1.,-1.]); ident=np.eye(2); bell=np.array([1,0,0,1])/math.sqrt(2)
    bell_rho=np.outer(bell,bell)
    zz=np.kron(z,z);xx=np.kron(np.fliplr(ident),np.fliplr(ident))
    last=[]
    for label,rho in [("phase",late_v*bell_rho+(1-late_v)*np.diag(np.diag(bell_rho))),
                      ("replace",late_v*bell_rho+(1-late_v)*np.eye(4)/4)]:
        zz_same=(1+float(np.trace(rho@zz)))/2
        v=float(np.trace(rho@xx))
        simulated_same=(same_read/r)*(1+np.where(raw_t<=mid,1.,v)*cosphi)
        simulated_diff=(same_read/r)*(1-np.where(raw_t<=mid,1.,v)*cosphi)
        discrepancy=max(np.max(abs(simulated_same-same)),np.max(abs(simulated_diff-different)))
        assert discrepancy<1.e-12
        last.append({"label":label,"ZZ_matching":zz_same,"XX_at_reference":v,
                     "reproduced_S6_rows":len(raw)})
    tol=params["zz_correct_systematic"]
    floor=sample_requirement(last[0]["ZZ_matching"]-tol,last[1]["ZZ_matching"]+tol,params["error_probability_each"])
    return {"unique_delays":len(times),"normalization_by_time":norm.tolist(),
            "central_ratio_by_time":ratio.tolist(),"training_harmonic_coefficients":fit.tolist(),
            "time_window_data":summary,"smallest_common_error_box_multipliers":widths,
            "frequency_sensitivity_MHz":nearest_frequency_cases,
            "one_box_frequency_free_min_h":max(0,1-1/min_amplitude),
            "one_box_min_h_from_time_us":times[np.argmax(needed)],
            "saturated_ledger":{"common_read_given_herald_range":[min(same_read),max(same_read)],
                               "common_read_given_no_herald_range":[min(untagged),max(untagged)],
                               "max_abs_required_cosine":max(abs(cosphi)),
                               "channels":last,"independent_ZZ_threshold":floor}}


def compact(x):
    if isinstance(x,dict):return {k:compact(v) for k,v in x.items()}
    if isinstance(x,list):return [compact(v) for v in x]
    if isinstance(x,(np.floating,float)):return float(format(x,".9g"))
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    vals=compact(compute(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    path=HERE/"results.json"
    if args.check:
        if vals!=json.loads(path.read_text(encoding="utf-8")):raise SystemExit("3740 mismatch")
        print("3740 main: OK")
    else:
        path.write_text(json.dumps(vals,indent=2)+"\n",encoding="utf-8")
