"""Endpoint coincidences directly from published moments; finite source-window certificate."""
import argparse
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import numpy as np


HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def exact(x):
    return Fraction(x).limit_denominator(1_000_000)


def populations(p):
    pos=read(HERE/p["positive_sufficient_statistics"])
    rows=[]
    for row,background,time,den,n,c in pos["positive"]:
        if row in p["positive_inconsistent_excel_rows"]:
            continue
        c9=Fraction(c[0],2*den)+sum((-1)**r*Fraction(c[r],den) for r in range(1,9))
        both=Fraction(n[0]-n[-1],den)-1+c9
        assert 0<=both<=1
        rows.append([row,background,time,str(both)])

    neg=read(HERE/p["negative_sufficient_statistics"])
    negative=[]
    for time,ns,g,total,visible_pairs in neg["negative"]:
        left=exact(ns[0])-1
        near=left+exact(ns[1])-1
        right=1-exact(ns[-1])
        g8=exact(g[8])
        lo=max(0,left+right-1,g8-near)
        hi=min(left,right,g8)
        assert 0<=lo<=hi
        negative.append([time,str(lo),str(hi)])
        if time==2:
            outcomes=[]
            for witness in p["negative_t2_feasible_pairs"]:
                d=np.array([[int(bit) for bit in key] for key in witness])
                freq=np.array(list(witness.values()))
                assert freq.sum()==23
                plus=np.pad(d,((0,0),(0,1)))
                minus=np.pad(d,((0,0),(1,0)))
                hole=(plus+minus)[:,1:]
                assert np.all(d[:,:-1]*d[:,1:]==0)
                assert np.allclose(freq@(1+plus-minus)/23,ns,atol=1e-13,rtol=0)
                for r in range(9):
                    assert abs(freq@(hole[:,:9-r]*hole[:,r:]).mean(axis=1)/23-g[r])<2e-13
                assert abs(freq@d.sum(1)/23-total)<1e-12
                assert abs(freq@hole.sum(1)/46-visible_pairs)<1e-12
                outcomes.append(int(freq@(d[:,0]*d[:,-1])))
            assert sorted(outcomes)==[0,1]
    return rows,negative


def roots(x):
    if abs(x)<1:
        return x-1j*math.sqrt(1-x*x)
    return x+math.copysign(math.sqrt(x*x-1),x)


def window_bound(F,nu,base,J,window,step):
    # Inverse outward roots are differentiable on the complete certified window.
    omega=math.hypot(nu,2*F)
    gap=base+(omega-nu)/2
    angle=math.atan2(2*F,nu)/2
    cs,sn=math.cos(angle),math.sin(angle)
    rot=np.array([[cs,sn],[-sn,cs]])
    r=step/2
    lower=1.
    for E in np.linspace(-window,window,1+round(2*window/step)):
        y=np.array([roots((x-E)/(2*J)) for x in (0,omega,gap,gap+nu)])
        A=np.block([[np.diag(y[:2]),-rot.T],[-rot,np.diag(y[2:])]])
        b=np.array([2j*y[0].imag,0,0,0])
        u=np.linalg.solve(A,b)
        inv=1/np.linalg.svd(A,compute_uv=False)[-1]
        # Uniform bounds for |dy/dE|, both channel types, and |db/dE|.
        ymax=max(abs(gap+window),window)/(2*J)
        ymin=(nu-window)/(2*J)
        assert 1/(2*J*math.sqrt(1-ymax*ymax))<.041
        assert (1+ymin/math.sqrt(ymin*ymin-1))/(2*J)<.041
        assert 2*(window/(2*J))/(2*J*math.sqrt(1-(window/(2*J))**2))<.002
        delta=.041*r
        assert inv*delta<1
        error=inv/(1-inv*delta)*(.002*r+delta*np.linalg.norm(u))
        x_right=(abs(gap-E)+r)/(2*J)
        lower=min(lower,math.sqrt(1-x_right**2)*max(0,abs(u[2])-error)**2)
    return lower


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    p=read(HERE/"independent_inputs.json")
    positive,negative=populations(p)
    model=read(HERE/p["models"])
    old=read(HERE/p["central_scattering"])
    nu=model["nu_over_h_Hz"]
    lam=model["lambda_Hz"]
    J=model["source_hopping_Hz"]
    def force(c):
        return np.sign(c)*math.sqrt(lam*c*c*(nu+lam*c*c))
    event=[x for x in old["all_89"] if -4 in x["bonds"] and 4 in x["bonds"]]
    t0=min(x["collective_T_and_gap"][0] for x in event)
    lo=min(window_bound(sum(force(c) for c in x["bonds"]),nu,model["base_gap_Hz"],
                        J,p["incoming_energy_halfwidth_Hz"],p["response_grid_step_Hz"])
           for x in event)
    safe=math.floor((lo-1e-8)*1000)/1000
    assert len(event)==13 and all(x["segmented_T_and_gap"][1]>=68 for x in event)
    prob=np.array([float(Fraction(x[-1])) for x in positive])
    b=p["budget"]
    launch_error=b["bad_launch_or_device_absolute_probability"]+b["misread_transmission"]
    joint_error=launch_error+2*b["misread_each_endpoint"]
    repeat=np.maximum(prob-b["accepted_matter_endpoint_probability_repeat_error"],0)
    assert len(positive)==76 and np.all(prob>0)
    margins={}
    for bg in sorted({row[1] for row in positive}):
        vals=[Fraction(x[-1]) for x in positive if x[1]==bg]
        margins[str(bg)]=[str(min(vals)),str(max(vals)),len(vals)]
    result={"positive_rows":[*positive],"positive_min_max_count_by_chi":margins,
            "negative_time_lower_upper":negative,"coincidence_configurations":len(event),
            "minimum_collective_T_center":round(t0,10),"collective_gap_range_Hz":[4,12],
            "minimum_segmented_gap_Hz":68,"collective_T_window_certified_lower":safe,
            "weakest_joint_collective_lower":round(min(repeat)*safe-joint_error,6),
            "strongest_joint_segmented_upper":round(joint_error,6),
            "disjoint_source_only_rows_nominal_center":int(sum(prob*t0>1-prob)),
            "disjoint_source_only_rows_with_budgets":int(sum(repeat*safe-launch_error>
                                                           1-repeat+launch_error)),
            "joint_event_rows_with_budgets":int(sum(repeat*safe-joint_error>joint_error))}
    path=HERE/"independent_results.json"
    if args.check:
        assert result==read(path)
        print("3867 independent results verified")
    else:
        path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
