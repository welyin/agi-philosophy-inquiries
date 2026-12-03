"""Closed square histories and complete null flux of two-frequency, opposed pairs."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
# Ledger indices B-low, B-high, M-low, M-high. Entries count occupied real units.
BASE=(3,3,3,3)


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf-8"))


def run_tree(cfg):
    paths=[((0,0),(0,),BASE,F(1))]
    for department in cfg["ordered_attempts"]:
        out=[]
        for (i,j),prior,ledger,weight in paths:
            matter=department=="M"
            old=(i if matter else j)
            line=(j if matter else i)
            t=(F(1,6) if line else F(2,7))
            reverse_bright=(F(1,8) if matter else F(2,5))
            for hot,chance in ((0,1-t),(1,t)):
                transition=(F(1) if old==0 else reverse_bright) if hot!=old else F(0)
                for flip,rate in ((0,1-transition),(1,transition)):
                    if not rate:
                        continue
                    new=old^flip
                    end=(new,j) if matter else (i,new)
                    store=list(ledger)
                    store[(2 if matter else 0)+line]-=new-old
                    assert 0<=hot-(new-old)<=1
                    out.append((end,prior+(end[1],),tuple(store),weight*chance*rate))
        paths=out
    assert sum(w for _,__,___,w in paths)==1
    selected=defaultdict(F)
    ledger_by_c={}
    for (i,j),record,ledger,weight in paths:
        dl=ledger[0]+ledger[2]-6
        dh=ledger[1]+ledger[3]-6
        # H = (i+j-2ij)*E + ij*(E+J) + ij*E = (i+j-ij)*E + ij*(E+J).
        assert dl+i+j-i*j==0 and dh+i*j==0
        if (i,j)!=(0,0) or list(record)!=cfg["boundary_occupancy_record"]:
            continue
        c=ledger[0]-3
        assert ledger==(3+c,3-c,3-c,3+c)
        selected[c]+=weight*F(8,9)
        ledger_by_c[c]=ledger
    return selected,ledger_by_c


def directions(ledger,signs):
    # Result is number of PAIRS in the two equal and opposite y or z ports.
    if signs=="pooled":
        return (3,3),(3,3)
    y=[];z=[]
    for line,sign in enumerate(signs):
        b,m=ledger[line],ledger[2+line]
        y.append(b if sign==1 else m)
        z.append(m if sign==1 else b)
    return tuple(y),tuple(z)


def check_crossings():
    # Exact affine intersection including a nonzero longitudinal emission component.
    k=F(1,10); x=F(10)
    count=0
    for t in (F(-1,3),F(0),F(1,2)):
        for vx in (F(0),F(3,5),F(-5,13)):
            pair_sum=0
            for v in (vx,-vx):
                lam=(x-t*v)/(1-v)
                energy=F(1,2)
                assert lam>t
                assert lam*(1-v)*energy==(x-t*v)*energy
                pair_sum+=k*lam*(1-v)*energy
                count+=1
            assert pair_sum==k*x
    return count


def run():
    cfg=read("inputs.json")
    old=read(cfg["thermal_source"])
    assert cfg["end_test_singlet_and_octet_recoil"]==["8/9","0"]
    weights,ledgers=run_tree(cfg)
    accept=sum(weights.values())
    assert accept==F(old["ready_trial_denominators"]["prepared_00_fixed_program"]["prob_joint_accept"])
    conditional={c:w/accept for c,w in weights.items()}
    assert conditional[-1]==conditional[1]==F(1680,63067)
    e,h=math.log(2.5),math.log(5); j=h-e
    gain=F(cfg["boost_scale_in_inverse_length"])*cfg["lambda_emitter"]
    assert gain==1
    w=6*(e+h)
    rows={}
    for name,signs in (("pooled","pooled"),("aligned",(1,1)),("crossed",(1,-1))):
        moments=[0.,0.]
        mapping={}
        for c,ledger in sorted(ledgers.items()):
            y,z=directions(ledger,signs)
            assert tuple(y[i]+z[i] for i in (0,1))==(6,6)
            coeff=(y[0]-z[0],y[1]-z[1])
            contrast=coeff[0]*e+coeff[1]*h
            assert math.isclose(contrast,{"pooled":0,"aligned":-2*j*c,"crossed":2*(e+h)*c}[name],abs_tol=1e-12)
            moments[0]+=float(conditional[c])*contrast
            moments[1]+=float(conditional[c])*contrast**2
            mapping[str(c)]={"y_pair_counts_low_high":list(y),"z_pair_counts_low_high":list(z)}
        rows[name]={"spatial_source":mapping,"contrast_mean_kT":round(moments[0],10),
                    "contrast_second_moment_in_kT_squared":round(moments[1],10)}
    raw=weights[1]
    clipped=F(1)-2*raw
    detection=1-2*(1-raw)**4084+clipped**4084
    return {"round":2067,"whole_spectra_quanta_low_high":[6,6],
            "accepted_per_ready_fixed_program":str(accept),"raw_per_named_nonzero_sign":str(raw),
            "conditional_C_law":{str(c):str(p) for c,p in sorted(conditional.items())},
            "pooled_optimal_accuracy_given_accepted":str(conditional[0]),
            "pooled_min_squared_prediction_error_in_J2":str(conditional[1]+conditional[-1]),
            "settings":rows,"crossed_over_aligned_signed_conditional_mean":round(-(e+h)/j,10),
            "crossed_over_aligned_second_moment":round(((e+h)/j)**2,10),
            "max_misrouted_fraction_for_ternary_with_zero_other_error":{
                "aligned":round(j/(2*w),10),"crossed":round((e+h)/(2*w),10)},
            "both_nonzero_signs_seen_in_4084_ready_fixed_one_setting":round(float(detection),10),
            "checked_null_crossings":check_crossings()}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    data=run()
    if args.check:
        assert read("results.json")==data
    else:
        (HERE/"results.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("2067",hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:12])

