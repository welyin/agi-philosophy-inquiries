"""Magnitude-only APV consistency and charge-redefinition tests."""
import argparse
import itertools
import json
import math
from pathlib import Path


HERE=Path(__file__).resolve().parent
ATOMIC_FIELD_MV_PER_CM=5.14220675112e12
QY=abs(70*.071-104*.989)
QC=abs(55*.071-78*.989)
C=(11.,2.24,.8977,27.139,23.89,1.5935,24.12)
D=(1.4,.12,.0040,.042,.11+.06,.0056,.10+.06)


def measure(v):
    ey,by,ec,bc,y,c,y176=v
    ky=1e3*(ey*1e-10/97.71)/(by*1e-8)
    kc=ATOMIC_FIELD_MV_PER_CM*(ec*1e-11/78)/bc
    gy,gc=y/(ky*QY),c/(kc*QC)
    plus=37/26*y+7/13*ky/kc*c
    minus=37/26*y-7/13*ky/kc*c
    aa=abs(minus)
    bb=abs(plus)
    return dict(ky=ky,kc=kc,gY=gy,gCs=gc,Cs_pred_from_174=gy*kc*QC,
                scale_Cs_to_Y=gc/gy,required_Yb_174_reference_amplitude=ey*gy/gc,
                predicted_176_if_Cs_Y_same_sign=aa,predicted_176_if_Cs_Y_opposite_sign=bb,
                observed_176_minus_same=y176-aa,observed_176_minus_opposite=y176-bb)


def envelope(n):
    # Absolute error ranges for the two signed charge branches are monotone here;
    # retain the lower limit zero if the underlying signed interval crosses it.
    settings=[(x-n*d,x+n*d) for x,d in zip(C,D)]
    rows=[measure(v) for v in itertools.product(*settings)]
    assert min(37/26*v[4]-7/13*r["ky"]/r["kc"]*v[5]
               for v,r in zip(itertools.product(*settings),rows))>0
    keys=("gY","gCs","Cs_pred_from_174","predicted_176_if_Cs_Y_same_sign",
          "predicted_176_if_Cs_Y_opposite_sign","observed_176_minus_same","observed_176_minus_opposite")
    return {k:[min(x[k] for x in rows),max(x[k] for x in rows)] for k in keys}


def make():
    base=measure(C)
    # Independent charge solution: both unknown signed charge coefficients are free.
    inferred=[]
    for sign in (1,-1):
        y=C[4]/base["ky"]
        cs=sign*C[5]/base["kc"]
        p=(104*cs-78*y)/260
        n=(55*y-70*cs)/260
        assert math.isclose(70*p+104*n,y)
        assert math.isclose(55*p+78*n,cs)
        obs=base["ky"]*abs(70*p+106*n)
        keyed="predicted_176_if_Cs_Y_same_sign" if sign==1 else "predicted_176_if_Cs_Y_opposite_sign"
        assert abs(obs-base[keyed])<1e-12
        inferred.append(dict(relative_charge_sign=sign,q_proton_in_gauge=p,q_neutron_in_gauge=n,
                             proton_over_neutron=p/n,predicted_176=obs))
    variants={}
    for key,idx,val in (("Yb_Stalnaker_combined_2006",1,2.19),("Cs_Bennett_M1_beta",3,26.957),
                        ("Cs_2023_direct_theory_beta",3,27.023),
                        ("Yb_Das_reduced_element_1p33",0,1.33*97.71/math.sqrt(3)/10)):
        c=list(C);c[idx]=val
        variants[key]=measure(c)["Cs_pred_from_174"]
    intervals={str(n):envelope(n) for n in (1,2)}
    assert intervals["2"]["gCs"][0]>intervals["2"]["gY"][1]
    assert intervals["1"]["observed_176_minus_same"][0]>0 and intervals["1"]["observed_176_minus_opposite"][1]<0
    return dict(magnitude_units="all external-field ratios in mV/cm; 174Yb amplitude in 1e-10 ea0",
                adopted_charges=[QY,QC],central=base,independent_charge_fit=inferred,
                finite_boxes=intervals,alternative_one_factor_predictions=variants)


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,rel_tol=5e-12,abs_tol=1e-12)


if __name__=="__main__":
    c=argparse.ArgumentParser()
    c.add_argument("--check",action="store_true")
    opts=c.parse_args()
    data=make()
    path=HERE/"independent_results.json"
    if opts.check:
        assert same(data,json.loads(path.read_text(encoding="utf8")))
        print("PASS: independent atomic-field units, magnitude branches, finite uncertainty and two-charge refits")
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
