from pathlib import Path
import argparse
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parent
I = json.loads((ROOT/"independent_inputs.json").read_text(encoding="utf8"))


def tilings(n):
    a,b=1,1
    for _ in range(n):
        a,b=b,a+b
    return a


def build_counts(n,edge):
    z=tilings(n)
    sectors=tilings(edge-1)*tilings(n-edge-1)
    monomer=tilings(edge-1)*tilings(n-edge)
    return z,sectors,monomer


def small_chain(n,edge):
    def masks(i):
        if i>=n:
            yield 0
            return
        yield from masks(i+1)
        if i+1 < n:
            for m in masks(i+2):
                yield m|(1<<i)
    valid=set(masks(0))
    bit=1<<(edge-1)
    active=sum((s^bit) in valid for s in valid)
    monomer=sum(s&(bit|bit>>1)==0 for s in valid)
    z,p,m=build_counts(n,edge)
    assert (len(valid),active,monomer)==(z,2*p,m)


def distribution(active,pm,bias=0.):
    flip = I["initial_flip_matrix_element"]
    step = I["mass_step_energy_over_kappa"]
    h0=np.array([[0.,flip],[flip,0.]])
    e0,v0=np.linalg.eigh(h0)
    e1,v1=np.linalg.eigh(h0+np.diag([step,0.]))
    weights=abs(v1.T@v0)**2
    out=[(step,pm-active/2),(0.,1-pm-active/2)]
    for j in range(2):
        sign=-1 if j==0 else 1
        for k in range(2):
            p=active*(1+sign*bias)/2*weights[k,j]
            out.append((float(e1[k]-e0[j]),float(p)))
    out.sort()
    assert math.isclose(sum(p for w,p in out),1)
    return out


def compute():
    n=I["number_matter_sites"]
    edge=I["active_link_left_one_based"]
    other=I["compensator_link_left_one_based"]
    for length in range(4,12):
        for i in range(1,length):
            small_chain(length,i)
    z,p,m=build_counts(n,edge)
    active=2*p/z
    pm=m/z
    oth=2*build_counts(n,other)[1]/z
    mixing=oth/(active+oth)
    assert math.isclose(mixing*active,(1-mixing)*oth)
    thermal=distribution(active,pm)
    nont=distribution(active,pm,mixing)
    ln=math.sqrt(5)
    gap=(3-ln)/4
    rare=active*(1-2/ln)/2
    assert math.isclose(sum(p for w,p in thermal if w<0 or w>.5),rare)
    assert math.isclose(thermal[0][0],-(1+ln)/4)
    moment=lambda t,k: sum(p*w**k for w,p in t)
    assert math.isclose(moment(thermal,1),.5*pm)
    assert math.isclose(moment(thermal,2),.25*pm)
    assert math.isclose(moment(thermal,3),.125*pm)
    assert math.isclose(moment(thermal,4),.0625*pm + active/16)
    assert 4*I["energy_error_each_over_kappa"]<gap
    return {"sector_dimension":z,"two_by_two_active_blocks":p,"active_fraction":active,
            "central_site_matter_fraction":pm,"other_link_active_fraction":oth,
            "TPM_thermal_rows_work_over_kappa_and_probability":thermal,
            "fraction_off_two_occupation_work_values":active,"fraction_outside_occupation_work_interval":rare,
            "strict_max_single_energy_error_for_all_active_peaks_to_disjoin_old_model":gap/4,
            "mean_and_next_three_raw_moments": [moment(thermal,i) for i in range(1,5)],
            "independent_perfect_trials_95pct_see_one_outside_interval":
               math.ceil(math.log(.05)/math.log1p(-rare)),
            "nonthermal_control":{"mix_central_positive":mixing,
              "energy_after_isolation_over_kappa":mixing*active/2,
              "TPM_rows":nont,"negative_work_probability_ratio":nont[0][1]/thermal[0][1]}}


def close(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)): return len(a)==len(b) and all(close(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-13,rel_tol=1e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=compute()
    path=ROOT/"independent_results.json"
    if args.check:
        assert close(result,json.loads(path.read_text(encoding="utf8")))
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("3847 isolated-link work distribution, resolution and energy-balanced control verified")
