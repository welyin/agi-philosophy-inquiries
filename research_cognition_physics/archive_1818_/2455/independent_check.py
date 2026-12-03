"""Test whether an actual thermal reset cell receives the counted field energy."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def geo(mean):
    return mean/(1+mean)


def sig(x):
    return float(format(float(x), ".12g"))


def tpm_table(mean, other, retention, limit=32):
    # Restore classical number probabilities by the full passive unitary in each sector.
    table=np.zeros((limit+1,limit+1))
    x,y=geo(mean),geo(other)
    angle=math.acos(math.sqrt(retention))
    for total in range(limit+1):
        edge=np.sqrt(np.arange(1,total+1)*np.arange(total,0,-1))
        h=np.diag(edge,1)+np.diag(edge,-1) if total else np.zeros((1,1))
        w,v=np.linalg.eigh(h)
        transition=abs((v*np.exp(-1j*angle*w))@v.T)**2
        assert np.max(abs(transition.sum(axis=0)-1))<2e-14
        for n in range(total+1):
            table[n,:total+1]+=(1-x)*(1-y)*x**n*y**(total-n)*transition[:,n]
    assert abs(np.sum(table)-1)<2e-13
    return table


def compute():
    source=json.loads((HERE/"../2454/inputs.json").read_bytes())
    old=json.loads((HERE/"../2454/results.json").read_bytes())
    ne,nt,nu,nv=source["test_occupations"]
    z=geo(nu)
    variance=nu*(1+nu)
    d=8
    p=(1-z)*z**np.arange(d)/(1-z**d)
    entropy=-np.dot(p,np.log(p))
    full_entropy=(1+nu)*math.log1p(nu)-nu*math.log(nu)
    # Sender, receiver and fresh zero-mode SWAP are permutations within each total energy.
    swap=np.eye(d*d)[[j*d+i for i in range(d) for j in range(d)]]
    total=np.array([i+j for i in range(d) for j in range(d)])
    assert np.all((total[:,None]-total[None,:])*swap==0) and np.array_equal(swap@swap,np.eye(d*d))
    one_match=(1-z)/(1+z)
    rows=[]
    for row in old["rows"]:
        puv=row["material_exchange"]
        retention=1-old["optical_to_each_receiver"]-old["other_visible_to_each_receiver"]-puv
        effective=(old["optical_to_each_receiver"]*ne+old["other_visible_to_each_receiver"]*nt+puv*nv)/(1-retention)
        joint=tpm_table(nu,effective,retention)
        n,m=np.indices(joint.shape)
        mean_out=np.sum(m*joint)
        mean_k=np.sum((m-n)*joint)
        var_k=np.sum((m-n-mean_k)**2*joint)
        var_real=mean_out*(1+mean_out)+variance
        assert abs(mean_k-row["energy_gain_u"])<2e-12
        assert abs(var_real-var_k-2*retention*variance)<4e-12
        checks={}
        for k in (-1,0,1):
            in_bin=(m-n==k)
            total_k=joint[in_bin].sum()
            equal=np.sum(joint[in_bin]*(1-z)*z**n[in_bin])
            checks[str(k)]={"probability_of_field_receipt":sig(total_k),
                            "probability_thermal_cell_agrees_given_receipt":sig(equal/total_k)}
        # Couple ideal and finite preparations; bound affects probabilities, not unbounded moments.
        fail=sum(geo(v)**d for v in (ne,nt,nu,nv,nu,mean_out))
        rows.append({"phase_over_pi":row["phase_over_pi"],"mean_material_output":sig(mean_out),
                     "mean_field_receipt_and_cell_receipt":sig(mean_k),
                     "field_receipt_variance":sig(var_k),"thermal_cell_receipt_variance":sig(var_real),
                     "excess_variance":sig(var_real-var_k),"ideal_vs_finite_bad_mass_union_ceiling":sig(fail),
                     "bins":checks})
    # Direction-independent control and bath difference for a closed four-mode real energy mixer.
    fourier=np.exp(2j*np.pi*np.outer(np.arange(4),np.arange(4))/4)/2
    assert np.allclose(fourier.conj().T@fourier,np.eye(4))
    bulk={}
    for n,m in [(1,0),(0,1),(0,0),(1,1)]:
        def rest_gain(first):
            outgoing=abs(fourier)**2@np.array([first,nu,nu,nu])
            return np.sum(outgoing[1:])-3*nu
        actual=rest_gain(m)
        control=rest_gain(n)
        assert abs(actual-control-.75*(m-n))<1e-14
        bulk[f"{n}_to_{m}"]={"rest_three_gain_quanta":sig(actual),"matched_control":sig(control),
                              "difference":sig(actual-control)}
    return {"round":2455,"independent":True,"mean_initial":nu,"thermal_ratio":z,
            "thermal_reset_exact_agreement":sig(one_match),"receipt_discrepancy_variance":sig(2*variance),
            "correlation_cost_fresh_pair_nats":sig(full_entropy),
            "reversible_free_energy_lower_bound_over_quantum":sig(full_entropy/-math.log(z)),
            "eight_level_AGREEMENT_without_scattering_overflow_conditioning":sig(p@p),
            "eight_level_fresh_pair_mutual_information":sig(entropy),
            "uniform_match_acceptance_ceiling_eight_levels":sig(p[-1]),
            "four_mode_passive_heat_delivery":bulk,"parent_scatterers":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    raw=(json.dumps(compute(),indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()
    target=HERE/"independent_results.json"
    if args.check or target.exists():
        assert raw==target.read_bytes()
    else:
        with target.open("xb") as f:
            f.write(raw)
    print("2455 independent",hashlib.sha256(raw).hexdigest()[:12])
