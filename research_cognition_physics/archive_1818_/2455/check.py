"""From equilibrium calibration to the full signed exchange law and a finite receiving body."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def raw_distribution(kappa, n_u, n_b, cutoff):
    ratios = [x/(1+x) for x in (n_u,n_b)]
    angle = math.asin(math.sqrt(kappa))
    weights = {k:0. for k in range(-cutoff,cutoff+1)}
    for total in range(cutoff+1):
        grid=np.arange(total+1)
        step=np.sqrt(grid[1:]*(total-grid[:-1]))
        eig,vec=np.linalg.eigh(np.diag(step,1)+np.diag(step,-1))
        transform=(vec*np.exp(-1j*angle*eig))@vec.T
        population=(1-ratios[0])*(1-ratios[1])*ratios[0]**grid*ratios[1]**(total-grid)
        joint=abs(transform)**2*population[None,:]
        for change in range(-total,total+1):
            weights[change]+=float(np.diagonal(joint,offset=-change).sum())
    r=max(ratios)
    tail=(cutoff+2)*r**(cutoff+1)/(1-r)**2
    assert abs(1-sum(weights.values()))<=tail+1e-12
    return weights,tail


def compute(cfg):
    prev=json.loads((HERE/cfg["parent_calibration"]).read_bytes())
    inp=json.loads((HERE/cfg["parent_inputs"]).read_bytes())
    nu=inp["test_occupations"][2]
    ne,nt,_,nv=inp["test_occupations"]
    ref=inp["equilibrium_occupation"]
    to_e=prev["optical_to_each_receiver"]
    to_t=prev["other_visible_to_each_receiver"]
    count,j=cfg["body_units"],cfg["initial_shell"]
    dim=math.comb(count,j)
    positive=math.comb(count,j+1)
    negative=math.comb(count,j-1)
    efficiency=min(1,negative/dim)
    rows=[]
    for reading in prev["rows"]:
        kappa=reading["equilibrium_number_change_variance"]/(2*ref*(1+ref))
        to_v=kappa-to_e-to_t
        nb=(to_e*ne+to_t*nt+to_v*nv)/kappa
        alpha=kappa*nb*(1+nu)
        beta=kappa*nu*(1+nb)
        denominator=1+alpha+beta
        discriminant=math.sqrt(denominator**2-4*alpha*beta)
        p0=1/discriminant
        up=2*alpha/(denominator+discriminant)
        down=2*beta/(denominator+discriminant)
        assert abs(p0*(1+up/(1-up)+down/(1-down))-1)<1e-12
        measured,tail=raw_distribution(kappa,nu,nb,cfg["fock_max_total"])
        for k,raw in measured.items():
            exact=p0*(up if k>=0 else down)**abs(k)
            assert abs(exact-raw)<=tail+1e-12
        plus,minus=p0*up,p0*down
        assert abs(alpha-beta-reading["energy_gain_u"])<3e-12
        area_signed=plus-efficiency*minus
        if reading["phase_over_pi"]==0:
            assert (alpha-beta)<0<area_signed
        rows.append(dict(phase_over_pi=reading["phase_over_pi"],zero_transfer=round(p0,10),
            gain_one=round(plus,10),lose_one=round(minus,10),
            probability_all_other_steps=round(1-p0-plus-minus,10),
            unconditional_port_mean=round(alpha-beta,10),
            accepted_area_step_mean_over_all_launches=round(area_signed,10),
            funded_area_event_fraction=round(plus+efficiency*minus,10)))
    return dict(round=2455,body_dimensions=[negative,dim,positive],
                max_unlabelled_loss_step_fraction_in_uniform_shell=round(efficiency,10),
                minimal_extra_memory_dimension_for_every_loss_step=math.ceil(dim/negative),
                geometrical_sign_read_fidelity_if_accepted=round((1+math.erf(cfg["mechanical_shift_over_width"]/math.sqrt(2)))/2,10),
                rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    replay=p.parse_args().check
    data=compute(json.loads((HERE/"inputs.json").read_bytes()))
    dest=HERE/"results.json"
    if dest.exists() or replay:
        assert json.loads(dest.read_bytes())==data
    else:
        dest.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("2455 primary",hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:12])
