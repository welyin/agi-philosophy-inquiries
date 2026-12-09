"""What number counting can resolve, and what an independent phase-basis measurement adds."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def negativity(rho):
    pt=rho.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
    return -min(0.,np.linalg.eigvalsh(pt).clip(max=0).sum())


def calculate(cfg):
    mem=cfg["mechanical_memory"]
    lifetime=mem["T1_ns"]
    line_mhz=1e3/(2*np.pi*lifetime)
    delay=mem["hold_time_ns"]
    charge=cfg["number_transducer_example"]
    eta,detect,bg=(charge[k] for k in ("transfer_probability","click_given_excitation","common_background_probability"))
    bell=np.array([1.,0.,0.,1.])/np.sqrt(2)
    rho_bell=np.outer(bell,bell)
    stay=np.diag([1.,np.sqrt(eta)])
    lost=np.array([[0.,np.sqrt(1-eta)],[0.,0.]])
    ops=[np.kron(np.eye(2),op) for op in (stay,lost)]
    choi=sum(op @ rho_bell @ op.T for op in ops)
    dephased=choi*np.tile(np.eye(2),(2,2))
    click=np.diag([bg,bg+(1-bg)*detect])
    diffs=[]
    for phase in charge["phases_tested"]:
        for halfangle in np.pi*np.array(charge["pulse_angles_in_pi"])/2:
            psi=np.array([np.cos(halfangle),np.exp(1j*phase)*np.sin(halfangle)])
            rho=np.outer(psi,psi.conj())
            optical=stay@rho@stay.T+lost@rho@lost.T
            differences=np.trace(click@(optical-np.diag(np.diag(optical))))
            diffs.append(abs(differences))
    np.testing.assert_allclose(negativity(choi),eta/2)
    assert max(diffs)==0
    fidelities=cfg["conditional_bell_fidelity_lower_bound"]
    record={}
    for label,f in (("reported_point",fidelities["point"]),
                    ("using_lower_reported_endpoint",fidelities["point"]-fidelities["lower_reported_error"])):
        overlap=2*f-1
        mark0=np.array([1.,0.]);mark1=np.array([overlap,np.sqrt(1-overlap**2)])
        labels=np.zeros((4,2));labels[0]=mark0/np.sqrt(2);labels[3]=mark1/np.sqrt(2)
        pair=labels@labels.T
        np.testing.assert_allclose(bell@pair@bell,f)
        distinguish=np.sum(abs(np.linalg.eigvalsh(np.outer(mark0,mark0)-np.outer(mark1,mark1))))/2
        record[label]={"accepted_pair_fidelity_floor":f,"residual_branch_overlap_floor":overlap,
                       "equal_prior_record_guess_ceiling":(1+distinguish)/2,
                       "negativity_floor":negativity(pair)}
    return {"energy_linewidth_from_two_swap_decay_MHz":line_mhz,
            "from_T1_endpoint_interval_MHz":[1e3/(2*np.pi*(lifetime+x)) for x in (mem["T1_sigma_ns"],-mem["T1_sigma_ns"])],
            "population_survival_at_held_delay":np.exp(-delay/lifetime),
            "incorrect_linewidth_as_energy_loss_survival":np.exp(-2*np.pi*mem["mechanical_spectroscopic_linewidth_MHz"]*delay/1e3),
            "number_only_max_difference":max(diffs),"example_partner_negativities":[negativity(choi),negativity(dephased)],
            "independent_pair_experiment":record}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,atol=2e-13,rtol=2e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    values=calculate(json.loads((HERE/"independent_inputs.json").read_bytes()))
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(values,json.loads(path.read_bytes()))
        print("3288 number exchange, mechanical memory and phase-basis partner limits verified")
    else:
        path.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
