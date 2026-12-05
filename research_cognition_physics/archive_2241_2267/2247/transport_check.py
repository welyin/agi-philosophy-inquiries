"""A paid charge transition with a resolved internal splitting on the original four spins."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import hashlib
import json

import numpy as np


HERE=Path(__file__).resolve().parent


def rounded(value):
    return round(float(value),9) + 0.0


def run():
    spec=spec_from_file_location("old_four_spins",HERE.parent/"../archive_2198_2240/2229/check.py")
    old=module_from_spec(spec)
    spec.loader.exec_module(old)
    basis,(swap12,swap23)=old.material()
    p,q=(basis.T@op@basis for op in (swap12,swap23))
    i=np.eye(2)
    plus,minus=(i+q)/2,(i-q)/2
    neutral=minus  # J = Delta for this test; changing J rescales splittings.
    num=np.diag(np.arange(5))
    lower=np.eye(5,k=2)
    supports=np.kron(i,lower.T@lower)
    h_initial=np.kron(neutral,np.eye(5))+np.kron(i,num)
    rows={}
    commutators=np.vstack([np.kron(i,op)-np.kron(op.T,i) for op in (p,q)])
    fixed_port_commutant_dimension=4-int(np.linalg.matrix_rank(commutators,tol=1e-10))
    assert fixed_port_commutant_dimension==1
    for name,u in (("fixed_bond",i),("exchanged_bond",p)):
        charged=2*i+u@neutral@u.T
        transfer=np.kron(u,lower)
        h_final=np.kron(charged,np.eye(5))+np.kron(i,num)
        assert np.allclose(h_final@transfer,transfer@h_initial)
        assert np.allclose(transfer.T@transfer,supports)
        assert np.allclose(u.T@charged@u-neutral,2*i)
        outgoing=u@plus@u.T
        dephased=plus@outgoing@plus+minus@outgoing@minus
        rows[name]={
            "charged_state_spectrum_in_Delta":np.round(np.linalg.eigvalsh(charged),9).tolist(),
            "norm_of_charged_minus_neutral_minus_two_on_fixed_slots_in_Delta":
                rounded(np.linalg.norm(charged-neutral-2*i,ord=2)),
            "old_slot_Q_plus_probability_after_charging":rounded(np.trace(plus@outgoing)),
            "mean_energy_added_by_an_ideal_nonselective_Q_readout_in_Delta":
                rounded(np.trace(charged@(dephased-outgoing)))}
    assert np.isclose(rows["exchanged_bond"]["old_slot_Q_plus_probability_after_charging"],.25)
    assert np.isclose(rows["exchanged_bond"]["mean_energy_added_by_an_ideal_nonselective_Q_readout_in_Delta"],.375)
    return {"named_ports_commutant_complex_dimension":fixed_port_commutant_dimension,
            "charge_transfer_models":rows}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    payload=(json.dumps(run(),indent=2)+"\n").encode()
    path=HERE/"transport_results.json"
    if cli.parse_args().check:
        if json.loads(path.read_bytes())!=json.loads(payload):
            raise ValueError("2247 internal-energy transport check changed")
    else:
        path.write_bytes(payload)
    print("2247 transport",hashlib.sha256(payload).hexdigest()[:12])
