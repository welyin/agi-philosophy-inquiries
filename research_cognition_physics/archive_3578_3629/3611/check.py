import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def neg(rho):
    return -np.minimum(np.linalg.eigvalsh(rho.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)),0).sum()

def compute(cfg):
    bits=np.array([[0,0],[0,1],[1,0],[1,1]])
    gaps=np.array(cfg["internal_gaps_in_units"]); materia=bits@gaps
    e=cfg["total_energy_in_units"]-materia
    p=np.rint(np.sqrt(e)).astype(int)
    assert np.all(p*p==e)
    sign=np.array([1,-1,-1,1]); K=cfg["readout_ports"]; j=cfg["selected_port"]
    rows=[]
    for mode in [p,e]:
        ports=np.exp(2j*np.pi*np.outer(np.arange(K),mode)/K)/np.sqrt(K)
        np.testing.assert_allclose(ports.conj().T@ports,np.eye(4),atol=1e-13)
        psi=ports[j]*np.sqrt(K)/2
        local=np.exp(-2j*np.pi*j*materia/K)/2
        tests=[]
        for L in cfg["reference_widths"]:
            # Explicit four translated packets in a finite, positive-energy work store.
            translated=np.zeros((4,L+max(e)))
            for i,amount in enumerate(e):
                translated[i,amount:amount+L]=1/np.sqrt(L)
            gram=translated@translated.T
            np.testing.assert_allclose(gram,np.maximum(1-abs(e[:,None]-e)/L,0),atol=2e-14)
            rho=np.outer(psi,psi.conj())*gram
            tests.append(dict(width=L,mean_supplied_reference_energy=(L-1)/2,
                              worst_pair_overlap=gram.min(),entanglement_fidelity_with_ideal=float(gram.mean()),
                              relative_negativity=float(neg(rho)),fidelity_with_product_clock_prediction=float(np.vdot(local,rho@local).real)))
        rows.append(dict(registered_generator=mode.tolist(),mixed_phase_unwrapped=2*np.pi*j*(sign@mode)/K,
                         ideal_negativity=float(neg(np.outer(psi,psi.conj()))),tests=tests))
    assert rows[0]["ideal_negativity"]>.499999 and rows[1]["ideal_negativity"]<1e-12
    return dict(momentum=p.tolist(),clock_energy=e.tolist(),matter_energy=materia.tolist(),
                invariant_joint_energy=(p*p+materia).tolist(),port_probability=1/K,readouts=rows)


def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
