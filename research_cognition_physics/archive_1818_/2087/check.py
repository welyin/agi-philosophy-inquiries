"""Two feedback laws for material links: exact finite-frequency transfer vs the delay and reflection sums."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent


def markov(phi):
    # Independent equatorial probes. Old public bit chooses the X or Y analyser.
    zero = (1+np.array([np.cos(phi),np.sin(phi)]))/2
    return np.column_stack((zero,1-zero))


def projected_variance(n, q, variance):
    lags = np.arange(1,n)
    return variance*(n+2*np.sum((n-lags)*q**lags))


def reflectance(energy, bridge, couplings, lead, histories):
    """Transfer-matrix product for each entire 2-port chain, with common identical leads."""
    def tau(lam):
        return energy*(energy**2-bridge**2-2*lam**2)/(bridge*lam**2)
    k = np.arccos(tau(lead)/2)
    z = np.exp(1j*k)
    # Track how the initial right- and left-moving lead modes propagate through the chain.
    shape = (len(histories),2)
    prev = np.ones(shape,complex)
    now = np.broadcast_to([z,1/z],shape).copy()
    for bits in histories.T:
        prev,now = now,tau(couplings[bits])[:,None]*now-prev
    outgoing_constraint = now-z*prev
    r = -outgoing_constraint[:,0]/outgoing_constraint[:,1]
    t = (prev[:,0]+r*prev[:,1])/z**histories.shape[1]
    np.testing.assert_allclose(abs(t)**2+abs(r)**2,1.,atol=3e-12)
    return abs(r)**2


def rounded(x):
    return float(f"{x:.10g}")


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    seed_note = HERE/cfg["seed_note"]
    assert seed_note.is_file()
    sys.path.insert(0,str(seed_note.parent/"闭环分化验证"))
    seed = importlib.import_module("public_choice_quantum_return")
    prior = json.loads((HERE/cfg["bridge_reference"]).read_bytes())
    d = cfg["bridge_energy"]
    assert d == prior["dimer_splitting_parameter"]
    lams = np.array(cfg["station_couplings"])
    slow = 1/d+d/(2*lams**2)
    lead = np.mean(lams**-2)**(-.5)
    mean = slow.mean()
    variance = np.mean((slow-mean)**2)
    n = cfg["length"]
    histories = (np.arange(2**n)[:,None] >> np.arange(n))%2
    times = slow[histories].sum(axis=1)
    alternating = (slow[histories]-mean)@((-1.)**np.arange(n))
    exact = [reflectance(e,d,lams,lead,histories) for e in cfg["energy_window"]]
    observed = []
    for angle in cfg["angles_in_pi"]:
        trans = markov(np.pi*angle)
        for old in (0,1):
            seed.check_histories(old,(np.pi*angle,np.pi*angle))
            np.testing.assert_allclose(trans[old],[seed.prob(bit,old,np.pi*angle) for bit in (0,1)])
        np.testing.assert_allclose(trans.sum(axis=0),1)
        q = trans[0,0]-trans[1,0]
        prob = .5*np.prod(trans[histories[:,:-1],histories[:,1:]],axis=1)
        np.testing.assert_allclose(prob.sum(),1)
        var = projected_variance(n,q,variance)
        power = projected_variance(n,-q,variance)
        np.testing.assert_allclose(prob@times,n*mean)
        np.testing.assert_allclose(prob@((times-n*mean)**2),var)
        np.testing.assert_allclose(prob@(alternating**2),power)
        reflected = [rounded(prob@rr) for rr in exact]
        np.testing.assert_allclose(reflected[0]/cfg["energy_window"][0]**2,power,rtol=2e-5)
        n2=cfg["second_length"]
        observed.append({"phi_over_pi":angle,"transition":np.round(trans,10).tolist(),
                         "correlation_eigenvalue":rounded(q),"single_site_mean_slowness":rounded(mean),
                         "total_delay_mean":rounded(n*mean),"delay_variance":rounded(var),
                         "mean_reflectance_over_energy_squared_at_zero":rounded(power),
                         "finite_energy_mean_reflectances":reflected,
                         "relative_rms_delay_at_second_length":rounded(np.sqrt(projected_variance(n2,q,variance))/(n2*mean))})
    np.testing.assert_allclose(observed[0]["delay_variance"],observed[1]["mean_reflectance_over_energy_squared_at_zero"])
    return {"matched_lead_coupling":rounded(lead),"length":n,"all_histories":len(histories),
            "energy_window":cfg["energy_window"],"second_length":n2,"branch_statistics":observed}


if __name__ == "__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check",action="store_true")
    data=(json.dumps(calculate(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.parse_args().check:
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)
    print("2087 public records along the same path",hashlib.sha256(data).hexdigest()[:12])
