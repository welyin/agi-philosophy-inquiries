"""Transmission through locally attached physical dimers, retaining both bridge modes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def transfer_coefficient(energy, coupling, bridge):
    return energy * (energy**2 - bridge**2 - 2*coupling**2)/(bridge*coupling**2)


def scattering(energy, couplings, lead, bridge):
    k = np.arccos(transfer_coefficient(energy, lead, bridge)/2)
    z = np.exp(1j*k)
    right, left = np.array([z,1]), np.array([1/z,1])
    transport = np.eye(2)
    for lam in couplings:
        transport = np.array([[transfer_coefficient(energy, lam, bridge),-1],[1,0]])@transport
    r, t = np.linalg.solve(np.column_stack((transport@left,-z**len(couplings)*right)),
                           -transport@right)
    return r,t


def slowness(lam, bridge):
    return 1/bridge + bridge/(2*lam**2)


def expanded_ring(couplings, bridge, onsite, twist):
    count = len(couplings)
    h = np.zeros((3*count,3*count),complex)
    for j, lam in enumerate(couplings):
        k = (j+1)%count
        a,b = count+2*j,count+2*j+1
        h[j,j] = onsite[j]
        h[j,a] = lam
        h[a,b] = bridge
        h[b,k] = couplings[k]*(np.exp(1j*twist) if k==0 else 1.)
    return h + h.conj().T - np.diag(h.diagonal())


def run():
    d, lead = 2., 1.
    lams = np.array([.65,.8,1.1,.9])
    r0,t0 = scattering(0.,lams,lead,d)
    de = 1e-6
    rp,tp = scattering(de,lams,lead,d)
    rm,tm = scattering(-de,lams,lead,d)
    delay = (np.angle(tp)-np.angle(tm))/(2*de)
    alternate = np.dot((-1.)**np.arange(len(lams)),slowness(lams,d)-slowness(lead,d))
    np.testing.assert_allclose([r0,t0],[0,1],atol=2e-14)
    np.testing.assert_allclose(delay, sum(slowness(lams,d)-slowness(lead,d)),atol=1e-9)
    np.testing.assert_allclose(abs(rp-rm)/(2*de),abs(alternate),atol=1e-9)
    r_band,t_band = scattering(.1,lams,lead,d)
    np.testing.assert_allclose(abs(r_band)**2+abs(t_band)**2,1,atol=1e-13)
    slow = slowness(lams,d)
    results = {}
    for lam in [.65,1.,1.1]:
        g = .2
        h = expanded_ring(np.repeat(lam,2),d,[-g,0],np.pi)
        vals = np.linalg.eigvalsh(h)
        low = vals[np.abs(vals)<g*1.01]
        assert len(low)==2 and abs(low[1])<1e-13
        edge = -low[0]
        # The two sublattices decouple at the folded-zone crossing.
        np.testing.assert_allclose((g-edge)*(edge**2-d**2)+2*lam**2*edge,0,atol=1e-13)
        h_dark = expanded_ring(np.repeat(lam,2),d,[0,0],np.pi-2*de)
        v = np.linalg.eigvalsh(h_dark)[3]/de
        np.testing.assert_allclose(v,1/slowness(lam,d),rtol=2e-8)
        results[str(lam)] = {"massless_velocity":round(1/slowness(lam,d),9),
                             "first_order_bright_gap":round(g/(1+2*(lam/d)**2),9),
                             "actual_bright_gap":round(edge,9)}
    return {"dimer_splitting_parameter":d,"lead_coupling":lead,"station_couplings":lams.tolist(),
            "exact_central_transmission":1,"entire_path_delay_including_lead_baseline":round(sum(slow),9),
            "excess_phase_delay":round(delay,9),"absolute_reflection_amplitude_slope":round(abs(alternate),9),
            "reflectance_at_energy_0.1":round(abs(r_band)**2,9),
            "uniform_cell_from_full_six_orbital_spectrum":results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data = (json.dumps(run(),indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)
    print("2086 physical bridge",hashlib.sha256(data).hexdigest()[:12])
