"""Audit finite-load limitations when a physical exchange gate serves several clocks."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
C = json.loads((HERE / "inputs.json").read_bytes())
OLD = json.loads((HERE / C["exchange_record"]).read_bytes())


def rate_coordinate(rate):
    return (2*rate - 1) / np.sqrt(rate*(1-rate))


def observables(h0, projector, energy):
    matrix = h0 + energy*projector
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    ground = eigenvectors[:, 0]
    excited_gaps = eigenvalues[1:] - eigenvalues[0]
    weights = abs(eigenvectors[:, 1:].conj().T @ projector @ ground)**2
    rate = np.vdot(ground, projector @ ground).real
    variance = rate*(1-rate)
    np.testing.assert_allclose(sum(weights), variance)
    exchange_norm = np.linalg.norm(projector @ h0 @ (np.eye(len(h0))-projector), ord=2)
    stiffness = 2 * np.dot(weights,1/excited_gaps)
    bound = 2*variance**1.5/exchange_norm
    first_moment = np.dot(weights,excited_gaps)
    assert stiffness > bound-1e-11
    return dict(energy=eigenvalues[0],rate=rate,curvature_magnitude=stiffness,
                first_moment=first_moment, spectroscopic_lower=2*variance**2/first_moment,
                gap_upper=2*variance/excited_gaps[0], exchange_lower=bound)


def finite_load(h0, p, loads):
    a,b = loads
    info = [observables(h0,p,e) for e in (0,a,b,a+b)]
    f = [x["energy"] for x in info]
    changes = [x["rate"] for x in info]
    var_min = min(x*(1-x) for x in (changes[0],changes[-1]))
    j = np.linalg.norm(p @ h0 @ (np.eye(len(h0))-p),ord=2)
    conditional = f[-1]-f[1]-f[2]+f[0]
    bound = 2*var_min**1.5*a*b/j
    assert -conditional >= bound-1e-12
    return {"initial":info[0],"rates":changes, "conditional_energy":conditional,
            "minimum_conditional_energy_magnitude":bound,
            "finite_rate_coordinate_drop":rate_coordinate(changes[0])-rate_coordinate(changes[-1]),
            "minimum_coordinate_drop":(a+b)/j}


def run():
    j = OLD["origin_resonant_half_gap"]
    p2 = np.diag([0,1.])
    old_delta_p = ((OLD["positive_beam_mode"]-OLD["negative_beam_mode"])
                   *OLD["parked_support_modes"][1]*(2*np.pi/OLD["length"])**2
                   *OLD["hbar"]**2/OLD["support_mass"])
    simple = np.array([[0,j],[j,old_delta_p]])
    off = np.diag([0,C["off_aux_gap"]])
    phi=C["relative_angle"]
    rot=np.array([[np.cos(phi),-np.sin(phi)],[np.sin(phi),np.cos(phi)]])
    on = old_delta_p*np.eye(2) + rot @ np.diag([0,C["on_aux_gap"]]) @ rot.T
    transfer = np.diag([j,C["second_exchange"]])
    four = np.block([[off,transfer],[transfer.T,on]])
    p4 = np.diag([0.,0.,1.,1.])
    results={}
    for name,h,p in (("old_two_state",simple,p2),("four_state_gate",four,p4)):
        rec=finite_load(h,p,C["positive_loads"])
        step=C["finite_difference_step"]
        ev=lambda e: np.linalg.eigvalsh(h+e*p)[0]
        fd=-(ev(step)+ev(-step)-2*ev(0))/step**2
        np.testing.assert_allclose(fd,rec["initial"]["curvature_magnitude"],rtol=2e-6)
        rec["curvature_from_energy_differences"]=fd
        results[name]=rec
    band = C["admitted_rate_interval"]
    width = rate_coordinate(band[1])-rate_coordinate(band[0])
    total_load = sum(C["positive_loads"])
    max_energy = j*width
    # Choose detuning so the centered two-level device saturates both boundary rates.
    centered=np.array([[0.,j],[j,-max_energy/2]])
    obtained = [observables(centered,p2,e)["rate"] for e in (0,max_energy)]
    np.testing.assert_allclose(obtained,band[::-1])
    results["half_rate_specification"]={
        "maximum_energy_span_at_original_exchange":max_energy,
        "minimum_exchange_for_two_loads":total_load/width,
        "minimum_exchange_relative_to_original":total_load/(width*j),
        "rates_at_endpoints_of_saturating_model":obtained}
    return results


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=2e-7,atol=1e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run()
    path=HERE/"results.json"
    if parser.parse_args().check:
        compare(result,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("3250: exchange-norm bound, multilevel susceptibility and sharp finite-load limit verified")
