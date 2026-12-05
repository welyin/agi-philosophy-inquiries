"""Match both material interfaces and calculate the independent momentum force."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def scatter(freq,width,coefficient):
    p=1-coefficient*freq*freq
    if p<=0:
        raise ValueError("Choose the calibrated propagating material band")
    z=np.sqrt(p)
    u=np.exp(1j*freq*width/z)
    # Incoming wave of unit amplitude; transmit amplitude quoted at the exit.
    mat=np.array([[1,-1,-1,0],[-1,-z,z,0],[0,u,u.conjugate(),-1],
                  [0,z*u,-z*u.conjugate(),-1]],dtype=complex)
    r,a,b,t=np.linalg.solve(mat,[-1,-1,0,0])
    reflected,transmitted=abs(r)**2,abs(t)**2
    inside_left=1j*freq*z*(a-b)
    inside_right=1j*freq*z*(a*u-b*u.conjugate())
    mechanical=(1/p-1)*(abs(inside_right)**2-abs(inside_left)**2)/4
    intensity=freq*freq/2
    pressure=intensity*(1+reflected-transmitted)
    contrast=(1-p)**2*np.sin(freq*width/z)**2
    predicted=contrast/(4*p+contrast)
    assert abs(reflected+transmitted-1)<2e-12
    assert abs(pressure-mechanical)<2e-12 and abs(predicted-reflected)<2e-12
    return reflected,transmitted,mechanical/intensity,abs(r)


def rounded(values):
    return np.round(values,9).tolist()


def evaluate():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    width=cfg["slab_width"]
    cases=[]
    for coefficient in cfg["lambda_values"]:
        samples=[]
        for freq in cfg["frequencies"]:
            r,tr,f,curvature=scatter(freq,width,coefficient)
            samples.append({"frequency":freq,"energy_R_T":rounded([r,tr]),
                            "plate_force_per_incident_flux":round(f,9),
                            "reflected_to_incident_tidal_amplitude":round(curvature,9)})
        cases.append(samples)
    assert abs(cases[1][2]["energy_R_T"][0]-1/49)<1e-9
    assert abs(cases[1][2]["plate_force_per_incident_flux"]-2/49)<1e-9
    coef=cfg["lambda_values"][1]
    freq=cfg["design_frequency"]
    spacing=np.pi*np.sqrt(1-coef*freq**2)/freq
    assert max(scatter(freq,q*spacing,coef)[0] for q in [1,2,3])<1e-25
    inferred=(1-(freq*spacing/np.pi)**2)/(freq**2)
    lo,hi=cfg["calibrated_band"]
    freqs=np.linspace(lo,hi,cfg["pulse_samples"])
    weights=np.exp(-.5*((freqs-cfg["pulse_center"])/cfg["pulse_width_in_frequency"])**2)
    weights[[0,-1]]*=.5
    weights/=sum(weights)
    pulse=np.asarray([scatter(f,width,inferred) for f in freqs])
    refl,trans,force=weights@pulse[:,:3]
    incident=cfg["pulse_energy_per_area"]
    mass=cfg["slab_rest_mass_per_area"]
    return {"round":2765,"calibrated_columns_in_order_of_lambda":cases,
            "spacing_of_adjacent_zeroes_at_design_frequency":round(spacing,9),
            "coefficient_from_spacing":round(inferred,9),
            "pulse_reflected_transmitted_energy":rounded([incident*refl,incident*trans]),
            "pulse_impulse_spectral_sum":round(incident*force,9),
            "maximum_free_slab_kinetic_energy_from_passivity":round(2*incident**2/mass,12),
            "all_interfaces_and_energy_flux_checked":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evaluate(),indent=2)+"\n").encode()
    dest=HERE/"results.json"
    if args.check:
        assert dest.read_bytes()==raw
    else:
        dest.write_bytes(raw)
    print("2765 verified",hashlib.sha256(raw).hexdigest()[:12])
