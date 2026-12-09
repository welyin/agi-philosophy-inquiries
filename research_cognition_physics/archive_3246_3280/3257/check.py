"""Compare an array of charged square rings with its complete linear dipole dynamics."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
C = json.loads((HERE/"inputs.json").read_bytes())
RING = json.loads((HERE/C["ring_material"]).read_bytes())
POL = RING["electrode_charge"]**2
MAG = RING["flux_phase"]**2/8


def stiffness(hops,omega):
    susceptibility = POL * 4*hops/(4*hops**2-omega**2)
    return 1-susceptibility.sum()+susceptibility,1+MAG*hops


def polariton(hops,axis,magnetic,spatial_symbol):
    # Keep both in-plane dipoles coupled to the given transverse electric polarization.
    other = np.delete(hops,axis)
    a = np.zeros((6,6),complex)
    a[0,1]=-1j*spatial_symbol*magnetic
    a[1,0]=-1j*spatial_symbol
    a[1,2:4]=1j*spatial_symbol
    for i,t in enumerate(other):
        a[i+2,i+4]=1
        a[i+4,0]=4*POL*t
        a[i+4,i+2]=-4*t*t
    all_modes=np.linalg.eigvals(a)
    assert max(abs(all_modes.real))<2e-10
    return np.sort(all_modes.imag[all_modes.imag>0])


def sample(hops):
    omega=C["probe_frequency"]
    spacing=C["lattice_spacing"]
    electric,magnetic=stiffness(hops,omega)
    static_e,static_m=stiffness(hops,0)
    out={}
    for axis in range(3):
        pols=[(axis+1)%3,(axis+2)%3]
        waves=[]
        for j,k in (pols,pols[::-1]):
            phase_speed=np.sqrt(electric[j]*magnetic[k])
            symbol=omega/phase_speed
            wave=2*np.arcsin(spacing*symbol/2)/spacing
            modes=polariton(hops,j,magnetic[k],2*np.sin(wave*spacing/2)/spacing)
            np.testing.assert_allclose(modes[0],omega,atol=5e-12)
            waves.append(wave)
        out["xyz"[axis]]={"wave_numbers_cyclic_polarizations":waves,
                         "absolute_phase_difference_over_baseline":abs(waves[0]-waves[1])*C["baseline"]}
    return {"static_electric":static_e.tolist(),"static_magnetic":static_m.tolist(),"axes":out}


def run():
    anis = np.asarray(C["hops_x_y_z"])
    uniform=np.repeat(float(C["isotropic_hop"]),3)
    result={"anisotropic":sample(anis),"isotropic":sample(uniform)}
    for row in result["isotropic"]["axes"].values():
        assert row["absolute_phase_difference_over_baseline"] == 0
    for label,t in (("initial",uniform[0]),("changed",C["second_isotropic_hop"])):
        a,m=stiffness(np.full(3,t),0)
        speed=np.sqrt(a[0]*m[0])
        relative_alpha=a[0]/speed
        invariant=(1-speed*relative_alpha)*(speed/relative_alpha-1)
        np.testing.assert_allclose(invariant,2*POL*MAG,rtol=1e-12)
        result[label+"_electromagnetic_readings"]={"speed":speed,"relative_effective_coupling":relative_alpha,
                       "invariant":invariant,"inferred_hopping_from_magnetic_reading":(speed/relative_alpha-1)/MAG}
    # Infer hopping from the light speed alone; predict the charge/flux readout.
    speed=result["changed_electromagnetic_readings"]["speed"]
    coef=1-2*POL*MAG-speed**2
    t=(-coef+np.sqrt(coef*coef+8*POL*MAG))/(2*MAG)
    result["coupling_from_heldout_light_speed"]=(1-2*POL/t)/speed
    np.testing.assert_allclose(result["coupling_from_heldout_light_speed"],
                               result["changed_electromagnetic_readings"]["relative_effective_coupling"])
    return result


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:compare(a[key],b[key])
    else:np.testing.assert_allclose(a,b,rtol=3e-7,atol=3e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    res=run()
    dest=HERE/"results.json"
    if parser.parse_args().check:compare(res,json.loads(dest.read_bytes()))
    else:dest.write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")
    print("3257: both polarizations, full dipole poles and electrostatic coupling verified")
