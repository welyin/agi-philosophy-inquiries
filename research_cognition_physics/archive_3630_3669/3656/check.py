import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

from math import pi


def tensor_frame(mu, phi):
    st = np.sqrt(max(0.,1-mu*mu))
    n = np.array([st*np.cos(phi),st*np.sin(phi),mu])
    u = np.array([mu*np.cos(phi),mu*np.sin(phi),-st])
    v = np.cross(n,u)
    plus = (np.outer(u,u)-np.outer(v,v))/np.sqrt(2)
    cross = (np.outer(u,v)+np.outer(v,u))/np.sqrt(2)
    return n,u,v,plus,cross


def fractions(source,mu,phi):
    n,u,v,plus,cross = tensor_frame(mu,phi)
    signal = (np.eye(3)-np.outer(n,n))@source
    coeff = np.array([np.vdot(t,signal) for t in (plus,cross)])
    total = np.vdot(signal,signal).real
    tensor = np.vdot(coeff,coeff).real
    np.testing.assert_allclose(total,(1+mu**2)/2,atol=1e-13)
    np.testing.assert_allclose(tensor,(1+6*mu**2+mu**4)/8,atol=1e-13)
    return np.array([total,tensor])


def compute(cfg):
    e0 = cfg["field"]
    ell = cfg["rotor_l"]
    phi = 2*pi*np.arange(128)/128
    axes = np.column_stack([np.cos(phi),np.sin(phi),0*phi])
    # The transition matrix between two normalized rotor angular waves.
    mat = np.einsum("p,pi,pj->ij",np.exp(2j*phi),axes,axes)/len(phi)
    circular = np.array([1,1j,0])/np.sqrt(2)
    np.testing.assert_allclose(mat,np.outer(circular,circular)/2,atol=1e-14)
    source=2*mat
    angular=[]
    for angle in cfg["angles_degree"]:
        mu=np.cos(np.deg2rad(angle))
        total, tt = fractions(source,mu,cfg["azimuth"])
        angular.append(dict(degrees=angle,all_relative_to_pole=total,
                            tt_relative_to_pole=tt,tt_share=tt/total))
    mu,w=np.polynomial.legendre.leggauss(cfg["angle_nodes"])
    avg=sum(wi*fractions(source,x,cfg["azimuth"]) for x,wi in zip(mu,w))/2
    np.testing.assert_allclose(avg,[2/3,2/5])
    rotors=[]
    for rotor in cfg["rotors"]:
        mass = rotor["mass"]
        freq=np.array(rotor["frequencies"])
        polar=rotor["charge"]**2/(rotor["reduced_mass"]*freq**2)
        transition=2*(ell-1)/rotor["inertia"]
        k=2*transition/(1+np.sqrt(1+2*transition/mass))
        d=e0*(polar[0]-polar[1])*mat
        gamma=k**3*np.vdot(d,d).real/(3*pi*(1+k/mass))
        np.testing.assert_allclose(k+k*k/(2*mass),transition)
        rotors.append(dict(transition_energy=transition,photon_energy=k,recoil_energy=k*k/(2*mass),
                           polarizability=polar.tolist(),effective_rate=gamma,
                           tt_rate=gamma*avg[1]/avg[0],frequency_to_internal_gap=k/min(freq)))
    pole=[]
    for q in cfg["wave_numbers"]:
        n,u,v,plus,cross=tensor_frame(.37,cfg["azimuth"])
        amps=np.array([[-2*e0*np.sqrt(q/2)*(t.T@pol)[a]
                        for pol in (u,v) for a in range(3)] for t in (plus,cross)])
        gram=amps@amps.T
        np.testing.assert_allclose(gram,2*e0**2*q*np.eye(2),atol=1e-13)
        pole.append(dict(q=q,one_pole_weight=gram[0,0],off_diagonal=gram[0,1],
                         static_pole_magnitude=2*gram[0,0]/q))
    return dict(angular=angular,integrated_tt_fraction=avg[1]/avg[0],rotors=rotors,
                rotor_rate_ratio=rotors[1]["effective_rate"]/rotors[0]["effective_rate"],
                stress_spectrum=pole)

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
