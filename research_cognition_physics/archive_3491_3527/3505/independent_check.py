"""Physical switch-on of formerly dark occupied checkerboard orbitals."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
X=np.array([[0,1],[1,0]],complex)
Z=np.diag([1.,-1.])
T=.5
ARM=np.sqrt(2)*T


def ramp(d, duration, steps):
    state=np.array([0,1],complex)
    dt=duration/steps
    for step in range(steps):
        g=ARM*(step+.5)/steps
        h=d*Z+g*X
        energy=np.hypot(d,g)
        state=np.cos(energy*dt)*state-1j*np.sin(energy*dt)/energy*(h@state)
    _,v=np.linalg.eigh(d*Z+ARM*X)
    assert abs(np.linalg.norm(state)-1)<1e-11
    return float(abs(v[:,1].conj()@state)**2)


def half_filled_energies(d,phi,ex):
    # Gauge-equivalent spin blocks; the product of four spin transports is -1.
    s=np.diag([-d,d,-d,d])-ex*np.diag([-.5,.5,.5,-.5])
    h=s.astype(complex)
    for i in range(4):
        j=(i+1)%4
        a=-T*np.exp(1j*(phi+np.pi)*(i==3))
        h[j,i]=a
        h[i,j]=a.conjugate()
    return 2*sum(np.linalg.eigvalsh(h)[:2])


def run():
    baseline=json.loads((HERE.parent/"3503"/"independent_results.json").read_bytes())
    e0,m0,_=baseline["coexisting_three_e_M_ratio"]
    mass=[.25,.50,.80]
    frequencies=2*np.hypot(4*np.array(mass),ARM)
    delays=np.array([np.dot(bits,np.pi/frequencies) for bits in itertools.product([0,1],repeat=3)])
    assert max(abs(np.mean(np.exp(1j*frequencies[:,None]*delays[None,:]),axis=1)))<1e-14
    rows=[]
    total={name:np.zeros(2) for name in ('ground','quench','ramp')}
    excess=0.
    for m in mass:
        d=4*m
        e=np.hypot(d,ARM)
        occupation=(1-d/e)/2
        duration=4.
        p=ramp(d,duration,1600)
        assert abs(p-ramp(d,duration,800))<1e-7
        bound=(ARM/(4*duration*d*d)*(2+.5*np.arctan(ARM/d)))**2
        assert p<=bound
        mag=T**4/e**3
        electric=T**2/e**3
        base=half_filled_energies(d,0,0)
        def differences(h):
            return np.array([2*(half_filled_energies(d,h,0)-base)/h**2,
                             -2*(half_filled_energies(d,0,h)-base)/h**2])
        measured=(4*differences(.01)-differences(.02))/3
        assert np.allclose(measured,[mag,electric],atol=5e-9)
        per_axis=np.array([2*electric,mag])
        for name,factor in [('ground',1),('quench',1-2*occupation),('ramp',1-2*p)]:
            total[name]+=factor*per_axis
        excess+=3*8*e*occupation
        rows.append({"mass":m,"upper_after_quench":float(occupation),
                     "upper_after_ramp":p,"ramp_probability_upper_bound":float(bound),
                     "quench_cost_relative_to_ground_per_ring":float(8*e*occupation),
                     "ramp_work_on_source_material_per_ring":float(4*d-4*e+8*e*p)})
    return {"delays":delays.tolist(),"initial_quench_work":0,"quench_excitation_energy_per_cell":excess,
            "samples":rows,"averaged_responses":{name:{"extra_electric":v[0],
            "extra_magnetic":v[1],"loaded_ratio":(m0+v[1])/(e0+v[0])} for name,v in total.items()}}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return bool(np.isclose(a,b,atol=1e-9,rtol=1e-7))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=run()
    dest=HERE/"independent_results.json"
    if check:
        assert close(result,json.loads(dest.read_bytes()))
        print("3505 finite switch, eight common waits, and full energy verified")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
