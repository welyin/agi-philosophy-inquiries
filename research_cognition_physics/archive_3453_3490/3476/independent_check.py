"""Which-role records, actual stored charge, and phase readout of the same autonomous clock."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def experiment(spin, time, width):
    j, tau, k, phase, energy = 1.,.45,-math.pi/3,0.,.4256302772
    m=np.arange(-spin,spin+1,dtype=float)
    up=np.diag(np.sqrt(spin*(spin+1)-m[:-1]*(m[:-1]+1)),-1)
    initial=np.array([math.sqrt(math.comb(2*spin,l))/2**spin for l in range(2*spin+1)])*np.exp(-1j*m*phase)
    rho=np.outer(initial,initial.conj())
    separation=m[:,None]-m[None,:]
    if width==0:
        attenuation=0.
        rho=np.diag(rho.diagonal())
    elif width is None:
        attenuation=1.
    else:
        attenuation=math.exp(-1/(8*width**2))
        rho*=np.exp(-separation**2/(8*width**2))
    def propagate(e):
        arm=np.exp(1j*(k-tau*e))*up
        h=-j*(arm+arm.conj().T)/spin
        e,v=np.linalg.eigh(h)
        return (v*np.exp(-1j*e*time))@v.conj().T
    unit=propagate(energy)
    charge=unit.conj().T@np.diag(m)@unit-np.diag(m)
    generator=tau*charge
    bound=2*tau*spin*abs(math.sin(j*time/spin))
    assert np.max(abs(np.linalg.eigvalsh(generator)))<=bound+2e-10
    eps=.00002
    overlap=lambda d: np.trace(propagate(energy+d)@rho@unit.conj().T)
    slope=-(np.angle(overlap(eps))-np.angle(overlap(-eps)))/(2*eps)
    stored=float(np.trace(rho@generator).real)
    theory=-tau*spin*math.sin(k+phase-tau*energy)*math.sin(2*j*time/spin)*attenuation
    assert abs(slope-stored)<2e-8 and abs(stored-theory)<2e-10
    finite=overlap(.15)
    if width==0:
        # A real initial count is compatible with the classical two-measurement distribution.
        prob=abs(unit)**2*np.diag(rho).real[None,:]
        characteristic=np.sum(prob*np.exp(-1j*tau*.15*separation))
        assert abs(characteristic-finite)<2e-11
    return dict(spin=spin, time=time, record_width=width, attenuation=attenuation,
                accumulated_time=slope, same_charge_read=stored, maximum_generator=bound,
                coherence_at_finite_gap=abs(finite))


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(i,j) for i,j in zip(a,b))
    if a is None:
        return b is None
    return math.isclose(a,b,rel_tol=1e-8,abs_tol=2e-8)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    rows=[experiment(12,t,w) for t in (3,9) for w in (None,1.,.4,0.)]
    rows.append(experiment(12,12*math.pi,None))
    out=HERE/"independent_results.json"
    if ap.parse_args().check:
        assert compare(rows,json.loads(out.read_bytes()))
    else:
        out.write_text(json.dumps(rows,indent=2)+"\n",encoding="utf8")
    print(json.dumps(rows))
