"""Finite material Ward identities and free-particle spectroscopy for the 3659 host."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I, X, Y, Z = (np.eye(2, dtype=complex), np.array([[0,1],[1,0]]),
              np.array([[0,-1j],[1j,0]]), np.diag([1.,-1.]))
ALPHA = (np.kron(np.kron(X,I),I),np.kron(np.kron(Z,X),I),np.kron(np.kron(Z,Z),X))
ETA = (np.kron(np.kron(Y,I),I),np.kron(np.kron(Z,Y),I),np.kron(np.kron(Z,Z),Y))
BETA = np.kron(np.kron(Z,Z),Z)


def lattice_current_test():
    count = 32
    q = 6*np.pi/count
    shift = np.roll(np.eye(count),-1,axis=0)
    identity = np.eye(count)
    position_probe = np.diag(np.exp(1j*q*np.arange(count)))
    h = (np.kron(identity,.25*Z+Y) + np.kron((shift-shift.T)/(2j),X)
         - np.kron((shift+shift.T)/2,Y))
    local_phase = np.kron(position_probe,I)
    energy = (local_phase@h+h@local_phase)/2
    shifted = np.exp(.5j*q)*shift
    sine, cosine = (shifted-shifted.conj().T)/(2j),(shifted+shifted.conj().T)/2
    current = np.kron(position_probe@sine,I)
    stress = np.kron(position_probe@sine@cosine,X) + np.kron(position_probe@sine@sine,Y)
    dq = 2*np.sin(q/2)
    assert np.max(abs(h@energy-energy@h-dq*current)) < 3e-14
    assert np.max(abs(h@current-current@h-dq*stress)) < 3e-14
    return {"periodic_sites":count,"q_index":3,"worst_entry_below":3e-14}


def axial_clock(m, p, q):
    def matrix(k):
        return m*Z+np.sin(k)*X+(1-np.cos(k))*Y
    energy_hi, high = np.linalg.eigh(matrix(p+q/2))
    energy_lo, low = np.linalg.eigh(matrix(p-q/2))
    de = float(energy_hi[-1]-energy_lo[-1])
    overlap = abs(np.vdot(high[:,-1], low[:,-1]))
    density = (energy_hi[-1]+energy_lo[-1])*overlap/2
    current = np.sin(p)*overlap
    registered = p*overlap
    d = 2*np.sin(q/2)
    assert abs(de*density-d*current)<1e-14
    return {"energy_line":de, "quarter_beat_time":np.pi/(2*de),
            "energy_cosine_contrast":density, "true_flux_contrast":current,
            "registered_momentum_contrast":registered,
            "integrated_constraint_error_over_energy_change":registered/current-1}


def active_part(k, i):
    return ALPHA[i]*np.sin(k[i])+ETA[i]*(1-np.cos(k[i]))


def band(k,m):
    h=m*BETA+sum(active_part(k,i) for i in range(3))
    e=np.sqrt(m*m+sum(4*np.sin(k/2)**2))
    return e,(np.eye(8)+h/e)/2


def transverse_port(m,p,q,t):
    k1=p+q/2
    k0=p-q/2
    hi, p1=band(k1,m)
    lo, p0=band(k0,m)
    drive=(active_part(p,0)-active_part(p,1))/np.sqrt(2)
    mat2=float(np.trace(p1@drive@p0@drive).real/4)
    dq=np.linalg.norm(2*np.sin(q/2))
    delta=dq-(hi-lo)
    frac=np.sinc(delta*t/(2*np.pi))**2
    assert mat2>0 and delta>0 and hi+lo>=np.hypot(2*m,dq)-1e-14
    return {"TT_clock_frequency":dq,"matter_loss":hi-lo,"mismatch":delta,
            "interband_energy":hi+lo,"interband_uniform_lower":np.hypot(2*m,dq),
            "summed_shear_matrix_squared":mat2,
            "finite_time_weight_over_resonance":frac,
            "upper_envelope_over_resonance":min(1.,4/(delta*t)**2)}


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    assert abs(cfg["u"]*cfg["v"]-1)<1e-14
    size=64
    unit=2*np.pi/size
    q=np.array([0,0,4])*unit
    p=np.array([8,0,16])*unit
    return dict(real_space=lattice_current_test(),sites=size,transfer_index=[0,0,4],
                transverse_test_midpoint=[8,0,16],rectangular_window=128.,
                axial_close={str(m):{str(i):axial_clock(m,i*unit,q[2]) for i in (4,16,24)}
                             for m in (.25,.8)},
                transverse_spectra={str(m):transverse_port(m,p,q,128.) for m in (.25,.5,.8)})


def stable(x):
    if isinstance(x,dict):
        return {k:stable(v) for k,v in x.items()}
    if isinstance(x,float) or isinstance(x,np.floating):
        return float(f"{x:.10g}")
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    result=stable(run())
    dest=HERE/"independent_results.json"
    if opts.check:
        if json.loads(dest.read_text(encoding="utf-8"))!=result:
            raise SystemExit("3659 independent mismatch")
        print("3659 independent OK")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

