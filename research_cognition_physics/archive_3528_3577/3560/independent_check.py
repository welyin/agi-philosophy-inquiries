"""Full eight-state exchange triangle, including the support's path record."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
IDENTITY = np.eye(8)


def swap(i, j):
    matrix = np.zeros((8,8))
    for state in range(8):
        bits_differ = ((state >> i) ^ (state >> j)) & 1
        out = state ^ (((1 << i) | (1 << j)) if bits_differ else 0)
        matrix[out,state] = 1
    return matrix


EDGES = [(0,1),(1,2),(2,0)]
OPS = np.array([IDENTITY-swap(i,j) for i,j in EDGES])
MIRROR = swap(1,2)
# Unit edge at 150, -90 and 30 degrees, respectively (unoriented).
ANGLES = np.array([np.pi*5/6,-np.pi/2,np.pi/6])
# Edge joining site 0 to 1 slopes down from left to right; site 2 to 0 slopes up.


def h_at(s, radius, sign, slope=1):
    angle = np.pi*s*s*(3-2*s)
    # Norm squared of e^strain acting on each real edge.
    dot = np.cos(sign*angle[...,None]-2*ANGLES)
    edge_length = np.sqrt(np.cosh(2*radius) + np.sinh(2*radius)*dot)
    return np.einsum("...j,jab->...ab",np.exp(-slope*(edge_length-1)),OPS)


def evolution(time, radius, sign, n):
    h = h_at((np.arange(n)+.5)/n,radius,sign)
    vals, vecs = np.linalg.eigh(h)
    gates = (vecs*np.exp(-1j*time/n*vals)[:,None,:]) @ vecs.transpose(0,2,1)
    total = np.eye(8)
    for gate in gates:
        total = gate@total
    return total


def spin_states(radius):
    h = h_at(np.array(0.),radius,1)
    eig, vec = np.linalg.eigh(h)
    keep = eig > 1.e-8
    lower = keep & (eig < (max(eig)+min(eig[keep]))/2)
    states = {"isolated_lower_doublet": (vec[:,lower]@vec[:,lower].T)/2}
    for beta in (0,1,3):
        weights = np.exp(-beta*eig)
        states[f"full_thermal_beta_{beta}"]=(vec*(weights/weights.sum()))@vec.T
    return states,eig


def oscillator(time, nbar, dim=48):
    omega = 2*np.pi/64
    force = 1/32
    def integral(w):
        return time*np.exp(1j*w*time/2)*np.sinc(w*time/(2*np.pi))
    alpha = -1j*force*np.exp(-1j*omega*time)*(
        integral(omega)/2 - (integral(omega+2*np.pi/time)+integral(omega-2*np.pi/time))/4)
    exact = np.exp(-2*(2*nbar+1)*abs(alpha)**2)
    # Explicit matrix: trace over number states and resolve odd changes of parity.
    a = np.diag(np.sqrt(np.arange(1,dim)),1)
    g = -1j*(alpha*a.T-alpha.conjugate()*a)
    v,u=np.linalg.eigh(g)
    d=(u*np.exp(1j*v))@u.conj().T
    weights=(nbar/(nbar+1.))**np.arange(dim)
    weights/=weights.sum()
    diff=(np.arange(dim)[:,None]-np.arange(dim))%2
    parity_flip=np.sum(abs(d)**2 * weights * diff)
    assert abs(1-2*parity_flip-exact)<1.e-10
    return dict(alpha_re=alpha.real,alpha_im=alpha.imag,visibility=exact,
                positive_arm_X=np.sqrt(2)*alpha.real,positive_arm_P=np.sqrt(2)*alpha.imag,
                added_energy=omega*abs(alpha)**2,osc_parity_flip=parity_flip)


def evaluate():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))
    r=cfg["radius"]
    assert cfg["distance_slope"]==1
    states,eig=spin_states(r)
    results={"initial_eight_energies":eig.tolist(),"durations":{}}
    for t in sorted(set(cfg["passage_times"]+[128])):
        up=evolution(t,r,1,2048)
        down=evolution(t,r,-1,2048)
        coarse=evolution(t,r,1,1024)
        assert np.max(abs(up-MIRROR@down@MIRROR))<1.e-10
        assert np.max(abs(up-coarse))<4.e-5
        group={"support":{},"spin":{}}
        for nb in (0,1):
            group["support"][str(nb)]=oscillator(t,nb)
        for key,rho in states.items():
            overlap=np.trace(down.conj().T@up@rho).real
            spin_flip=0.
            for sign in (-1,1):
                proj=(IDENTITY+sign*MIRROR)/2
                spin_flip+=np.trace((IDENTITY-proj)@up@proj@rho@proj@up.conj().T).real
            assert abs(1-2*spin_flip-overlap)<1.e-10
            group["spin"][key]={"material_flip":spin_flip}
            for nb in (0,1):
                o=group["support"][str(nb)]
                dark=(1-o["visibility"]*overlap)/2
                odd=o["osc_parity_flip"]
                assert abs(dark-(odd*(1-spin_flip)+(1-odd)*spin_flip))<1.e-10
                group["spin"][key][f"unread_support_Xminus_nbar{nb}"]=dark
        results["durations"][str(t)]=group
    return results


def convert(v):
    if isinstance(v,dict):
        return {k:convert(x) for k,x in v.items()}
    if isinstance(v,list):
        return [convert(x) for x in v]
    return round(float(v),9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    d=convert(evaluate())
    f=HERE/"independent_results.json"
    if args.check:
        assert d==json.loads(f.read_text(encoding="utf-8"))
        print("3560 independent OK")
    else:
        f.write_text(json.dumps(d,indent=2)+"\n",encoding="utf-8")
