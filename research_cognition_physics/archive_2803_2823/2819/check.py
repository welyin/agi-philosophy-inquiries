"""Physical half/full transfers and four delivered slots holding a neutral qutrit."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def color_maps():
    eps=np.zeros((3,3,3))
    for p in itertools.permutations(range(3)):
        inv=sum(a>b for i,a in enumerate(p) for b in p[i+1:])
        eps[p]=(-1)**inv/math.sqrt(6)
    maps=np.zeros((4,81,3))
    for row,colors in enumerate(itertools.product(range(3),repeat=4)):
        for j,c in enumerate(colors):
            maps[j,row,c]=(-1)**j*eps[colors[:j]+colors[j+1:]]
    gram=np.einsum("aij,bij->ab",maps,maps)/3
    ev,rot=np.linalg.eigh(gram)
    assert np.allclose(ev,[0,4/3,4/3,4/3])
    W=np.einsum("aj,aic->jic",rot[:,1:]/np.sqrt(ev[1:]),maps)
    for i,j in itertools.product(range(3),repeat=2):
        assert np.allclose(W[i].T@W[j],int(i==j)*np.eye(3))
    return W,ev


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    h=cfg["h"];n=cfg["half_cycles"];s=math.sqrt(2)*h
    delta=2*s*(n-1)/math.sqrt(2*n-1);omega=math.sqrt(delta**2+4*s*s)
    T=2*math.pi*n/omega
    ham=np.array([[0,h,0],[h,delta,h],[0,h,0]])
    ev,U=np.linalg.eigh(ham)
    def pulse(t):return (U*np.exp(-1j*t*ev))@U.T
    H,F=pulse(T/2),pulse(T)
    assert abs(abs(H[2,0])**2-.5)<1e-12 and abs(F[2,0])>1-1e-12
    assert max(abs(H[1,0]),abs(F[1,0]))<1e-12
    W,gram=color_maps()
    # All label information can be decoded from the four actual arrival slots.
    rng=np.random.default_rng(2819);psi=rng.normal(size=(3,4))+1j*rng.normal(size=(3,4))
    psi/=np.linalg.norm(psi)
    full=np.einsum("jsc,jr->scr",W,psi)/math.sqrt(3)
    recovered=np.einsum("ksd,scr->kdcr",W.conj(),full)
    assert np.max(abs(recovered-np.einsum("kr,dc->kdcr",psi,np.eye(3))/math.sqrt(3)))<1e-13
    spectator=np.einsum("scr,sdr->cd",full,full.conj())
    assert np.max(abs(spectator-np.eye(3)/3))<1e-13
    u,v=cfg["competitor_h_ratio"];bound=(2*u*v/(u*u+v*v))**2
    err=cfg["slots"]*cfg["calibrated_gate_operator_error_each"]+cfg["color_commuting_readout_error"]
    return {"delta":delta,"full_time":T,"half_time":T/2,"effective_exchange_magnitude":h*h/delta,
            "individual_peak_mediator_population":.5*(1-(delta/omega)**2),
            "four_arrival_probabilities_ideal":[1/16,1],
            "multiplicity_gram_spectrum":[round(float(x),10) for x in gram],
            "unequal_port_all_four_upper_any_time":bound**4,
            "full_four_arrival_gap_after_two_complete_errors":1-bound**4-2*err,
            "full_qutrit_entanglement_test_lower_after_errors":1-err}


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--write",action="store_true")
    data=run();path=HERE/"results.json"
    if ap.parse_args().write:path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    else:
        old=json.loads(path.read_text(encoding="utf8"))
        for k in data:np.testing.assert_allclose(data[k],old[k],rtol=1e-12,atol=1e-13)
    print("2819: matched scalar, four arriving carriers, partner and compensator")
