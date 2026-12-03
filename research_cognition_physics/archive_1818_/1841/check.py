"""Keep both clock halves, all four flags, the source, and the outgoing KG modes."""
import argparse
from pathlib import Path
import hashlib
import json
import math
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def close(x,y):
    np.testing.assert_allclose(x,y,atol=3e-12,rtol=0)


def physical_pair():
    prior = runpy.run_path(str(HERE/CFG["birth_and_boundary"]))
    gamma,_,old,h,_,_,_ = prior["prep"]()
    converter = runpy.run_path(str(HERE/CFG["pair_release"]))["converter"]()
    # Recover the shared valence direction from the two original physical
    # contact blocks. No eigenbasis on an independently made-up ancilla.
    w,v = h[2:7,7:9],h[2:7,14:16]
    _,vectors = np.linalg.eigh(w.conj().T@v)
    s = vectors[:,-1]
    high = w@s
    close(high,v@s)
    b4,b6 = np.r_[s,np.zeros(5)],np.r_[np.zeros(2),high]
    p = CFG["pair_probability"]
    t = math.asin(math.sqrt(p))/math.sqrt(2)
    initial = np.kron(np.eye(3)[0],b6)
    psi = (np.kron(converter,np.eye(7))@old["unitary"](h,t)@initial).reshape(3,7)
    # Temporary local basis on the two registered output states: boundary
    # first (four,six), field second (vacuum,x-pair), both measured in gap units.
    pair = np.stack([psi[:2]@i.conj() for i in (b4,b6)])
    close(np.linalg.norm(pair),1)
    close(abs(pair)**2,[[0,p],[1-p,0]])
    return pair,float(gamma[0,0]*.1)


def scalar_stress(mu):
    """Compute the compression from real field annihilation/creation operators."""
    omega = np.sqrt(2.)
    gap = 2*omega
    annihilate = np.diag(np.sqrt(np.arange(1,4)),1)
    plus = np.kron(annihilate,np.eye(4))
    minus = np.kron(np.eye(4),annihilate)
    d = -1j*((omega-mu)*plus+(omega+mu)*minus)/np.sqrt(2*omega)
    # Normal ordering subtracts the same box vacuum. Other vacuum modes cancel.
    square = (d+d.conj().T)@(d+d.conj().T)
    projected = (square-square[0,0]*np.eye(16))[np.ix_([0,5],[0,5])]/gap
    u = (mu/omega)**2
    close(projected,[[0,-(1-u)/2],[-(1-u)/2,1+u]])
    return projected


def run():
    pair,registered = physical_pair()
    close(registered,1/18)
    clock = np.array([[0.,1.],[1.,0.]])/np.sqrt(2)
    full = np.einsum("bf,rc->brfc",pair,clock)
    # Correct the known emitter phase on an occupied level; commutes with H.
    full[:,:,1,:] *= np.exp(1j*(np.angle(pair[1,0])-np.angle(pair[0,1])))
    br = np.eye(4)
    flags = [br[0],(br[1]+br[2])/np.sqrt(2),(br[1]-br[2])/np.sqrt(2),br[3]]
    energy = np.diag([0.,1.,1.,2.])
    out = {}
    for mu in (0,1):
        local = scalar_stress(mu)
        rel = np.diag(np.repeat(np.diag(local),2)).astype(complex)
        rel[1,2] = rel[2,1] = local[0,1]
        close(rel@energy,energy@rel)
        rows = []
        for w in flags:
            projector = np.outer(w,w)
            close(energy@projector,projector@energy)
            v = w@full.reshape(4,4)
            probability = np.vdot(v,v).real
            vc = v/np.sqrt(probability)
            reduced = vc.reshape(2,2)@vc.reshape(2,2).conj().T
            close(reduced[0,1],0)
            def value(phase):
                rot = np.diag([1,np.exp(-1j*phase),1,np.exp(-1j*phase)])
                return np.vdot(rot@vc,rel@rot@vc).real
            diag = np.trace(reduced@local).real
            # Average numerically over a real, calibrated relative-phase menu;
            # Legendre quadrature is a second check on the exact sinc factor.
            pts,weights = np.polynomial.legendre.leggauss(16)
            finite = sum(wt*value(x*np.pi/2) for x,wt in zip(pts,weights))/2
            close(finite,diag+(value(0)-diag)*2/np.pi)
            rows.append({"flag_probability_on_registered_branch":round(float(probability),9),
                         "field_only":round(float(diag),9),
                         "shared_clock_readout":round(float(value(0)),9),
                         "shared_clock_finite_phase_window":round(float(finite),9)})
        close(sum(r["flag_probability_on_registered_branch"] for r in rows),1)
        for key in ("field_only","shared_clock_readout","shared_clock_finite_phase_window"):
            value_all = sum(r["flag_probability_on_registered_branch"]*r[key] for r in rows)
            assert abs(value_all-.2*(1+.5*mu**2))<1e-8
        out[str(mu)] = rows
    close(out["0"][1]["shared_clock_readout"],-.2)
    close(out["1"][1]["shared_clock_readout"],.1)
    return {"eligible_input_fraction":"1/18","each_phase_flag_all_trials":"1/72",
            "flag_order":["zero","plus","minus","two"],
            "transverse_and_axial":out, "both_clocks_energy":"one gap exactly"}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=run()
    path=HERE/"results.json"
    if args.check:
        if json.loads(path.read_bytes())!=data:
            raise ValueError("Stored calculation differs")
        print("1841 PASS",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
