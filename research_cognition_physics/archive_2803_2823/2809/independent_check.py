"""Check twirling, finite pulse and reference back-action by matrix exponentiation."""
import json
import math
from pathlib import Path
import numpy as np

OUTPUT="independent_results.json"


def run():
    cfg=json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf8"))
    m=cfg["reference_max_rung"]
    nr=m+1
    e=cfg["drive_epsilon"]
    theta=math.pi/3
    ref=np.sqrt(2/(m+2))*np.sin(math.pi*np.arange(1,m+2)/(m+2))
    k=np.array([[0,0],[1,0]],complex)
    jump=np.kron(k,np.diag(np.ones(m),1))
    charge=np.repeat(np.arange(2),nr)+np.tile(np.arange(nr),2)
    rj=np.diag(np.tile(np.arange(nr),2))
    x=np.array([[0,1],[1,0]],complex)
    y=np.array([[0,-1j],[1j,0]])
    z=np.diag([1,-1])
    def born(phase, drive, p, split=False):
        vec=np.kron(np.array([1,drive])/math.sqrt(1+abs(drive)**2),ref)
        rho=np.outer(vec,vec.conj())
        eq=charge[:,None]==charge[None,:]
        rho=rho*(np.eye(len(rho)) if split else eq)
        O=np.exp(-1j*phase)*jump+np.exp(1j*phase)*jump.conj().T
        assert np.max(abs((charge[:,None]-charge[None,:])*O))<1e-13
        gen=np.kron(z,O)
        lam,V=np.linalg.eigh(gen)
        U=(V*np.exp(-.5j*theta*lam))@V.conj().T
        initial=np.kron((np.eye(2)+(1-2*p)*x)/2,rho)
        final=U@initial@U.conj().T
        prob=float(np.trace(final@np.kron((np.eye(2)+y)/2,np.eye(2*nr))).real)
        change=float(np.trace((final-initial)@np.kron(np.eye(2),rj)).real)
        assert abs(np.trace((final-initial)@np.kron(np.eye(2),np.diag(charge))))<1e-12
        return prob,change
    outcomes=[]
    for p in cfg["thermal_pointer_occupancy"]:
        pairs=[]
        for phase,drive in ((0,e),(math.pi/2,1j*e)):
            plus,change=born(phase,drive,p)
            minus,_=born(phase,-drive,p)
            a,_=born(phase,drive,p,True)
            b,_=born(phase,-drive,p,True)
            assert abs(a-b)<1e-13 and abs(plus-minus)>.061
            pairs.append(round(abs(plus-minus),12))
            assert abs(change+.183787128713)<1e-10
        outcomes.append(pairs)
    return {"global_twirl_quadrature_gaps":outcomes,"separate_twirl_gap_at_tolerance":0,
            "charge_conservation_tolerance":1e-12,"reference_mean_rung_change":round(change,12)}
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = run()
    target = Path(__file__).with_name(OUTPUT)
    if args.write:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    else:
        assert json.loads(target.read_text(encoding="utf8")) == result
    print("PASS", OUTPUT)
