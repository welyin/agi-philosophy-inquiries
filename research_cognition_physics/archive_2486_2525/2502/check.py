"""Eight physical spin halves, exact exchange in the 70-state zero-magnetization subspace."""
import argparse
import hashlib
import itertools
import json
from math import sqrt
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def physical(config):
    words=[w for w in range(256) if w.bit_count()==4]
    address={w:i for i,w in enumerate(words)}
    eye=np.eye(len(words))
    def swap(i,j):
        mask=(1<<(8-i))|(1<<(8-j))
        perm=[address[w^mask if (w&mask).bit_count()==1 else w] for w in words]
        return eye[:,perm]
    def spin_project(sites,j):
        n=len(sites)
        casimir=(3*n/4-n*(n-1)/4)*eye.copy()
        for i,m in itertools.combinations(sites,2):
            casimir+=swap(i,m)
        out=eye.copy()
        for two_l in range(n%2,n+1,2):
            l=two_l/2
            if l!=j:
                out=out@(casimir-l*(l+1)*eye)/(j*(j+1)-l*(l+1))
        assert np.allclose(out,out.T) and np.allclose(out@out,out)
        return out
    def unit(v):
        assert np.linalg.norm(v)>1e-8
        return v/np.linalg.norm(v)
    P=spin_project(range(1,9),0)@spin_project(config["A"],1)@spin_project(config["B"],.5)
    assert np.allclose(P@P,P) and np.isclose(np.trace(P),6)
    S=swap(*config["cross"])
    T=P@S@P
    low=spin_project((1,2,3),.5)
    sing=spin_project((7,8),0)
    mid=spin_project((1,2),1)
    expected=[[-.5,5/6],[1,1/3]]
    multiplicities=[]
    for row,aa in enumerate((low,eye-low)):
        mult=[]
        for col,bb in enumerate((sing,eye-sing)):
            sub=P@aa@bb
            assert np.allclose(T@sub,expected[row][col]*sub)
            mult.append(round(np.trace(sub)))
        multiplicities.append(mult)
    # A=low is chosen in the j12=1 copy; transport local phase conventions to
    # the other three rays using actual within-block exchanges.
    origin=P@mid@low@sing
    v00=unit(origin[:,np.argmax(np.diag(origin))])
    v01=unit((eye-sing)@swap(5,7)@v00)
    v10=unit((eye-low)@swap(3,4)@v00)
    v11=unit((eye-low)@swap(3,4)@v01)
    assert np.allclose(v11,unit((eye-sing)@swap(5,7)@v10))
    basis=np.stack((v00,v01,v10,v11),axis=1)
    assert np.allclose(basis.T@basis,np.eye(4))
    init=basis@np.ones(4)/2
    final=S@init
    amp=(basis.T@final).reshape(2,2)
    assert np.allclose(amp,np.array(expected)/2)
    success=float(np.linalg.norm(P@final)**2)
    bell=float(abs(np.vdot((v01+v10)/sqrt(2),final))**2)
    concurrence=2*abs(float(np.linalg.det(amp)))/success
    assert np.isclose(success,37/72) and np.isclose(bell,121/288) and np.isclose(concurrence,36/37)
    # Trace over the unknown six-level business reference is represented by P/6.
    eye_code=P/6
    def return_ledger(kraus):
        p=sum(float(np.trace(P@k@eye_code@k.T)) for k in kraus)
        f=sum(float(np.trace(P@k)/6)**2 for k in kraus)
        return [p,f]
    naked=return_ledger([S])
    undo=return_ledger([S@S])
    original_pair=swap(*config["original_dimer_readout"])
    midway=[S@((eye+sgn*original_pair)/2)@S for sgn in (-1,1)]
    assert np.allclose(midway[0],(eye-swap(3,5))/2)
    replay=return_ledger(midway)
    assert np.allclose(naked,[.5,1/9]) and np.allclose(undo,[1.,1.])
    assert np.allclose(replay,[.75,5/9])
    # EA s78, with both (34),(56) initially triplets and their spin sum zero.
    oldcode=P@spin_project((1,2),0)@sing
    ea=unit(oldcode[:,np.argmax(np.diag(oldcode))])
    oldout=S@ea
    t34=(eye+swap(3,4))/2
    t56=(eye+swap(5,6))/2
    assert np.allclose(t34@ea,ea) and np.allclose(t56@ea,ea)
    assert np.allclose(t34@oldout,t56@oldout)
    triplet_return=float(np.linalg.norm(t34@oldout)**2)
    dE=float(oldout@(t34+t56)@oldout-ea@(t34+t56)@ea)
    assert np.isclose(triplet_return,.25) and np.isclose(dE,-1.5)
    # Existing local pair selectors never accept outside the required A/B spin.
    filterA=spin_project((1,2),0)@t34
    assert np.allclose(spin_project(config["A"],1)@filterA,filterA)
    assert np.allclose(spin_project(config["B"],.5)@sing,sing)
    assert np.isclose(np.trace(P@filterA@sing),1)
    return {"round":2502,"Mzero_physical_dimension":len(words),"business_dimension":6,
            "compressed_exchange_by_spectators":expected,"multiplicity_by_cell":multiplicities,
            "one_cross_product_input":{"code_survival":success,"bell_plus_full_launch":bell,
                "conditional_bell_plus":bell/success,"conditional_concurrence":concurrence,
                "separable_witness_full_launch":success/2-bell},
            "code_survival_and_business_bell_return":{"single":naked,"twice_unread":undo,
                "twice_with_original_34_parity_read":replay},
            "EA_s78_original_dimer_gap":{"energy_shift_in_dimer_units":dE,
                "work_minus_two":1-triplet_return,"work_zero":triplet_return}}


def clean(x):
    if isinstance(x,float): return float(format(x,".10g"))
    if isinstance(x,list): return [clean(y) for y in x]
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    return x


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    data=(json.dumps(clean(physical(cfg)),sort_keys=True,indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        if data!=path.read_bytes(): raise SystemExit("2502 result mismatch")
    else:
        path.write_bytes(data)
    print("2502",hashlib.sha256(data).hexdigest()[:12])


if __name__=="__main__": main()
