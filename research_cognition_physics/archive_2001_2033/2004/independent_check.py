"""Can an exchange-symmetric fill choice leave the unknown ancestor intact?"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
I=np.eye(2)


def close(a,b):
    np.testing.assert_allclose(a,b,atol=2e-13,rtol=0)


def projection(v):
    return np.outer(v,v.conj())


def number(x):
    return round(float(x),12)


def run():
    original=runpy.run_path(str(HERE/"../../archive_1818_1854/1824/check.py"))
    birth,_=original["original"]()
    y=original["Y"]
    signs=[(I+y)/2,(I-y)/2]
    meter=runpy.run_path(str(HERE/"../../archive_1818_1854/1847/check.py"))
    gate=meter["energy_gate"](5)
    bath=np.array([9,3,3,1])/16
    heat=[]
    for r in range(2):
        joint=np.zeros((3,3))
        joint[0,r]=1
        avg,hist=meter["compare"](joint,tuple(range(3)),bath,gate)
        close(avg,r-.5)
        heat.append(hist)
    heat=np.array(heat)
    trade=np.array([[0,1],[1,0]])
    parity=np.diag([1,-1])
    even,odd=[np.kron(np.array([1,k])/np.sqrt(2),I[:,r])
              for r,k in enumerate((1,-1))]
    sym=np.kron(trade,parity)
    close(sym @ even,even)
    close(sym @ odd,odd)
    ysum=np.kron(y,I)+np.kron(I,y)
    labels=[np.diag([1,0]),np.diag([0,1])]
    local_generators=[np.kron(np.kron(label,I),ysum) for label in labels]
    bell=I.reshape(-1)/np.sqrt(2)
    output={}
    for name,probs,phases in [
            ("independent_tag",[.5,.5],[0.,0.]),
            ("hidden_sign",[.5,.5],[0.,np.pi]),
            ("biased_mark",[.1,.9],[0.,0.])]:
        tags=[np.sqrt(1-u)*even+np.exp(1j*theta)*np.sqrt(u)*odd
              for u,theta in zip(probs,phases)]
        v=sum(np.kron(tag[:,None],birth @ s) for tag,s in zip(tags,signs))
        close(v.conj().T @ v,I)
        close(np.kron(sym,np.eye(4)) @ v,v)
        for gen in local_generators:
            close(gen @ v,np.zeros_like(v))
        # Keep the actual record and flag when undoing the return-bit encoding.
        returned=np.kron(np.eye(4),birth.conj().T) @ v
        rho=np.kron(returned,I) @ bell
        rho=rho.reshape(4,4)
        choi=rho.T @ rho.conj()
        coherence=np.vdot(tags[1],tags[0])
        raw=np.vdot(bell,choi @ bell).real
        close(raw,(1+coherence.real)/2)
        for s,tag in zip(signs,tags):
            state=projection(tag).reshape(2,2,2,2)
            close(np.diag(np.trace(state,axis1=1,axis2=3)),[.5,.5])
        cap=np.sqrt(probs[0]*probs[1])+np.sqrt((1-probs[0])*(1-probs[1]))
        assert abs(coherence)<=cap+1e-13
        mean=np.asarray([(1-u)*heat[0]+u*heat[1] for u in probs]) @ np.arange(-2,3)
        close(mean,np.array(probs)-.5)
        output[name]={"mean_heat_in_gaps_by_input_sign":list(map(number,mean)),
                      "optimal_unflagged_Bell":number((1+abs(coherence))/2),
                      "upper_from_two_heat_means":number((1+cap)/2)}
    # The hidden-sign case conditionally applies I or Y with equal probability.
    tv=sum(abs(heat[0]-heat[1]))/2
    f_heat_only=sum(np.maximum(.5*heat[0],.5*heat[1]))
    close(tv,9/16)
    close(f_heat_only,25/32)
    return {"symmetric_chargeless_birth_examples":output,
            "thermal_bins_in_gaps":[-2,-1,0,1,2],
            "conditional_thermal_distributions":heat.tolist(),
            "hidden_sign_Bell_by_access":{"no_report":.5,"only_net_heat":number(f_heat_only),
                                         "flag_or_both_energies":1}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    record=json.dumps(run(),indent=2)+"\n"
    target=HERE/"independent_results.json"
    if args.check:
        if target.read_text(encoding="utf-8")!=record:
            raise SystemExit("coherent fill review mismatch")
    else:
        target.write_text(record,encoding="utf-8")
    print("2004 independent",hashlib.sha256(record.encode()).hexdigest()[:12])
