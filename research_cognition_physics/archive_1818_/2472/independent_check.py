"""Optimal original-partner recovery at a fixed all-input success rate."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def clipped(own, other, rate):
    shared = (own>0)&(other>0)
    recovered = np.zeros_like(own)
    cap = sum(own[shared])
    if rate>=cap:
        recovered[shared] = own[shared]
        exclusive = (own>0)&~shared
        if np.any(exclusive):
            recovered[exclusive] = (rate-cap)*own[exclusive]/sum(own[exclusive])
        return recovered
    low, high = 1., max(own[shared]/other[shared])
    for _ in range(70):
        mid = (low+high)/2
        if sum(np.minimum(own[shared],mid*other[shared])) >= rate:
            high = mid
        else:
            low = mid
    recovered[shared] = np.minimum(own[shared],high*other[shared])
    return recovered


def allocations(p, q, rate):
    overlap = np.minimum(p,q)
    threshold = sum(overlap)
    if rate<=threshold:
        a = overlap*(rate/threshold)
        return a,a.copy()
    return clipped(p,q,rate),clipped(q,p,rate)


def encoded_projectors():
    path = Path(__file__).resolve().parents[3]/"猜想/知行闭环的分化与物质生成猜想/闭环分化验证"
    sys.path.insert(0,str(path))
    import quantum_recursive_ports as original
    actual, clock = original.tick(original.seed(0,0),0,7)
    encoder = actual[1,0,0,:2,:2,0,0,:].reshape(4,2)
    eye = np.eye(2)
    y = np.array([[0,-1j],[1j,0]])
    result = []
    for sign in (1,-1):
        port = np.kron((eye+sign*y)/2,eye)
        logical = encoder.conj().T@port@encoder
        np.testing.assert_allclose(port@encoder,encoder@logical,atol=1e-12)
        np.testing.assert_allclose(logical@logical,logical,atol=1e-12)
        np.testing.assert_allclose(np.trace(logical),1.,atol=1e-12)
        result.append(logical)
    assert clock==1
    np.testing.assert_allclose(sum(result),eye,atol=1e-12)
    return result


def fidelity(p,q,rate,projectors):
    a,b = allocations(p,q,rate)
    for kept,nominal in ((a,p),(b,q)):
        assert np.all(kept>=-1e-12) and np.all(kept<=nominal+1e-12)
        assert abs(sum(kept)-rate)<1e-12
    ops = [np.sqrt(x)*projectors[0]+np.sqrt(y)*projectors[1] for x,y in zip(a,b)]
    np.testing.assert_allclose(sum(k.conj().T@k for k in ops),rate*np.eye(2),atol=1e-12)
    bell = sum(abs(np.trace(k))**2 for k in ops)/(4*rate)
    expected = .5+np.sqrt(a*b).sum()/(2*rate)
    assert abs(bell-expected)<1e-12
    return float(expected)


def run():
    projectors = encoded_projectors()
    p = np.array([.75,.25])
    q = np.array([.5,.5])
    rates = [.5,.6875,.75,.875,1.]
    distributions = {
        "one_receipt":(p,q), "both_copied":(np.diag(p).ravel(),np.diag(q).ravel()),
        "conditionally_independent":(np.outer(p,p).ravel(),np.outer(q,q).ravel()),
        "second_relational_flip":(np.diag(p).ravel(),np.array([0,.5,.5,0]))
    }
    rows = {}
    for name,(left,right) in distributions.items():
        if len(left)==4:
            for joint, single in ((left,p),(right,q)):
                for axis in (0,1):
                    np.testing.assert_allclose(joint.reshape(2,2).sum(axis=axis),single)
        values = [fidelity(left,right,r,projectors) for r in rates]
        rows[name] = {"max_exact_all_input_rate":round(float(np.minimum(left,right).sum()),9),
                      "conditional_Bell_fidelities":[round(x,9) for x in values]}
    assert rows["one_receipt"]==rows["both_copied"]
    assert rows["second_relational_flip"]["conditional_Bell_fidelities"]==[.5]*len(rates)
    assert abs(rows["conditionally_independent"]["max_exact_all_input_rate"]-.6875)<1e-12
    left = np.diag(p).ravel()
    for rate in rates:
        sequence = []
        for weight in np.linspace(0,1,81):
            right = np.array([1-weight,weight,weight,1-weight])/2
            sequence.append(fidelity(left,right,rate,projectors))
        assert min(sequence)>=.5-1e-12 and max(sequence)<=sequence[0]+1e-12
    return {"round":2472,"public_tag_zero_probability_given_each_parent":[.75,.5],
            "input_independent_selected_rates":rates,"conditional_contracts":rows,
            "binary_reference":"archived first clock, two orthogonal Y sectors of daughter code",
            "resource":"both sealed classical records survive in all successes and failures"}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    raw=(json.dumps(result,indent=2)+"\n").encode()
    output=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert result==json.loads(output.read_text(encoding="utf-8"))
    else:
        output.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
