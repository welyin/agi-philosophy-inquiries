"""Cross-scale delay and filtering of locally isospeed branches in a finite-period coating."""
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
OUTPUT="independent_results.json"


def compute(_cfg):
    eq=json.loads((HERE/"../3578/results.json").read_bytes())
    a=eq["selected_spacing_in_s"]
    wh=a*a*np.exp(1-a*a)
    ys,ss,taus,hs=[],[],[],[]
    for f in (1.,1.36):
        h=np.sqrt(3)*a*f/2
        rr=(a/2)**2+h*h
        w=rr*np.exp(1-rr)
        ys.append(np.sqrt(2*w))
        ss.append(2*wh*w+w*w)
        taus.append(1/ys[-1])  # traversing one thick stack, in units of its row count N
        hs.append(h)
    yn=ys[1]/ys[0]
    yf=yn*ss[0]/ss[1]
    def discriminant(p,y):
        x=np.asarray(taus)*p
        return np.cos(x[0])*np.cos(x[1])-.5*(y+1/y)*np.sin(x[0])*np.sin(x[1])
    result={}
    for key,y in (("node",yn),("face",yf)):
        T=np.sqrt(sum(x*x for x in taus)+(y+1/y)*np.prod(taus))
        center=np.pi/sum(taus)
        lo,hi=0.,center
        for _ in range(64):
            mid=(lo+hi)/2
            if discriminant(mid,y)<-1:
                hi=mid
            else:
                lo=mid
        result[key]=dict(admittance_ratio=y,homogenized_speed=sum(hs)/T,
                         scaled_frequency_first_stop=mid)
    mid=np.mean([row["scaled_frequency_first_stop"] for row in result.values()])
    vals=[discriminant(mid,y) for y in (yn,yf)]
    assert min(vals)<-1<max(vals)
    return dict(channels=result,scaled_test_frequency=mid,
                node_face_cos_bloch=vals,normalized_stack_lengths=hs)

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
