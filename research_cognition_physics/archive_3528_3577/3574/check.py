"""Soft collisions on the actual normalized three-node trial and a finite-density competitor."""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def compute(c):
    trial=json.loads((HERE/c["trial"]).read_bytes())
    known=json.loads((HERE/c["certificate"]).read_bytes())
    n=trial["trial_half_width"]
    i,j=np.meshgrid(np.arange(-n,n+1),np.arange(-n,n+1),indexing="ij")
    dd=i*i+j*j
    def window(width):
        return np.rint(10000*np.exp(-dd/(32*width**2))).astype(np.int64)
    f,g=window(trial["trial_scalar_width"]),window(trial["trial_vector_width"])
    f2=[int(x)**2 for x in f.flat]
    p2=[int(z)*int(y)**2 for z,y in zip(dd.flat,g.flat)]
    c2=F(13,80)**2
    norm=sum(f2)**2+2*c2*sum(f2)*sum(p2)
    prob=(sum(x*x for x in f2)+2*c2*sum(x*y for x,y in zip(f2,p2)))/norm
    assert F(0)<prob<F(1)
    # Round the independently certified energy difference DOWN before dividing.
    gap=F(6097,100000)
    assert float(gap)<known["certified_dissociation_gap_lower"]
    result={"trial_same_wing_site_probability":float(prob),"certified_trimer_U_above_zero_below":float(gap/prob)}
    for u in c["sample_U"]:
        result[str(u)]={"trimer_certified_margin":float(gap-u*prob),
                        "density_above_which_dilute_trial_wins":1+(2.068-.11)/u,
                        "competitive_mean_same_site_others_upper":(2.068-.11)/u}
    return result


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            verify(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    data=compute(cfg)
    path=HERE/"results.json"
    if parser.parse_args().check:
        verify(data,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
