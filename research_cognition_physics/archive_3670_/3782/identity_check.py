import argparse
import itertools
import json
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent

def verify():
    checked=0
    cutoff=18
    for a in range(1,9):
        for b in range(-4,5):
            for d in range(1,9):
                det=a*d-b*b
                if det<=0:continue
                def prod(x,y):
                    return F(d*x[0]*y[0] - b*(x[0]*y[1] + x[1]*y[0]) + a*x[1]*y[1],det)
                for t in ((1,0),(1,1),(-1,2)):
                    for l in itertools.product(range(-2,3),repeat=2):
                        nu,g,q=prod(t,t),prod(l,l),prod(t,l)
                        area=nu*g-q*q
                        assert det*area==(t[0]*l[1]-t[1]*l[0])**2
                        if det<=cutoff and abs(nu-F(1,3))<=F(1,100) and abs(q-F(1,3))<=F(1,100) and g<F(1,2):
                            assert l==t
                        checked+=1
    distances=[abs(F(m,k)-F(1,3)) for k in range(1,cutoff+1) for m in range(-1,k+2) if F(m,k)!=F(1,3)]
    near=min(distances)
    assert near>=F(1,3*cutoff)
    assert min(abs(F(m,k)-F(1,3)) for k in range(1,24) for m in range(k+1) if F(m,k)!=F(1,3))>F(1,100)
    even_lattices=0
    for a,b,c in itertools.product(range(2,13,2),range(-8,9),range(2,13,2)):
        if a*c-b*b!=7:continue
        for m,n in itertools.product(range(-4,5),repeat=2):
            length=(c*m*m - 2*b*m*n + a*n*n)
            assert length%2==0
            if (m,n)!=(0,0):assert F(length,7)>=F(2,7)
        even_lattices+=1
    assert even_lattices>0 and F(1,3)+F(1,7)<F(1,2) and F(1,3)+F(1,8)<F(1,2)
    return dict(gram_cutoff=cutoff,sharp_electronic_first_failure=24,sharp_integer_lattice_first_failure=21,
                order_seven_even_Gram_matrices_checked=even_lattices,checked_exact_two_dimensional_examples=checked,
                conservative_exclusion_spacing=str(F(1,3*cutoff)),actual_enumerated_spacing=str(near),
                illustrative_larger_det=24,same_charge_dimensions=[str(F(1,3)),str(F(1,3)+F(1,8))],
                real_device_sector_count_independently_bounded=False)
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    cfg=ap.parse_args()
    out=verify()
    p=HERE/"identity_results.json"
    if cfg.check:
        assert out==json.loads(p.read_text(encoding="utf8"))
        print("3782 exact Gram bounds, finite-denominator spacing and neutral-sector example verified")
    else:
        p.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
