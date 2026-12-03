"""Two-ended fixed-plane response to a real address-moving collision."""
import hashlib
import importlib.util
import json
import math
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
def old(path, name):
    spec=importlib.util.spec_from_file_location(name,HERE/path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def run():
    flux=old("../2095/exact_flux.py","marked_scatter")
    oldbody=old("../2092/check.py","nine_material")
    receipt=Fraction()
    for tag in [0,0,0,2]:
        for side in (1,-1):
            receipt+=flux.collision((tag,(1,0)),side).get((1,(0,1)),Fraction(0))/8
    assert receipt>0
    def ports(x,bits):
        modes,S=oldbody.exact(x+2.5,1,2.5,2)
        col=modes.index((0,bits))
        indices=[col,col+len(modes)]
        sub=S[np.ix_(indices,indices)]
        np.testing.assert_allclose(sub.conj().T@sub,np.eye(2),atol=1e-13)
        return sub
    checks=[]
    for x in (1.7,2.3):
        before,after=(ports(x,s) for s in [(1,0),(0,1)])
        v=math.sqrt(x*(4-x))
        expected=4/v
        h=1.e-5
        def shifts(z):
            a=ports(z,(1,0))
            b=ports(z,(0,1))
            return np.array([b[1,0]/a[1,0],b[0,1]/a[0,1],b[0,0]/a[0,0],
                             np.linalg.det(b)/np.linalg.det(a)])
        def q(z,s):
            center=ports(z,s)
            deriv=(ports(z+h,s)-ports(z-h,s))/(2*h)
            return -1j*center.conj().T@deriv
        delay=np.angle(shifts(x+h)/shifts(x-h))/(2*h)
        np.testing.assert_allclose(delay,[expected,-expected,0,0],atol=2e-8)
        delta=q(x,(0,1))-q(x,(1,0))
        refl=float(abs(before[1,0])**2)
        np.testing.assert_allclose(delta.diagonal().real,[expected*refl,-expected*refl],atol=3e-8)
        np.testing.assert_allclose(np.linalg.det(after),np.linalg.det(before),atol=1e-13)
        checks.append(dict(x=x, reflected_probability=round(refl,9),
                           reflection_delay_difference_L_R=[round(expected,8),round(-expected,8)],
                           full_outgoing_mean_delay_difference_L_R=[round(expected*refl,8),round(-expected*refl,8)],
                           transmission_and_determinant_change=[0,0]))
    return dict(unsorted_probability_of_moving_A_to_B=str(receipt), exact_fixed_plane_checks=checks)

if __name__=="__main__":
    dest=HERE/"independent_results.json"
    data=run()
    if "--check" in sys.argv:
        assert json.loads(dest.read_bytes())==data
    else:
        with dest.open("x",encoding="utf8") as out:
            json.dump(data,out,indent=2)
            out.write("\n")
    print("2099 reciprocal delay and physical receipt",hashlib.sha256(dest.read_bytes()).hexdigest()[:12])
