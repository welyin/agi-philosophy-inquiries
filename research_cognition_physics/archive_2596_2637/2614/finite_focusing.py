"""Resolve finite positive focusing in the registered Sachs optical model."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
TAU=.96
U_CAP=.02


def envelope(v,start):
    w=v-start
    if 0<w<1:
        return (np.pi*np.sin(2*np.pi*w)-np.pi*np.sin(4*np.pi*w)/2)**2
    return 0.


# The largest allowed coefficient of each pulse is (1+1/2)^2.
# Normalize each realized optical history, not just the ensemble mean.
coefficient=U_CAP/(2.25*TAU*(1.5+3.5)*(5*np.pi*np.pi/8))


def integrated(multipliers,steps):
    r,z=1.,0.
    v=4.5
    h=-v/steps
    def k(t):
        return coefficient*TAU*(multipliers[0]*envelope(t,1)+multipliers[1]*envelope(t,3))
    for _ in range(steps):
        q1=k(v);qm=k(v+h/2);q2=k(v+h)
        a,b=z,-q1*r
        c,d=z+h*b/2,-qm*(r+h*a/2)
        f,g=z+h*d/2,-qm*(r+h*c/2)
        i,j=z+h*g,-q2*(r+h*f)
        r+=h*(a+2*c+2*f+i)/6
        z+=h*(b+2*d+2*g+j)/6
        v+=h
    return 1-r*r


def run(n):
    baseline=integrated([1,1],n)
    outcome={}
    for label,arr in [("early_record_reliable",[(.25,.25),(.25,2.25)]),
                      ("late_record_reliable",[(.25,.25),(2.25,.25)])]:
        avg=sum(integrated(x,n) for x in arr)/2
        mean_power=np.mean(arr,axis=0)
        predicted=float(np.dot(mean_power,[1.5,3.5])/5)
        lo=(1-1.5*U_CAP)*predicted
        hi=predicted/(1-1.5*U_CAP)
        assert lo<avg/baseline<hi
        outcome[label]={"linear_ratio":predicted,"ratio_mean_of_individual_areas":avg/baseline,
                        "ratio_area_of_mean_source":integrated(mean_power,n)/baseline,
                        "conservative_lower":lo,"conservative_upper":hi}
    return outcome


a,b=run(900),run(1800)
assert max(abs(a[n][k]-b[n][k]) for n in a for k in a[n])<2e-8
for n in b:
    b[n]={k:round(v,9) for k,v in b[n].items()}
dest=HERE/"finite_focusing_results.json"
if "--check" in sys.argv:
    assert json.loads(dest.read_text(encoding="utf-8"))==b
else:
    dest.write_text(json.dumps(b,indent=2,sort_keys=True)+"\n",encoding="utf-8")
print("PASS", hashlib.sha256(dest.read_bytes()).hexdigest()[:12])
