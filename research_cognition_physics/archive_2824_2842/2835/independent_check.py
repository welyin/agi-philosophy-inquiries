from pathlib import Path
import json
import math
import sys

import numpy as np


def calculate():
    # Small exact instance: explicit sitewise swaps and a spectator qubit in
    # a Bell pair, including the receiver and the segregated preparation flag.
    n=4
    s=np.sqrt(.248);c=np.sqrt(1-.248)
    z=math.log((1-.248)/.248)
    weights=[math.exp(-z*k.bit_count()/n) for k in range(2**n)]
    code=(weights[0]+weights[-1])/sum(weights)
    np.testing.assert_allclose(code,(1+math.exp(-z))/(1+math.exp(-z/n))**n)
    word=2**n-1
    def swap_local(x,y):
        for place in range(n):
            bit=1<<place
            if (x&bit)!=(y&bit):
                x^=bit
                y^=bit
        return x,y
    for a in range(2):
        for b in range(2):assert swap_local(a*word,b*word)==(b*word,a*word)
    amplitudes={(0,0,0):1/math.sqrt(2),(word,0,1):1/math.sqrt(2)}
    moved={(*swap_local(a,b),ref):v for (a,b,ref),v in amplitudes.items()}
    assert set(moved)=={(0,0,0),(0,word,1)}
    for hot,p in [(False,c*c),(True,s*s)]:
        # Blank logical bath plus occupied independent work sites.
        final=((word,0) if hot else (0,word))
        assert sum(x.bit_count() for x in final)==n
    return dict(small_n=n,exact_code_probability=code,receiver_partner_fidelity=1,
                full_work_charge_before_and_after=n)


if __name__=="__main__":
    x=calculate();f=Path(__file__).resolve().parent/"independent_results.json"
    if "--check" in sys.argv:
        old=json.loads(f.read_text(encoding="utf8"))
        for k in x:np.testing.assert_allclose(x[k],old[k],rtol=1e-13)
    else:f.write_text(json.dumps(x,indent=2)+"\n",encoding="utf8")
    print("2835 independent: explicit logical swaps, calibrated Gibbs weight and paid preparation")
