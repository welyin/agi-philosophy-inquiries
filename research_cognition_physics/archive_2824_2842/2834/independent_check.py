import json
import math
import sys
from decimal import Decimal, localcontext
from pathlib import Path


def compute():
    q=Path(__file__).resolve().parent
    d=json.loads((q/"inputs.json").read_text(encoding="utf8"))
    source=json.loads((q/d["mass_source"]).read_text(encoding="utf8"))
    with localcontext() as ctx:
        ctx.prec=65
        D=Decimal
        m=D(str(source["light_neutral_masses_eV"][0]))
        z=D(str(d["individual_clock_energy_bandwidth_GeV"]))*D(10)**9*D(d["ell_num"])/D(d["ell_den"])/(2*m)
        c=D(1)-z*z/2+z**4/24-z**6/720+z**8/40320
        t=D(str(d["target_signed_probability_separation"]))
        n_p=math.ceil((1-t*t).ln()/(2*c.ln()))
        n=math.ceil(float(t/z))
        def sin(x):return x-x**3/6+x**5/120-x**7/5040+x**9/362880
        while sin(n*z)<t:n+=1
        assert sin((n-1)*z)<t<=sin(n*z)
        assert (1-c**(2*n_p)).sqrt()>=t>(1-c**(2*(n_p-1))).sqrt()
        return dict(entangled_minimum=n,independent_minimum=n_p,
                    one_unit_visibility=float(sin(z)))


if __name__=="__main__":
    d=compute();q=Path(__file__).resolve().parent/"independent_results.json"
    if "--check" in sys.argv:assert d==json.loads(q.read_text(encoding="utf8"))
    else:q.write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    print("2834 independent: 65-digit overlaps and adjacent-integer optimal clock counts")
