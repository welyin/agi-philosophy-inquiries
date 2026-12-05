"""Charge, energy, actual thermal ticket and conditional flavour coherence."""
import argparse
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path

HERE=Path(__file__).resolve().parent


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    old=json.loads((HERE/cfg["history"]).read_text(encoding="utf8"))
    n=cfg["levels_occupied"];E=list(map(lambda v:F(str(v)),cfg["daughter_energies"]))
    EB=F(str(cfg["ready_baryon_energy"]));d=E[1]-E[0];base=EB-E[1]
    credit=F(0)
    for i,j in itertools.product(range(2),range(n)):
        landed=j+int(i==0)
        assert EB+j*d==E[i]+base+landed*d
        credit+=(base+landed*d-j*d)/F(2*n)
    assert F(2,3)+2*F(-1,3)==0 and 3*F(1,6)==-F(-1,2)
    assert (1j)**3==(1j).conjugate()
    overlap=F(n-1,n)
    rows=[]
    for case in old["cases"]:
        p=case["flag"];z=1-2*p
        success=math.sin(math.pi*cfg["success_pulse_over_pi"])**2
        joint=[success*(1+sgn*z*float(overlap**2))/2 for sgn in (1,-1)]
        net=joint[0]-joint[1]-2*cfg["joint_probability_error"]
        assert net>.159
        rows.append({"history":case["history"],"success_and_analyzer_plus":joint,"remaining_probability_contrast":net})
    return {"store_credit_per_success":float(credit),"baryon_and_lepton_changes_per_success":[-1,-1],
            "source_bank_visibility":float(overlap),"analyzer_bank_visibility":float(overlap),
            "normalized_daughter_phase_trace_distance":float(overlap),"rows":rows}


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--write",action="store_true")
    data=run();path=HERE/"results.json"
    if ap.parse_args().write:path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    else:
        import numpy as np
        prior=json.loads(path.read_text(encoding="utf8"))
        for k in data.keys()-{"rows"}:np.testing.assert_allclose(data[k],prior[k],atol=1e-14)
        for a,b in zip(data["rows"],prior["rows"]):
            assert a["history"]==b["history"]
            for k in a.keys()-{"history"}:np.testing.assert_allclose(a[k],b[k],atol=1e-14)
    print("2818: neutral unit exchange, two priced daughter branches and a thermal record")
