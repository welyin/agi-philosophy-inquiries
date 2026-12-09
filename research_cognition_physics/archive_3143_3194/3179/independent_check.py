"""Three concentric electrodes with a movable charged return, exact rational work."""
import argparse
import json
from fractions import Fraction as F
from math import sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def run():
    # Lengths in mm; energy unit k_e q0^2 /(2 mm).
    d1, d2, s = F(1,5), F(1,10), F(1)
    qa, qc = -2, 3
    initial = qa**2*d1+qc**2*d2
    delta_min = d2**2*s/(1+d2*s)
    delta_max = d2

    def v_work(d):
        return qa**2*d1**2/(d1+d)+qc**2*d2**2/(d2-d)-initial

    cases=[]
    for b in [F(4),F(8)]:
        a = 1/(d1+1/b)
        c = 1/(1/b-d2)
        assert 0<a<b<b+s<c
        assert 1/a-1/b == d1 and 1/b-1/c == d2
        d = 1/b-1/(b+s)
        assert delta_min<d<delta_max
        # Capacitances in mm / k_e; fixed potentials in k_e q0 / mm.
        a_after, c_after = qa*d1/(d1+d), qc*d2/(d2-d)
        source_work = 2*(qa*d1*(a_after-qa)+qc*d2*(c_after-qc))
        field_change_v = a_after**2*(d1+d)+c_after**2*(d2-d)-initial
        fixed_v = v_work(d)
        fixed_q = initial-(qa**2*(d1+d)+qc**2*(d2-d))
        assert source_work-field_change_v == fixed_v == field_change_v
        assert fixed_q == (qc**2-qa**2)*d
        # Independent virtual-work test integrating the Maxwell stresses in both gaps.
        nodes,weights = np.polynomial.legendre.leggauss(40)
        radius = float(b)+(1+nodes)*float(s)/2
        delta = float(1/b)-1/radius
        aq = qa*float(d1)/(float(d1)+delta)
        cq = qc*float(d2)/(float(d2)-delta)
        for exact,numeric in [(fixed_q,(qc**2-qa**2)/radius**2),
                              (fixed_v,(cq**2-aq**2)/radius**2)]:
            assert abs(np.dot(weights,numeric)*float(s)/2-float(exact))<1e-12
        recovered=(sqrt(float(s*s+4*s/d))-float(s))/2
        assert abs(recovered-float(b))<1e-12
        cases.append({"a_b_c_mm":[str(x) for x in (a,b,c)],"delta_per_mm":str(d),
                      "fixed_charge_work":float(fixed_q),"fixed_initial_voltage_work":round(float(fixed_v),10),
                      "fixed_voltage_source_supply":round(float(source_work),10),
                      "final_two_loads_at_fixed_voltage_in_q0":[str(a_after),str(c_after)],
                      "fixed_charge_connected_work_when_both_inner":float(-2*qa*qc*d)})
    return {"baseline_invariant_inverse_gaps_per_mm":[str(d1),str(d2)],
            "energy_unit":"k_e q0^2/(2 mm)","outward_displacement_mm":float(s),
            "initial_field_energy":float(initial),"examples":cases,
            "sharp_open_fixed_charge_work_interval":[str((qc**2-qa**2)*i) for i in (delta_min,delta_max)],
            "sharp_open_fixed_voltage_work_interval":[str(v_work(delta_min)),"unbounded in ideal model"],
            "sharp_connected_work_interval_for_both_inner":[str(-2*qa*qc*i) for i in (delta_min,delta_max)]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    if args.check:
        assert result==json.loads((HERE/"independent_results.json").read_text(encoding="utf-8"))
        print("3179 independent OK")
    else:
        print(json.dumps(result,indent=2))
