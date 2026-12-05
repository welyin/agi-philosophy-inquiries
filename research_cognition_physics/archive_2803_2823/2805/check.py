"""Charged edge isometry, Gauss intertwiners, causal histories and battery receipts."""
import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def intertwiner():
    """Source fundamental index stays on left; the two new right indices form a singlet."""
    v = np.zeros((8, 2), complex)
    for a in range(2):
        for b in range(2):
            v[4*a+2*b+b,a] = 1/math.sqrt(2)
    I = np.eye(2)
    X = np.array([[0,1],[1,0]])
    Y = np.array([[0,-1j],[1j,0]])
    Z = np.diag([1,-1])
    assert np.allclose(v.conj().T@v, I)
    defects = []
    for t in (X/2,Y/2,Z/2):
        left = np.kron(t,np.eye(4))
        right = np.kron(I, np.kron(-t.conj(),I)+np.kron(I,t))
        defects.extend([np.linalg.norm(left@v-v@t),np.linalg.norm(right@v)])
    return max(defects)


def outgoing(phi, copy):
    """Evaluate a physical which-flux copy, preserving its environment until the end."""
    S = np.array([[0,1],[1,0.]])
    split = (np.eye(2)+1j*S)/math.sqrt(2)
    # Path on first edge x marker, followed by the actual second-edge transfer 1 -> 2.
    state = np.zeros((2,2), complex)
    state[0,0], state[1,int(copy)] = split[:,0]
    state[1] *= cmath.exp(-1j*phi)
    output = split.conj().T@state
    return np.sum(abs(output[1])**2)


def energy_test(local, r, arrived):
    # Each edge has a left and a right finite work register. The receiver has its own ledger.
    gap = 8*local
    qdy, qsrc, sum_paid = 0.,0.,0.
    for x, px in [(0,1-arrived),(1,arrived)]:
        for bit, pb in [(0,1-r),(1,r)]:
            y = x^bit
            receive = 26+8*(bit-y)
            assert 0<=receive<=52
            e_fields, bank_loss = 4*local*x, 4*(26-(26-x))*local
            assert abs(e_fields-bank_loss)<1e-12 and abs((receive-26)*local+gap*(y-bit))<1e-12
            qdy += px*pb*y
            qsrc += px*pb*e_fields
            sum_paid += px*pb*(bank_loss+local*(26-receive))
    return qdy, qsrc, sum_paid


def study(d):
    old = read(HERE/d["heat"])
    bank = read(HERE/d["ladder"])
    tick = bank["cell_rest_unit"]
    assert bank["initial_cell"]==26 and bank["highest_cell"]==52 and abs(tick-.4)<1e-15
    defect = intertwiner()
    assert defect < 1e-14
    gate = d["edge_length"]/d["shuttle_speed"]+d["edge_joint_processing_time"]
    read_at = d["late_choice"]+d["phase_time"]+2*gate+d["read_time"]
    assert gate < d["late_choice"] and d["early_read"] < d["late_choice"]+2*d["edge_length"]/d["c0"]
    rows={}
    for history in d["thermal_histories"]:
        r=old["cases"][history]["resulting_high_excitation"]
        results=[]
        for fraction in d["angle_fractions_pi"]:
            phi=math.pi*fraction
            q, qcopy, qflat = [float(outgoing(t, copied)) for t,copied in [(phi,False),(phi,True),(0,False)]]
            assert abs(q-math.sin(phi/2)**2)<1e-14 and abs(qcopy-.5)<1e-14 and qflat<1e-14
            y, ef, eb = energy_test(tick,r,q)
            assert abs(y-r-(1-2*r)*q)<1e-14
            assert abs(eb-ef-8*tick*(y-r))<1e-14
            results.append({"angle_over_pi":fraction, "arrived":q,"detected_high":y,
                            "two_edges_net_electric_energy":ef,"total_work_stores_net_spend":eb,
                            "copied_flag_detected_high":energy_test(tick,r,qcopy)[0],
                            "frozen_casimir_detected_high":energy_test(tick,r,qflat)[0]})
        rows[history]=results
    contrasts={key:val[3]["detected_high"]-val[2]["detected_high"] for key,val in rows.items()}
    diff=contrasts["positive_temperature_hot"]-contrasts["matched"]
    eps=d["per_thermal_output_absolute_error"]
    assert diff-4*eps>.01
    return {"round":2805, "status":"PASS", "gauss_generator_residual":float(defect), "edge_time":gate,
            "late_record_time":read_at,"earliest_light_from_choice":d["late_choice"]+2*d["edge_length"]/d["c0"],
            "ledger_tick":tick,"casimir_energy_per_occupied_edge":2*tick,
            "settings":rows,"thermal_contrasts":contrasts,"double_difference":diff,
            "readout_included_double_difference_lower":diff-4*eps}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=study(read(HERE/"inputs.json"))
    out=HERE/"results.json"
    if parser.parse_args().check:
        old=read(out)
        assert old["round"]==result["round"]
        for h,rows in result["settings"].items():
            for saved,new in zip(old["settings"][h],rows,strict=True):
                for key in new:
                    assert abs(saved[key]-new[key])<1e-12
        for key in ("double_difference","late_record_time","gauss_generator_residual","readout_included_double_difference_lower"):
            assert abs(old[key]-result[key])<1e-12
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2805 PASS", result["readout_included_double_difference_lower"])
