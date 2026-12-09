"""Independent two-node capacitance-matrix and voltage-clamped gate check."""
import argparse
import json
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent


def evaluate(a):
    e = a["e_C"]
    cg = a["sensor_to_feedback_fF"]
    branches = []
    for r in a["assumed_total_reservoir_fF"]:
        mutual = r*a["sensor_mutual_fraction"]
        s = a["open_sensor_effective_fF"] + mutual**2/r
        assert r-mutual-a["geometric_DL_fF"] > 0 and s-mutual-cg > 0
        mat = np.array([[r,-mutual],[-mutual,s]])*1e-15
        assert np.linalg.eigvalsh(mat)[0] > 0
        green = np.linalg.inv(mat)
        assert np.isclose(1e15/green[1,1], a["open_sensor_effective_fF"])
        readings = []
        for n in a["held_counts"]:
            charge = n*e
            u = -a["sensor_mutual_fraction"]*charge/(cg*1e-15)
            voltage = green @ np.array([charge,cg*1e-15*u])
            assert abs(voltage[1]) < 1e-15
            # At frozen gate voltage the n-independent second-difference offset cancels.
            offset = e*green[0,0]/2
            def g(q):
                z = np.array([q, cg*1e-15*u])
                return .5*z@green@z
            mu = (g(charge+e)-g(charge))/e
            assert abs(mu-offset-voltage[0]) < 1e-14
            readings.append({
                "delivered_n":n, "feedback_mV":round(u*1e3,10),
                "sensor_potential_uV":round(voltage[1]*1e6,10),
                "island_mV":round(voltage[0]*1e3,10),
                "addition_threshold_difference_vs_n0_mV":round((mu-offset)*1e3,10),
                "island_port_work_meV":round(.5*charge*voltage[0]/e*1e3,10),
                "ideal_gate_port_work_meV":round(.5*cg*1e-15*u*u/e*1e3,10),
            })
        branches.append({"island_fF":r,"mutual_fF":mutual,"sensor_fF":s,
                         "fixed_gate_addition_offset_uV":round(e*green[0,0]*.5e6,10),
                         "readings":readings})
    b, c = (k["readings"][1] for k in branches)
    gap = b["addition_threshold_difference_vs_n0_mV"]-c["addition_threshold_difference_vs_n0_mV"]
    assert b["feedback_mV"] == c["feedback_mV"]
    assert gap>2*a["held_spectroscopy_per_candidate_halfwidth_mV"]
    return {"candidates":branches,"n22_threshold_separation_mV":round(gap,10),
            "n22_necessary_strict_per_candidate_halfwidth_for_disjoint_bands_mV":round(gap/2,10),
            "independent_threshold_measured":False}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=evaluate(json.loads((D/"independent_inputs.json").read_text(encoding="utf-8")))
    path=D/"independent_results.json"
    if args.check:
        assert result==json.loads(path.read_text(encoding="utf-8"))
        print("positive capacitance realizations, gate control, charging work and held threshold checked")
    else:
        if path.exists():raise FileExistsError(path)
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
