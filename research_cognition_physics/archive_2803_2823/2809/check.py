"""Finite charged reference, visibility and charge/energy returned to the drive."""
import math
from pathlib import Path
import json
import numpy as np

OUTPUT="results.json"


def run():
    cfg=json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf8"))
    prior=json.loads((Path(__file__).parent/cfg["thermal_history"]).read_text(encoding="utf8"))
    assert np.allclose([c["flag"] for c in prior["cases"]],cfg["thermal_pointer_occupancy"],rtol=0,atol=1e-14)
    m=cfg["reference_max_rung"]
    e=cfg["drive_epsilon"]
    theta=math.pi/3
    a=np.arange(1,m+2)
    v=np.sqrt(2/(m+2))*np.sin(math.pi*a/(m+2))
    gamma=float(v[:-1]@v[1:])
    assert abs(gamma-math.cos(math.pi/(m+2)))<1e-14
    for k in range(0,9):
        s=np.diag(np.ones(k),1)
        top=float(np.linalg.eigvalsh((s+s.T)/2)[-1])
        assert abs(top-math.cos(math.pi/(k+2)))<2e-14
    gap=[2*(1-2*p)*abs(gamma*math.sin(theta))*e/(1+e**2)
         for p in cfg["thermal_pointer_occupancy"]]
    pop=e**2/(1+e**2)
    dj=math.sin(theta/2)**2*(pop*(1-v[-1]**2)-(1-pop)*(1-v[0]**2))
    after=min(gap)-2*cfg["error_per_outcome"]
    assert after>.060 and dj<0
    return {"gamma":round(gamma,12),"two_charge_quadrature_contrasts_by_history":[round(x,12) for x in gap],
            "worst_contrast_after_calibration":round(after,12),
            "mean_reference_rung_change":round(dj,12),
            "reference_energy_change":round(dj*cfg["one_rung_energy"],12),
            "opposite_signal_energy_change":round(-dj*cfg["one_rung_energy"],12),
            "signal_rank_in_matched_leading_ports":{"SU2":3,"single_fundamental_SU_N_ge_3":1} }
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = run()
    target = Path(__file__).with_name(OUTPUT)
    if args.write:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    else:
        assert json.loads(target.read_text(encoding="utf8")) == result
    print("PASS", OUTPUT)
