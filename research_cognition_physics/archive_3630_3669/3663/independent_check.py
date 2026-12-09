import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def compute(cfg):
    c = cfg["constants"]["c_m_s"]
    au = cfg["constants"]["AU_m"]
    gm = cfg["constants"]["GM_sun_m3_s2"]
    contrast = cfg["registered_model"]["charge_contrast"]
    factor = cfg["registered_model"]["width_multiplier_for_stress_test"]
    def outgoing(omega, radius_au):
        k2 = (omega/c)**2-1/(radius_au*au)**2
        return (c*np.sqrt(max(0.,k2))/omega)**3

    out = {}
    for name in ("J1738","J0348"):
        row = cfg[name]
        period = row["period_d"]*86400
        omega = 2*np.pi/period
        baseline_f = (omega**2/gm)*(c*row["x_light_s"])**3
        f = row["f_printed_solar"]-factor*row["f_width_solar"]
        ratio = row["ratio"]-factor*row["ratio_width"]
        cap = abs(row["Pdot_fs_s"])+factor*row["Pdot_width_fs_s"]+row["additional_positive_budget_fs_s"]
        # Work in units of solar mass times SI energy/momentum per unit mass.
        def decay(lam, sin_i):
            wd = f*(1+ratio)**2/sin_i**3
            ns = wd*ratio
            mu = wd*ns/(wd+ns)
            axis = np.cbrt(gm*(wd+ns)/omega**2)
            dipole_acc = mu*contrast*axis*omega**2
            power = gm*dipole_acc**2/(3*c**3)*outgoing(omega,lam)
            binding = gm*wd*ns/(2*axis)
            return 1e15*1.5*period*power/binding
        edge = decay(5.,1.)
        at_three = decay(5.,np.sqrt(.75))
        assert at_three >= edge
        left,right = .1,100.
        for _ in range(75):
            mid = (left+right)/2
            if decay(mid,1.)>cap:
                right = mid
            else:
                left = mid
        out[name]=dict(f_from_x=baseline_f, edge_on_loss=edge,
                       at_60_deg=at_three, boundary_AU=(left+right)/2,
                       cap=cap, other_positive_loss_allowance=cap-edge)
    assert out["J1738"]["edge_on_loss"]==0 and 444<out["J0348"]["edge_on_loss"]<445
    assert 3.89<out["J0348"]["boundary_AU"]<3.90
    assert out["J0348"]["other_positive_loss_allowance"]< -186
    return out

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    OUTPUT = "independent_results.json"
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
