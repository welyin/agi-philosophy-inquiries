"""Identifiability of a shared two-nucleon axial coefficient at fixed energy."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def run():
    # Butler, Chen & Kong, Tables I and II, E=10 MeV, in 10^-42 cm^2.
    intercept = np.array([1.02, 2.48, 0.968, 1.14])  # nu NC, CC, antinu NC, CC
    slope = np.array([0.015, 0.032, 0.014, 0.016])   # per fm^3
    L = 3.9
    sigma = intercept + L*slope
    ratio = sigma[1]/sigma[0]
    def invert(y):
        return (intercept[1]-y*intercept[0])/(y*slope[0]-slope[1])
    intervals = sorted([invert(ratio*0.99), invert(ratio*1.01)])
    assert abs(invert(ratio)-L) < 1e-11
    for ell in (-1,0,L,10):
        s = intercept + ell*slope
        assert np.allclose((s-intercept)/slope,ell,rtol=0,atol=1e-12)
        assert abs(s[3]-(intercept[3]+slope[3]/slope[0]*(s[0]-intercept[0]))) < 1e-14
    # Four local occupation modes, on-site spin/charge exchange conditional on three spectators.
    # Paired blocks labelled by a neutron/proton tag have a Pauli exchange only for 111 spectators.
    extra = np.zeros((16,16))
    extra[7,15]=extra[15,7]=1
    for spectators in range(7):
        assert np.all(extra[:,[spectators,8+spectators]]==0)
    assert np.linalg.norm(extra,ord=2)==1
    return dict(channel_order=["nu_NC","nu_CC","antinu_NC","antinu_CC"],
                fixed_energy_MeV=10, L_fm3=L, cross_sections=[round(x,7) for x in sigma],
                nu_CC_over_NC=round(ratio,9), antinu_CC_over_NC=round(sigma[3]/sigma[2],9),
                derivative_log_nu_ratio_per_fm3=round(slope[1]/sigma[1]-slope[0]/sigma[0],9),
                conditional_1pct_ratio_interval_fm3=[round(x,6) for x in intervals],
                antinu_CC_from_nu_NC_slope=round(slope[3]/slope[0],9),
                opposite_charge_four_body_matrix_element=1)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    if args.check:
        assert result == json.loads((HERE/"independent_results.json").read_bytes())
        print("deuteron response directions, ratio conditioning and local spectator freedom verified")
    else:
        print(json.dumps(result,indent=2))
