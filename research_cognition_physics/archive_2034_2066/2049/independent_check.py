"""Measure relative controller drift using pairs of physical thermal modules."""
import argparse
import json
import math
import runpy
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def native_trial():
    old = runpy.run_path(str(HERE.parent/"../archive_1818_1854/1823/check.py"))
    spin = runpy.run_path(str(HERE.parent/"../archive_1818_1854/1823"/old["INPUTS"]["previous_boundary_code"]))
    route = old["embed_pairs"](spin)[0, 5]
    u = np.kron(old["contact"](route, math.pi/2), np.eye(2))
    live = [4*i+2*a+b for i in range(7) for a in (0, 1) for b in (0, 1)
            if (i >= 2)+a+b == 1]
    sub = u[np.ix_(live, live)]
    d = len(live)
    assert d == 9
    np.testing.assert_allclose(sub@sub.conj().T, np.eye(d), atol=1e-12)
    flip = np.eye(d*d).reshape(d, d, d, d).transpose(1, 0, 2, 3).reshape(d*d, d*d)
    eye = np.eye(d*d)
    antisym = (eye-flip)/(d*(d-1))
    sym = (eye+flip)/2
    for a, b, expected in [(sub, sub, F(0)), (sub, np.eye(d), F(7, 18))]:
        ctrl = np.kron(a, b)
        state = ctrl@antisym@ctrl.conj().T
        value = np.trace(sym@state).real
        assert abs(value-float(expected)) < 1e-12
        for axes in [(0, 2), (1, 3)]:
            np.testing.assert_allclose(np.trace(state.reshape((d,)*4), axis1=axes[0], axis2=axes[1]),
                                       np.eye(d)/d, atol=1e-12)


def run():
    native_trial()
    n, total = 6, 2
    d4 = 2*math.comb(n, total)
    d6 = 5*math.comb(n, total-1)
    d = d4+d6
    moving_pairs = 2*math.comb(n-1, total-1)
    trace_one_pulse = d-2*moving_pairs
    bad = F(d*d-trace_one_pulse**2, 2*d*(d-1))
    aim = F(1, 20)
    permissible = aim**2/(36*(d-1))
    n_shots = math.ceil(math.log(.05/3)/math.log1p(-float(permissible)))
    assert (bad, permissible) == (F(50,177), F(1,849600))
    entropy_slot = next(r for r in range(d) if max(F(0),1-F(2**r,d)) < F(1,1000))
    assert entropy_slot == 6 and 1-F(32,d) == F(7,15)
    return dict(n2_fixed_energy_dimension=9, n2_extra_pulse_wrong_symmetry="7/18",
                n6_fixed_energy_dimension=d, local_six=str(F(d6,d)),
                n6_challenge_accept=str(F(d-1,2*d)), equivalent_controllers="0",
                one_site_extra_pulse=str(bad), independent_fully_mixed=str(F(d+1,2*d)),
                single_hidden_vector_phase_flip=str(F(2,d)), four_site_target=str(aim),
                per_pair_error_budget=str(permissible), zero_click_trials_per_pair_95_family=n_shots,
                from_known_pure_public_control_distance=str(1-F(1,d)),
                rank_lower_bound_five_private_bits=str(1-F(32,d)),
                minimum_private_bits_for_rank_at_one_per_mille=entropy_slot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    out = HERE/"independent_results.json"
    result = run()
    if parser.parse_args().check:
        assert json.loads(out.read_text(encoding="utf8")) == result
    else:
        out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print("2049 relative history challenge and four-station bound verified")
