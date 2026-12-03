"""Joint material and optical records of two local payment sites with identical one-site laws."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
ONE = [1, 2]
B_HIGH = np.diag([0., 1., 0., 1.])


def read(name):
    return json.loads((HERE / name).read_bytes())


def api(name):
    return runpy.run_path(str(HERE / name))


def close(a, b):
    np.testing.assert_allclose(a, b, atol=4e-11, rtol=0)


def tidy(value):
    if isinstance(value, dict):
        return {key: tidy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [tidy(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 13) or 0.
    return value


def source_rows(cfg):
    earlier = api(cfg["thermal_gate"])
    material = earlier["birth"](read(cfg["thermal_inputs"]))
    total = sum(material)
    sector = total[np.ix_(ONE, ONE)]
    angle = .5*math.atan2(2*sector[0, 1].real, (sector[0, 0]-sector[1, 1]).real)
    align = earlier["physical_rotator"]()(angle)
    close((align@total@align.conj().T)[1, 2], 0)
    rows = {}
    for name, eta in [("zero", 0.), ("quarter", math.pi/2), ("half", math.pi)]:
        # An ordinary local phase dwell on A. In N=1 it distinguishes |10> from |01>.
        phase = np.diag([1., 1., np.exp(1j*eta), np.exp(1j*eta)])
        unitary = align.conj().T @ phase @ align
        after = [unitary @ block @ unitary.conj().T for block in material]
        close(sum(after), total)
        conditional = np.array([np.trace(B_HIGH @ block).real for block in after])
        plain = np.array([np.trace(B_HIGH @ block).real for block in material])
        delta = float(Fraction(45, 1736))*math.sin(eta/2)**2
        close(conditional-plain, [-delta, delta])
        joint = np.zeros((2, 2, 2))
        local_law = np.zeros((2, 2, 2, 2))
        # Parity, side, local seed, local output. The entire local classical law agrees.
        for s, t, y in np.ndindex(2, 2, 2):
            before_or_after = after[y] if t else material[y]
            b1 = np.trace(B_HIGH@before_or_after).real
            b0 = np.trace(before_or_after).real-b1
            for b, prob in enumerate([b0, b1]):
                parity, r = s^t, s^y
                joint[parity, r, b] += prob/2
                local_law[parity, 0, s, r] += prob/2
                local_law[parity, 1, t, b] += prob/2
        close(local_law[0], local_law[1])
        close(joint.sum(axis=1), [[71/112, 41/112]]*2)
        close(joint.sum(axis=2), [[.5, .5]]*2)
        close(joint[1] - joint[0], delta*np.array([[1., -1.], [-1., 1.]]))
        center = (np.arange(2)-.5)[:, None]*(np.arange(2)-41/112)[None, :]
        cov = (joint*center).sum(axis=(1, 2))
        rows[name] = {"phase": eta, "joint_parity_R_B": joint, "covariance_by_parity": cov,
                      "one_pair_excess": delta, "joint_Y1_B1_after_rotation": conditional[1]}
    return rows


def observed(cfg, delta):
    optics = api(cfg["optics"])
    m, eps, x, d, g, aperture, _ = optics["inputs"]()
    previous = read(cfg["receiver_inputs"])
    geom = api(cfg["receiver_geometry"])
    clock = read(cfg["clock_and_windows"])
    signatures, triggers = [], []
    for te in (0, 1):
        sig = optics["branch"](m, eps, x, d, Fraction(te), g, aperture)
        flash = geom["one_history"](clock, float(m), previous["central_mass_at_both_low"],
                                    float(2*eps), 0, 1, 1, te)
        store = geom["one_history"](clock, float(m), previous["central_mass_at_both_low"],
                                    float(2*eps), 0, 1, 0, te)
        boosts = {win: geom["compare"](flash, store, limits, clock, 0)[1]
                  for win, limits in clock["windows"].items()}
        close(boosts["all"], 0.)
        close(16*math.pi*float(g)*boosts["late"]/clock["boost_normalization"],
              sig["four_area_signal"])
        signatures.append(sig["four_area_signal"])
        triggers.append(boosts)
    optical_tests = [delta*signatures[0]*v for v in signatures]
    close(optical_tests[1]/optical_tests[0], .9)
    return {"boost_templates_t0_t1": triggers, "four_screen_templates_t0_t1": signatures,
            "both_area_contrasts_t0t0_and_t0t1": optical_tests,
            "boost_cross_contrast_late_t0t1": delta*triggers[0]["late"]*triggers[1]["late"],
            "mixed_late_boost_t0_area_t1": delta*triggers[0]["late"]*signatures[1]}


def calculate(cfg):
    cases = source_rows(cfg)
    delta = cases["half"]["one_pair_excess"]
    e = cfg["normalized_residual_bound_per_screen_statistic"]
    bound = 2*((.5+71/112)*e+e*e)
    assert bound < delta
    n = math.ceil(8*math.log(4/cfg["family_error_probability"])/delta**2)
    return tidy({"source": cases, "geometry": observed(cfg, delta),
                 "absolute_joint_contrast_error_bound_normalized": bound,
                 "min_remaining_normalized_contrast": delta-bound,
                 "independent_accepted_trials_per_parity_for_material_coincidences": n,
                 "material_coincidence_halfwidth_per_parity": delta/4})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = calculate(read("inputs.json"))
    body = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()
    if parser.parse_args().check:
        if read("results.json") != data:
            raise SystemExit("stored results mismatch")
    else:
        (HERE/"results.json").write_bytes(body)
    print("1983 verified", sha256(body).hexdigest()[:12])
