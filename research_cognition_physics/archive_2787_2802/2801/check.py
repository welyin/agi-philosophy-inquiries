"""Measure the same expanding collisionless cargo on periodic spacelike cuts."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

def read(path):
    return path.read_text(encoding="utf8")

def load_previous():
    path = HERE.parent / "2797/check.py"
    spec = importlib.util.spec_from_file_location("cargo_cosmology", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Cell

def geometry(a, h, dh, axis, slope, bend):
    # Only this axis varies across the cut. All derivatives below use its coordinate.
    transverse = [j for j in range(3) if j != axis]
    j, k = transverse
    g = a[axis]**2 - slope**2
    W = a[axis]/math.sqrt(g)
    log_g_half_prime = (a[axis]**2*h[axis]*slope - slope*bend)/g
    second = [(slope*slope*(dh[t]+h[t]**2) + bend*h[t]
               - log_g_half_prime*slope*h[t])/g for t in transverse]
    scalar = -2*(sum(second) + slope**2*h[j]*h[k]/g)
    principal = -W*h.copy()
    principal[axis] = W*(-bend-a[axis]**2*h[axis]+2*h[axis]*slope**2)/g
    extrinsic = 2*sum(principal[t]*principal[u] for t,u in ((0,1),(0,2),(1,2)))
    dlogW = h[axis]*slope - log_g_half_prime
    divergence = sum(W*(dlogW*h[t] + dh[t]*slope)
                     + h[t]*slope*(principal[axis]-principal[t]) for t in transverse)
    return scalar, extrinsic, divergence, W

def run():
    cfg = json.loads(read(HERE / "inputs.json"))
    old = json.loads(read(HERE / cfg["previous"]))
    trial = next(row for row in json.loads(read(HERE.parent / "2797" / old["release"]))["trials"]
                 if row["trial"] == old["input_trial"])
    cell = load_previous()(old, trial, cfg["source_program_y"])
    rho0, _ = cell.material(np.zeros(3))
    state = np.r_[np.zeros(3), np.full(3, math.sqrt((cell.k*rho0+cell.lam)/3)), np.zeros(3)]
    for _ in range(cfg["rk_steps"]):
        state = cell.step(state, cfg["center_u"]/cfg["rk_steps"])
    scale = np.exp(state[:3])
    h = state[3:6]
    dh = cell.rates(state)[3:6]
    rho, pressure = cell.material(state[:3])
    axis = cfg["axis"]
    wave = 2*math.pi*cfg["waves_per_torus"]/old["torus_side_at_initial_cut"]
    rows = []
    for slope, bend in cfg["slopes_and_bends"]:
        assert abs(slope) + abs(bend)/wave < 1
        assert abs(slope)/wave + 2*abs(bend)/wave**2 < min(cfg["center_u"],old["clock_length_window"]-cfg["center_u"])
        intrinsic, extrinsic, flux, W = geometry(scale,h,dh,axis,slope,bend)
        v = slope/scale[axis]
        energy = W**2*(rho+v*v*pressure[axis])
        momentum = -W*slope*(rho+pressure[axis])
        assert abs(intrinsic+extrinsic-2*(cell.k*energy+cell.lam)) < 2e-12
        assert abs(flux-cell.k*momentum) < 2e-12
        rows.append({"slope":slope, "bend":bend, "intrinsic":intrinsic, "extrinsic":extrinsic,
                     "normal_density":energy, "momentum_covector":momentum, "momentum_geometry":flux,
                     "dustified_energy_bias": W**2*v*v*pressure[axis]})
    difference = rows[2]["intrinsic"]-rows[1]["intrinsic"]
    assert abs(difference + rows[2]["extrinsic"]-rows[1]["extrinsic"])<1e-14
    budget = cfg["assumed_error_each_constraint_scalar"]
    return {"rows":rows, "absolute_bend_pair_contrast":abs(difference),
            "relative_weight_mismatch_bound_if_each_residual_within_budget":2*budget/abs(difference)}

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    out=HERE/"results.json"
    data=run()
    if parser.parse_args().write:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    else:
        old=json.loads(read(out))
        for row, previous in zip(data["rows"],old["rows"],strict=True):
            np.testing.assert_allclose(list(row.values()),list(previous.values()),rtol=1e-9,atol=1e-12)
        for name in data.keys()-{"rows"}:
            np.testing.assert_allclose(data[name],old[name],rtol=1e-10)
    print("2801: five cuts of one event, energy and momentum constraints")
