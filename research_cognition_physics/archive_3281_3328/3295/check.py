"""Binding-energy matched shell swap from local spectroscopy and a static scalar action."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def i0(x):
    if abs(x) < 0.01:
        return 1 + x*x*(1/6 + x*x*(1/120+x*x/5040))
    return math.sinh(x)/x


def i0prime(x):
    if abs(x) < 0.01:
        return x*(1/3+x*x*(1/30+x*x/840))
    return (x*math.cosh(x)-math.sinh(x))/x**2


def shell_kernel(r,s,mu):
    outer, inner = max(r,s), min(r,s)
    return math.exp(-mu*outer)*i0(mu*inner)/outer


def radial_derivative(r,s,mu):
    if r == s:
        raise ValueError("Readout must not sit on a thin source sheet.")
    if r > s:
        return -math.exp(-mu*r)*(1+mu*r)*i0(mu*s)/r**2
    return math.exp(-mu*s)*mu*i0prime(mu*r)/s


def model():
    cal = CFG["local_calibration"]
    t0 = cal["gap_at_resonance_and_zero_field"]/2
    lam = math.log(cal["second_resonant_gap"]/(2*t0))/cal["controlled_tanh_field_at_second_resonance_read"]
    delta = np.array(cal["blocked_link_diagonal_differences_A_B"])/2
    full = np.array(cal["complete_ground_energy_at_zero_field_A_B"])
    reference = full + np.hypot(delta,t0)
    assert cal["onsite_reference_and_detuning_field_derivatives"] == [0.,0.]

    def cell(j,u):
        th = math.tanh(u)
        t = t0*math.exp(lam*th)
        e = math.hypot(delta[j],t)
        return reference[j]-e, -lam*(1-th*th)*t*t/e

    q0 = np.array([cell(j,0)[1] for j in range(2)])
    # Directly diagonalize each 2x2 matrix at two opposite local fields.
    for j in range(2):
        def ground(u):
            t = t0*math.exp(lam*math.tanh(u))
            return np.linalg.eigvalsh([[reference[j]+delta[j],t],[t,reference[j]-delta[j]]])[0]
        step = 0.0001
        fd = (ground(step)-ground(-step))/(2*step)
        np.testing.assert_allclose(fd,q0[j],atol=5e-9,rtol=0)
    return cell, q0, {"t0":t0,"lambda":lam,"diagonal_offsets":reference.tolist(),
            "zero_field_gaps":(2*np.hypot(delta,t0)).tolist(),
            "binding_below_lower_unmixed_level":(np.hypot(delta,t0)-delta).tolist(),
            "ground_state_scalar_slopes":q0.tolist()}


def stationary_shells(cell, labels, r, dose, alpha, mu, probe):
    # Spherical classical field with homogeneous cells in their local ground state.
    K = np.array([[shell_kernel(a,b,mu) for b in r] for a in r])
    u = np.zeros(2)
    for iteration in range(1,201):
        energy, q = np.array([cell(j,v) for j,v in zip(labels,u)]).T
        updated = -alpha*dose*(K@q)
        if np.max(np.abs(updated-u))<1e-16:
            break
        u = updated
    else:
        raise RuntimeError("Field equation did not converge")
    field_energy = -dose*(q@u)/2
    total_energy = dose*energy.sum()+field_energy
    D = np.array([[radial_derivative(a,b,mu) for b in r] for a in probe])
    return {"field_at_shells":u.tolist(), "local_charge_per_cell":q.tolist(),
            "energy_in_cells":dose*energy.sum(),"positive_field_energy":field_energy,
            "total_source_energy":total_energy, "shell_cell_energies":(dose*energy).tolist(),
            "scaled_forces":(dose*(D@q)).tolist(),"total_charge":dose*q.sum()}


def run_mu(cell,q0,mu):
    r = CFG["shell_radii"]
    probe = CFG["probe_radii_gap_near_far"]
    dose, alpha = CFG["equal_active_dose_per_shell"],CFG["scalar_strength_alpha"]
    qp = CFG["probe_charge_per_readout_unit"]
    diff = dose*(q0[0]-q0[1])
    scaled = np.array([diff*(radial_derivative(x,r[0],mu)-radial_derivative(x,r[1],mu))
                       for x in probe])
    nodes, quad = leggauss(12)
    def thick_gradient(x,layer):
        lo,hi = layer
        s = (lo+hi)/2+(hi-lo)*nodes/2
        der = np.array([radial_derivative(x,v,mu) for v in s])
        return 3*(hi-lo)/2*(quad@(s*s*der))/(hi**3-lo**3)
    inner,outer = CFG["uniform_volume_layers_optional"]
    thick = [diff*(thick_gradient(x,inner)-thick_gradient(x,outer)) for x in probe]
    setups = [stationary_shells(cell,idx,r,dose,alpha,mu,probe) for idx in ([0,1],[1,0])]
    first,second = setups
    corrected = np.array(first["scaled_forces"])-second["scaled_forces"]
    xn,xf = probe[1:]
    transfer = math.exp(-mu*(xf-xn))*(xn/xf)**2*(1+mu*xf)/(1+mu*xn)
    np.testing.assert_allclose(corrected[2], transfer*corrected[1],atol=1e-15)
    np.testing.assert_allclose(scaled[2], transfer*scaled[1],atol=1e-15)
    return {"mu":mu,"signed_inner_charge_difference_at_zero":diff,
            "leading_scaled_force_gap_near_far":scaled.tolist(), "leading_actual_force":(alpha*qp*scaled).tolist(),
            "far_from_near_transfer_if_source_has_nonzero_exterior_line":transfer,
            "uniform_volume_scaled_forces":thick,"self_consistent_states_AB_BA":setups,
            "self_consistent_scaled_force_difference":corrected.tolist(),
            "actual_force_correction_over_leading":(alpha*qp*(corrected-scaled)).tolist(),
            "feedback_total_charge_difference":first["total_charge"]-second["total_charge"],
            "neutral_reference_energy_to_add_to_AB_for_equal_complete_energy":
                second["total_source_energy"]-first["total_source_energy"]}


def clean(value):
    if isinstance(value, (float,np.floating)):
        return float(f"{value:.10g}")
    if isinstance(value,dict):
        return {key:clean(v) for key,v in value.items()}
    if isinstance(value,list):
        return [clean(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cell,q0,cal = model()
    output = clean({"material":cal,"shells":[run_mu(cell,q0,mu) for mu in CFG["inverse_ranges"]]})
    path = HERE/"results.json"
    if parser.parse_args().check:
        def compare(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:
                    compare(a[k],b[k])
            elif isinstance(a,list):
                assert len(a)==len(b)
                for x,y in zip(a,b):
                    compare(x,y)
            else:
                np.testing.assert_allclose(a,b,rtol=2e-8,atol=4e-13)
        compare(output,json.loads(path.read_text(encoding="utf-8")))
        subprocess.run([sys.executable, "-B", str(HERE/"radial_check.py"), "--check"], check=True)
        print("3295 OK")
    else:
        path.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
