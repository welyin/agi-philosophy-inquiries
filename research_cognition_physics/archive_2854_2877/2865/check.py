"""Couple the finite lattice scalar covariance to the homogeneous metric constraint."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))

def case(labels, size, cfg, old_row, kappa, mass, calibration):
    ax = cfg["initial_spacing_times_mass"]
    lattice = np.array([round(l / ax) for l in size])
    volume = math.prod(size)
    momenta = [4*np.sin(math.pi*np.arange(n)/n)**2 / ax**2 for n in lattice]
    qx,qy,qz = np.meshgrid(*momenta,indexing="ij", sparse=True)
    omega = np.sqrt(1+qx+qy+qz)
    rho = float(np.sum(omega)/(2*volume))
    press = np.array([np.sum(q/omega)/(2*volume) for q in (qx,qy,qz)])
    # Difference before summing avoids cancellation of the summands' common vacuum term.
    d = math.fsum(((qx-qy)/omega).ravel())/(2*volume)
    if labels == "square":
        assert lattice[0] == lattice[1] and abs(d) < 1e-13
        d = 0.0  # Pair (jx,jy) with (jy,jx), including all self-paired modes.
    assert math.isclose(-d*volume, old_row["strain_energy_derivative_over_m"],abs_tol=1e-8)
    h = math.sqrt(kappa*rho/3)
    hp = kappa*(press + (rho - np.sum(press))/2) - 3*h*h
    assert abs(3*h*h-kappa*rho) < 1e-43
    # At isotropic expansion initially, conserved energy fixes the time derivative of the constraint.
    rho_dot = -h*(3*rho+press.sum())
    assert abs(2*h*sum(hp)-kappa*rho_dot)<1e-55

    tau = cfg["certified_final_tau"]
    cap = cfg["hubble_cap_in_mass_units"]
    a_bound = cap*tau
    # Normalized oscillator generator differs from a skew generator by at most wmax*(exp(5a_bound)-1).
    # The small positive pad covers roundoff in the algebraic bounds below.
    wmax = math.sqrt(1+12/ax**2)
    budget = tau*wmax*math.expm1(5*a_bound)*(1+1e-12)
    # Both kinetic energy and displacement quadratic forms vary only by positive multiplicative factors.
    rho_max = rho*math.exp(2*budget+8*a_bound)*(1+1e-12)
    # |p_i|<=rho by positivity or directly from the Hamiltonian.
    accel_max = 3*kappa*rho_max+3*cap**2
    assert h+tau*accel_max < cap
    # Pressure difference contains only the two positive gradient terms (no inverse volume remains).
    dp_error = math.expm1(2*budget+2*a_bound)*(press[0]+press[1])*(1+1e-12)
    # Solve the anisotropy equation by its exact integrating factor J(s)/J(t).
    kernel_err = math.expm1(3*a_bound)
    effective_dp_error = dp_error*(1+kernel_err)+abs(d)*kernel_err
    alpha_mid = kappa*d*tau*tau/2
    alpha_error = kappa*effective_dp_error*tau*tau/2 + 1e-45
    if labels == "square":
        alpha_error = 0.0  # The ODE is equivariant and the full initial data are invariant.
    s2_error = int(np.prod(lattice)) * budget
    return {"initial_energy_density_over_m4":rho, "initial_pressures_over_m4":press.tolist(),
            "initial_directional_pressure_difference_over_m4":d,"initial_H_over_m":h,
            "initial_directional_log_scale_acceleration_over_m2":kappa*d,
            "initial_R0x0x_minus_R0y0y_per_m2":-kappa*d,
            "initial_directional_tide_per_physical_metre_squared": -kappa*d*(mass*1e9/calibration["hbar_c_eV_m"])**2,
            "bootstrap_H_upper":h+tau*accel_max,"oscillator_integrated_generator_error":budget,
            "pressure_difference_error_over_m4":dp_error,"log_ax_ay_mid":alpha_mid,
            "log_ax_ay_enclosure":[alpha_mid-alpha_error,alpha_mid+alpha_error],
            "exact_directional_symmetry":labels=="square",
            "initial_region_s2":-old_row["log_full_region_purity"],
            "region_s2_drift_bound":s2_error}

def calculate():
    cfg=read("inputs.json")
    old=read(cfg["region"])
    fit=read(cfg["calibration"])
    mass=old["mass_GeV"]
    kappa=8*math.pi*(mass/fit["planck_energy_GeV"])**2
    row=next(r for r in old["prepared_lattices"] if r["a_m"]==cfg["initial_spacing_times_mass"])
    shapes=read(cfg["shapes"])["rectangles_in_inverse_higgs_mass"]
    result={name:case(name,shape+[cfg["normal_length_in_inverse_mass"]],cfg,row[name],kappa,mass,fit)
            for name,shape in shapes.items()}
    assert result["narrow"]["log_ax_ay_enclosure"][1]<0
    assert abs(result["square"]["initial_directional_pressure_difference_over_m4"])<1e-13
    dt=cfg["certified_final_tau"]*fit["hbar_eV_s"]/(1e9*mass)
    return {"dimensionless_einstein_coupling":kappa,"proper_time_seconds":dt,
            "initial_S2_per_cut_difference":row["difference_per_cut"],
            "per_cut_shape_difference_drift_upper":sum(r["region_s2_drift_bound"] for r in result.values())/2,
            "histories":result}

def match(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(match(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(match(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-10,abs_tol=1e-48)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    checked=parser.parse_args().check
    result=calculate()
    if checked:
        assert match(result,read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(result["histories"]["narrow"]["log_ax_ay_enclosure"])
