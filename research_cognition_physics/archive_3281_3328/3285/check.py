"""Released reaction pair, two dressed charge gates, delayed magnetic response."""
import argparse
import json
from pathlib import Path
from runpy import run_path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
OLD = run_path(str(HERE/CFG["retained_link_calculation"]))
LINK = json.loads((HERE/CFG["retained_link_input"]).read_text(encoding="utf-8"))
assert LINK == OLD["CFG"]


def calculate():
    mass = CFG["support_mass"]
    partner = CFG["reaction_partner_mass"]
    mu = mass*partner/(mass+partner)
    kick = CFG["kick_per_forward_transfer"]
    sigma = CFG["initial_relative_momentum_sigma"]
    p = CFG["one_gate_right_fraction"]
    a = 2*p*(1-p)
    size = LINK["dimer_size_L"]
    u, k, charge = LINK["electric_U"], LINK["magnetic_K"], LINK["charge_q"]
    delay = CFG["readout_delay_after_second_gate"]
    wait = CFG["pulse_separations"]
    z = str(CFG["flux_face_z"])
    times = sorted({0., delay, *wait, *(t+delay for t in wait)})
    base = OLD["history"](False, size, times)
    np.testing.assert_allclose(p,base["single_pulse_right_probability"])
    field = base["time_series"]
    _, component, h2 = OLD["momenta"](size)
    nz = h2 > 0
    omega = np.sqrt(u*k*h2)
    transverse = np.where(nz, 1-component[:,None,None]/np.where(nz,h2,1), 0)
    energy_density = u*charge**2 * transverse/(2*size**3)
    e_t = np.sum(energy_density)
    e_m = kick**2/(2*mu)
    delta = base["static_outward_work"] + base["uniform_excitation_energy"] + e_m
    forward = delta + e_t
    spread = (kick*sigma/mu)**2 + (u*charge*LINK["rms_uniform_momentum_per_axis"])**2/size**3
    np.testing.assert_allclose(forward,base["conditional_total_energy_injected"]+e_m)

    def flux(time):
        return field[str(time)]["flux_by_z"][z]["conditional_hop_flux"]

    def ports(t, phase, coherent):
        row = field[str(t)]
        g_f = complex(row["overlap_real"],row["overlap_imag"])
        recoil = np.exp(-1j*e_m*t - .5*(kick*sigma*t/mu)**2)
        g = g_f*recoil*np.exp(-1j*phase) if coherent else 0j
        pf = a*(1+g.real)
        dn = pf-p
        slope = g*(-1j*(delta+np.sum(energy_density*np.exp(-1j*omega*t))) - spread*t)
        back = -delta + np.sum(energy_density*(1-2*np.cos(omega*t)))
        control_work = p*((1-p)*forward+p*back) - a*slope.imag
        correlation = a*(kick*t/mu)*sigma**2*g.imag
        mech_work = e_m*dn+kick*correlation/mu
        if t==0.:
            np.testing.assert_allclose(control_work, forward*dn, atol=1e-14)
        change = dn*flux(delay)
        second_impulse = kick*dn
        np.testing.assert_allclose(change, second_impulse*flux(delay)/kick, atol=1e-15)
        return {"final_right_fraction": pf, "second_support_impulse": second_impulse,
                "second_partner_impulse": -second_impulse,
                "second_work_source_energy_supplied": control_work,
                "second_mechanical_energy_change": mech_work, "second_field_energy_change": control_work-mech_work,
                "delayed_face_flux_without_second_gate": p*flux(t+delay),
                "delayed_face_flux": p*flux(t+delay)+change, "delayed_face_flux_second_gate_increment": change}

    for phase in (0., np.pi):
        ports(0.,phase,True)
    rows = {}
    for t in wait:
        rows[str(t)] = {str(phi): ports(t, np.pi*phi, True) for phi in CFG["second_phase_pi_units"]}
        rows[str(t)]["path_dephased"] = ports(t,0.,False)
    return {"reduced_mass": mu, "first_support_impulse": p*kick, "first_partner_impulse": -p*kick,
            "first_work_source_energy_supplied": p*forward, "first_energy_into_reaction_pair": p*e_m,
            "first_delayed_face_flux": p*flux(delay), "one_gate_flux_per_support_impulse": flux(delay)/kick,
            "phase_reference_one_gate_recoil_frequency": e_m, "results_by_wait_and_phase_in_pi": rows}


def clean(value):
    if isinstance(value, dict):
        return {name: clean(x) for name,x in value.items()}
    return float(f"{value:.10g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = clean(calculate())
    target = HERE/"results.json"
    if args.check:
        assert data == json.loads(target.read_text(encoding="utf-8"))
        print("3285 two-gate mechanical impulse, field flux and switched work passed")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
