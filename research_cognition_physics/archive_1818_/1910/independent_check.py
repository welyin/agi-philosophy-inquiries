"""Recoil, reference clocks, and material registration of the three-source fringes."""

import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def kinetic(p, mass):
    return p*p/(math.hypot(mass,p)+mass)


def sinc(x):
    return math.sin(x)/x if x else 1.0


def interference(k, mass, middle, exposure, levels):
    number = 3
    c = np.sqrt([math.comb(number,j)/2**number for j in range(number+1)])
    energies = np.array([kinetic(j*k,mass) for j in range(number+1)])
    gaps = np.diff(energies)
    weights = 2*c[:-1]*c[1:]*np.sqrt([3,4,3])/number
    assert np.allclose(weights,[.25,.5,.25])
    bank_overlap = 1-1/levels
    phases = [cmath.exp(1j*x*middle)*sinc(x*exposure/2) for x in gaps]
    exact = bank_overlap**2 * (weights@phases)
    # Separate direct density-matrix check, exact finite time integration.
    rho = np.outer(c,c) * np.array([[bank_overlap**abs(i-j) for j in range(4)] for i in range(4)])
    o = np.diag(np.sqrt([3.,4.,3.])*bank_overlap/3,1)
    o = o+o.T
    assert max(abs(np.linalg.eigvalsh(o))) <= 1+1e-14
    differences = energies[:,None]-energies[None,:]
    rho = rho*np.exp(-1j*differences*middle)*np.sinc(differences*exposure/(2*math.pi))
    assert abs(np.trace(o@rho)-exact.real)<2e-15
    # One particle with same grating gives a single line; binomial many-body loss is absent.
    single = bank_overlap**2*abs(sinc(gaps[0]*exposure/2))
    nr_mod = math.cos(k*k*middle/(2*mass))**2
    rem = (abs(middle)+exposure/2)*81*k**4/(8*mass**3)
    duration_rem = max(gaps)**2*exposure**2/24
    assert abs(abs(exact)/bank_overlap**2 - nr_mod) <= rem+duration_rem+1e-14
    return {"recoil_energy_j":energies.tolist(), "three_transition_gaps":gaps.tolist(),
            "mean_paid_recoil_energy":float((c*c)@energies),"one_bank_mean_energy":float((levels+1)*energies[-1]/2),
            "reset_phase_three_body_contrast":abs(exact),
            "reset_phase_three_body_quadratures":[float(exact.real),float(exact.imag)],
            "free_coasting_analyser_three_body_contrast":bank_overlap**2,
            "reset_phase_single_particle_contrast":single,"instantaneous_nonrel_contrast_before_banks":nr_mod,
            "relativistic_timing_bound":rem,"finite_exposure_bound":duration_rem}


def run():
    main = json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))
    L, exposure = main["marked_length_factor"],main["pulse_duration"]
    mass, levels = 100,4096
    assert (L,exposure,main["longitudinal_labels"]) == (64,4,[1,3,5])
    old = json.loads((HERE/"../1907/inputs.json").read_text(encoding="utf-8-sig"))
    assert old["particles_per_source_beam"] == 3
    t_star = math.pi*mass/(10/L)**2
    rows = {}
    for n in (1,3,5):
        k=2*n/L
        rows[str(n)]={"k":k,"short":interference(k,mass,exposure/2,exposure,levels),
                            "delayed":interference(k,mass,t_star,exposure,levels)}
        gaps = rows[str(n)]["short"]["three_transition_gaps"]
        rows[str(n)]["time_floor_for_99_percent_discrimination_by_outer_transition_detuning_alone"] = 2*math.asin(.98)/(gaps[2]-gaps[0])
    assert rows["1"]["delayed"]["reset_phase_three_body_contrast"]>.995
    assert rows["5"]["delayed"]["reset_phase_three_body_contrast"]<.0001
    assert rows["5"]["short"]["reset_phase_three_body_contrast"]>.9995
    registers=2*sum(row["short"]["one_bank_mean_energy"] for row in rows.values())
    # Alternative fixed spatial readout: common marked translation, stored classically.
    ports = {}
    for w in (.5,.9):
        entries=[]
        for parity in (0,1):
            result=[]
            for n in (1,3,5):
                phase_sum=sum(cmath.exp(2j*math.pi*n*j/10) for j in range(parity,10,2))/5
                amplitude=w+(1-w)*phase_sum
                assert abs(amplitude.imag)<1e-14
                result.append(round(amplitude.real,10))
            entries.append(result)
        assert entries[0][:2] == entries[1][:2] and entries[0][2]!=entries[1][2]
        ports[str(w)]=entries
    return {"L":L,"grating_mass":mass,"uniform_window":exposure,"delayed_central_time":t_star,
            "finite_preparation_or_analysis_ladder_levels":levels,"rows":rows,
            "mean_energy_for_all_n_both_banks_excluding_baselines":registers,
            "unseen_origin_offsets_fixed_marker_fringe_factors":ports,
            "individual_fixed_lab_fringe_for_initial_single_grating_momentum_eigenstate":0}


def portable(value):
    if isinstance(value,float):
        return float(format(value,".11g"))
    if isinstance(value,dict):
        return {k:portable(v) for k,v in value.items()}
    if isinstance(value,list):
        return [portable(v) for v in value]
    return value


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result=portable(run())
    wire=json.dumps(result,indent=2)+"\n"
    target=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert result==json.loads(target.read_text(encoding="utf-8"))
    else:
        target.write_text(wire,encoding="utf-8")
    print("1910 independent", hashlib.sha256(wire.encode()).hexdigest()[:12])
