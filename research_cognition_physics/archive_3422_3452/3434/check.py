"""Unitary dynamics of two stored photons and their finite, reciprocally loaded hinges."""
import argparse
import json
import math
from functools import reduce
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent
IDENTITY = np.eye(2)
PAULI_X = np.array([[0.,1.],[1.,0.]])
PAULI_Z = np.diag([1.,-1.])


def local(matrix, site):
    return reduce(np.kron,[matrix if i == site else IDENTITY for i in range(4)])


def evolve(hamiltonian, time, state):
    eigenvalues, basis = np.linalg.eigh(hamiltonian)
    return basis @ (np.exp(-1j*time*eigenvalues)*(basis.conj().T @ state))


def mean(state, operator):
    return float(np.vdot(state,operator @ state).real)


def trial(cfg, g, outer, tunneling, spring, is_main):
    ident = np.eye(16)
    x1,x2,xa,xb = [local(PAULI_X,i) for i in range(4)]
    z1,z2,za,zb = [local(PAULI_Z,i) for i in range(4)]
    n1,n2 = (ident-z1)/2, (ident-z2)/2
    b = cfg["detent_offset"]
    l0 = outer*math.sqrt(8/3)
    force_energy = g*b/(l0*l0-b*b)
    elastic = spring*b*b*(ident-za@zb)
    mech = -tunneling*(xa+xb)
    detune = -force_energy*(n1@za+n2@zb)
    idle = mech+elastic+detune
    gates = cfg["splitter"]*(x1+x2)
    pulse_time = np.pi/(4*cfg["splitter"])
    state = np.zeros(16,dtype=complex)
    state[:4] = .5
    after = evolve(idle+gates,pulse_time,state)
    latch_work = mean(state,elastic)
    pulse_work = mean(state,gates)-mean(after,gates)
    observation = []
    for periods in cfg["free_times_in_local_periods"]:
        free_time = periods*np.pi/cfg["tunneling"]
        out = evolve(idle,free_time,after)
        amp = out.reshape(4,4)
        light = amp @ amp.conj().T
        partial_transpose = light.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
        spectrum = np.linalg.eigvalsh(partial_transpose)
        energy_change = mean(out,idle)-mean(state,mech)
        assert abs(energy_change-latch_work-pulse_work)<1e-15
        row = {"free_periods":periods,"negative_transpose_eigenvalue_or_minimum":float(spectrum[0])}
        if is_main:
            # Uniform additive constants change only phases. Bound the five
            # calibrated coefficients in the centered Hamiltonian separately.
            op_budget = 2*tunneling+spring*b*b+2*force_energy
            run_budget = op_budget*(free_time+pulse_time)+2*cfg["splitter"]*pulse_time
            eps = cfg["relative_coefficient_error"]
            t_eps = cfg["relative_clock_error"]
            bound = cfg["preparation_trace_norm_error"]+2*(eps+t_eps+eps*t_eps)*run_budget
            row.update({"link_energy":mean(out,elastic),"hinge_energy":mean(out,mech),
                        "optic_energy_shift":mean(out,detune),"photons_in_active_ports":mean(out,n1+n2),
                        "light_purity":float(np.trace(light@light).real),
                        "hinge_sign_correlation":mean(out,za@zb),"witness_error_bound":bound,
                        "hinge_A_length_plus_probability":(1+mean(out,za))/2})
        observation.append(row)
    return {"effective_optic_length_coupling":force_energy,"spring_link_matrix_coupling":spring*b*b,
            "latch_work":latch_work,"beam_splitter_work":pulse_work,"observations":observation}


def compute(cfg):
    parent = json.loads((HERE/cfg["parent"]).read_bytes())
    g,a = parent["quantum_energy_times_length"],parent["outer_length"]
    main = trial(cfg,g,a,cfg["tunneling"],cfg["differential_spring"],True)
    frozen = trial(cfg,g,a,0.,cfg["differential_spring"],False)
    cut = trial(cfg,g,a,cfg["tunneling"],0.,False)
    for test in (frozen,cut):
        assert min(x["negative_transpose_eigenvalue_or_minimum"] for x in test["observations"])>-1e-12
    target = main["observations"][-1]
    assert target["negative_transpose_eigenvalue_or_minimum"]+target["witness_error_bound"]<0
    flat = a*math.sqrt(8/3)
    angles = [2*math.pi-6*math.asin(a/(2*math.sqrt(a*a-l*l/4)))
              for l in (flat-cfg["detent_offset"],flat+cfg["detent_offset"])]
    return {"sign_angles_minus_plus_radians":angles,"mobile_linked":main,"frozen_lengths":frozen,"cut_link":cut}


def near(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(near(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(near(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=1e-11)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    result = compute(cfg)
    path = HERE/"results.json"
    if parser.parse_args().check:
        assert near(result,json.loads(path.read_bytes()))
        print("3434 four-body evolution, separability controls, force and work verified.")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
