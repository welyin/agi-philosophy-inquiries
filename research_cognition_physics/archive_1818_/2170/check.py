"""Vacuum storage, coherent feedback and thermal records on the same three guided ports."""
import argparse
import json
from math import pi
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def propagate(generator, time):
    # Matrix exponential by short Taylor steps and repeated squaring; allows degeneracies.
    shift = max(0, int(np.ceil(np.log2(max(1, np.linalg.norm(generator*time, 1))))))
    small = generator*time/(2**shift)
    answer = np.eye(3, dtype=complex)
    term = answer.copy()
    for k in range(1, 26):
        term = term @ small/k
        answer += term
    assert np.linalg.norm(term) < 1e-20
    return np.linalg.matrix_power(answer, 2**shift)


def response(phi, detuning, state, time):
    gap = np.abs(phi[:,None]-phi[None,:])
    damping = np.cos(gap)
    exchange = np.sin(gap)/2 + np.diag(detuning)
    generator = -1j*exchange - damping/2
    propagator = propagate(generator,time)
    assert np.allclose(propagator, propagate(generator,time/2) @ propagate(generator,time/2))
    after = propagator @ state
    amplitude = state.conj() @ after
    lost = 1-float(np.vdot(after,after).real)
    return lost, float(abs(1+amplitude)**2/4)


def thermal_rates(phases, state):
    lowers = []
    for bit in range(3):
        lower = np.zeros((8,8), dtype=complex)
        for basis in range(8):
            if basis & (1<<bit):
                lower[basis ^ (1<<bit),basis] = 1
        lowers.append(lower)
    lifted = np.zeros(8, dtype=complex)
    lifted[[1,2,4]]=state
    jumps = [sum(np.exp(s*1j*p)*op for p,op in zip(phases,lowers))/np.sqrt(2) for s in (-1,1)]
    return [sum(np.linalg.norm(op @ lifted)**2 for op in ends) for ends in (jumps,[j.conj().T for j in jumps])]


def run():
    vals=json.loads((HERE/"inputs.json").read_bytes())
    rows=[]
    for portions in vals["three_emitter_holdouts_in_units_of_pi"]:
        a,b=np.multiply(portions,pi)
        phases=np.array([0,a,a+b])
        sine=np.array([np.sin(b),-np.sin(a+b),np.sin(a)])
        d=sine/np.linalg.norm(sine)
        z=np.exp(1j*np.abs(phases[:,None]-phases[None,:]))
        assert abs(z[0,1]*z[1,2]-z[0,2]) < 1e-12
        assert np.linalg.norm(z.real @ d) < 1e-12
        exchange_on_d = np.sin(a)*np.sin(b)/np.linalg.norm(sine)
        assert np.allclose(z.imag @ d/2,[0,exchange_on_d,0])
        down,up=thermal_rates(phases,d)
        assert down<1e-24 and abs(up-1)<1e-12
        diag=np.zeros(3)
        loss,bell=response(phases,diag,d,1)
        c3=exchange_on_d**2/3
        probe=0.004
        short_loss,_=response(phases,diag,d,probe)
        assert abs(short_loss/probe**3/c3-1)<0.009
        correction=None
        bell_floor=None
        if abs(np.sin(a+b))>1e-10:
            correction=np.sin(a)*np.sin(b)/np.sin(a+b)
            diag[1]=correction
            kept,kept_bell=response(phases,diag,d,5)
            assert abs(kept)<1e-12 and abs(kept_bell-1)<1e-12
            bell_floor=(1-0.02*abs(d[1])/2)**2
            for deviation in (-0.02,0.02):
                _,perturbed=response(phases,diag+[0,deviation,0],d,1)
                assert perturbed >= bell_floor
        else:
            # At the forced node every diagonal acts trivially on the middle amplitude.
            for centre in (-20,0,20):
                shifted=(z.imag/2+np.diag([3,centre,-5]))@d
                assert abs(shifted[1]-exchange_on_d)<1e-12
        rows.append(dict(phases_over_pi=portions, dark_vector=np.round(d,8).tolist(),
            central_shift_over_gamma=None if correction is None else round(float(correction),8),
            cubic_vacuum_leak_coefficient=round(float(c3),8),
            vacuum_emission_after_one_lifetime=round(loss,8), partner_Bell_at_one_lifetime=round(bell,8),
            Bell_floor_at_one_lifetime_for_shift_error_0p02gamma=None if bell_floor is None else round(bell_floor,8),
            initial_upward_jump_rate_over_gamma_times_bath_mean=round(up,8)))
    return dict(pair_delay_ps=round(1000/vals["frequency_GHz_for_one_wavelength"],5),
                pair_bright_predicted_MHz=2*vals["individual_linewidth_MHz"][0],
                quarter_period_pair_2absJ_MHz=vals["individual_linewidth_MHz"][1],
                three_port_predictions=rows)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    if args.check:
        assert result == json.loads((HERE/"results.json").read_bytes())
        print("three guided ports, tuned vacuum code, forced-node escape and thermal gain verified")
    else:
        print(json.dumps(result,indent=2))
