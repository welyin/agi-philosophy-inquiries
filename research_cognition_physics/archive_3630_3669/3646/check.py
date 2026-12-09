"""Two physical transfer ports and their translating oscillator, hbar=1."""
import json
import math
import os
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def displacement(levels, signed_u):
    """P_L exp(-i u (a+a^dagger)) P_L, using the exact oscillator matrix elements."""
    out = np.empty((levels, levels), complex)
    for lo in range(levels):
        for hi in range(lo, levels):
            laguerre = sum(math.comb(hi, lo-j) * (-signed_u**2)**j / math.factorial(j)
                           for j in range(lo+1))
            entry = (math.exp(-signed_u**2/2) * (-1j*signed_u)**(hi-lo)
                     * math.sqrt(math.factorial(lo)/math.factorial(hi)) * laguerre)
            out[lo, hi] = out[hi, lo] = entry
    return out


def displacement_tail(levels, u, m):
    if u == 0:
        return 0.0
    first_bound = (math.sqrt(math.factorial(m)/math.factorial(levels))
                   * u**(levels-m) * math.comb(levels, m)
                   * math.exp(m*u*u/(levels-m+1)))
    ratio = u * math.sqrt(levels+1)/(levels+1-m)
    assert ratio < 1
    return first_bound/math.sqrt(1-ratio**2)


def expectation(operator, states):
    return np.sum(states.conj() * (operator @ states), axis=0).real


def run(levels, k, g, p_a, p_b):
    p = INPUT
    mass, omega, d = p["oscillator_mass"], p["oscillator_frequency"], p["detuning_slope"]
    gap, marker = p["center_gap"], p["marker_gap"]
    x0 = 1/math.sqrt(2*mass*omega)
    ladder = np.diag(np.sqrt(np.arange(1, levels)), 1)
    q = x0*(ladder + ladder.T)
    momentum = .5j/x0*(ladder.T-ladder)
    h0 = np.diag(omega*(np.arange(levels)+.5))
    eye = np.eye(levels)
    phase = displacement(levels, k*x0)
    zero = np.zeros_like(eye)
    block = lambda aa, ab, ba, bb: np.block([[aa, ab], [ba, bb]])
    h = block(h0+d*q/2, g*phase, g*phase.conj().T, h0-d*q/2)
    vals, vec = np.linalg.eigh(h)
    # Three columns are |A,0>, |B,0>, and their calibrated plus superposition.
    starts = np.zeros((2*levels, 3))
    starts[0, 0] = starts[levels, 1] = 1
    starts[:, 2] = (starts[:, 0]+starts[:, 1])/math.sqrt(2)
    target = np.zeros(2*levels)
    target[1], target[levels+1] = 1/math.sqrt(2), -1/math.sqrt(2)
    coeff = vec.conj().T @ starts
    weights = np.array([p_a*(1-p_b), (1-p_a)*p_b])
    # Gauge with a real transfer: the occupied A rail now has kinetic (P-k)^2/2M.
    real_hop = block(h0-k*momentum/mass+k*k*eye/(2*mass)+d*q/2, g*eye,
                     g*eye, h0-d*q/2)
    gv, gw = np.linalg.eigh(real_hop)
    transform = block(phase.conj().T, zero, zero, eye)
    gs, gt = transform @ starts, transform @ target
    gauge_coeff = gw.conj().T @ gs
    n_a = block(eye,zero,zero,zero)
    n_b = np.eye(2*levels)-n_a
    h_a = block((gap-marker)*eye+d*q/2,zero,zero,zero)
    h_b = block(zero,zero,zero,gap*eye-d*q/2)
    h_source = block(h0,zero,zero,h0)
    contact = block(zero,g*phase,g*phase.conj().T,zero)
    p_source = block(momentum,zero,zero,momentum)
    restoring = block(mass*omega**2*q+d*eye/2,zero,zero,mass*omega**2*q-d*eye/2)
    re = vec.conj().T @ restoring @ vec
    delta = vals[:, None]-vals[None, :]
    column_max = np.abs(vec) @ np.abs(coeff)
    tail = np.array([displacement_tail(levels, abs(k*x0), m) for m in range(levels)])
    tail_A = tail @ column_max[:levels]
    tail_B = tail @ column_max[levels:]
    residual = (abs(g)*np.hypot(tail_A,tail_B)
                +abs(d)*x0*math.sqrt(levels)/2*np.hypot(column_max[levels-1],column_max[-1]))
    rate = x0*math.hypot(d/2,g*k)
    rows = []
    for t in p["hold_times"]:
        states = vec @ (np.exp(-1j*vals*t)[:,None]*coeff)
        gauge_states = gw @ (np.exp(-1j*gv*t)[:,None]*gauge_coeff)
        def change(op):
            return float(weights @ (expectation(op, states)-expectation(op, starts))[:2])
        a_gain = change(n_a)
        impulse = change(p_source)
        primitive = t*np.exp(.5j*t*delta)*np.sinc(t*delta/(2*np.pi))
        integral = float(weights @ np.sum(coeff.conj()*((re*primitive) @ coeff),axis=0).real[:2])
        side = float(abs(target @ states[:,2])**2)
        dressed_gauge_side = float(abs(gt.conj() @ gauge_states[:,2])**2)
        source_gain, a_energy, b_energy = change(h_source), change(h_a), change(h_b)
        switch = -float(weights @ expectation(contact, states)[:2])
        marker_energy = marker*a_gain
        one_phonon = float(weights @ (abs(states[1,:2])**2+abs(states[levels+1,:2])**2))
        assert abs(side-dressed_gauge_side)<2e-11
        assert abs(a_gain-change(-n_b))<2e-12
        assert abs(impulse+integral+k*a_gain)<2e-10
        assert abs(source_gain+a_energy+b_energy+marker_energy-switch)<3e-12
        assert max(residual)*t < 1e-7
        rows.append(dict(time=t, prepared_upper_to_lower_one=side,
                         leading_two_state_prediction=math.sin(rate*t)**2,
                         thermal_exactly_one_phonon=one_phonon,
                         thermal_A_number_gain=a_gain, thermal_source_momentum=impulse,
                         integrated_trap_and_detuning=integral, corrected_impulse=impulse+integral,
                         energy_A_without_marker=a_energy, energy_C=marker_energy, energy_B=b_energy,
                         energy_oscillator=source_gain, work_on_disconnect=switch,
                         max_state_truncation_bound=float(t*max(residual))))
    return rows


def compute():
    p = INPUT
    g = math.pi/(2*p["exchange_first_population_max_time"])
    a, b = [1/(1+math.exp(p["center_gap"]/p[key])) for key in
            ("temperature_A_and_marker_joint","temperature_B")]
    cases = []
    for k in p["signed_flux_slope"]:
        coarse, fine = [run(l,k,g,a,b) for l in p["fock_levels"]]
        mismatch = max(abs(x[name]-y[name]) for x,y in zip(coarse,fine)
                       for name in x if name!="max_state_truncation_bound")
        assert mismatch<1e-10
        cases.append(dict(flux_phase_slope=k,force_matrix_squared=(p["detuning_slope"]/2)**2+(k*g)**2,
                          holds=fine, coarser_max_state_bound=max(x["max_state_truncation_bound"] for x in coarse)))
    assert cases[1]["holds"][-1]["prepared_upper_to_lower_one"]>cases[0]["holds"][-1]["prepared_upper_to_lower_one"]+.3
    return dict(g_from_first_max=g, thermal_A_joint_excited=a, thermal_B_excited=b,
                heat_out_B_at_clamped_first_max=p["center_gap"]*(b-a), cases=cases)


def close(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return isinstance(b,list) and len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=2e-11,rel_tol=2e-10)


if __name__ == "__main__":
    result = compute()
    path = HERE/"results.json"
    if "--check" in sys.argv:
        if not close(result,json.loads(path.read_text(encoding="utf-8"))):
            raise SystemExit("3646 numerical mismatch")
        print("3646 verified")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
