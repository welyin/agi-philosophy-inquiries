"""Joint calorimetry, recoil sidebands and old-partner readout on three material sites."""
import argparse
import json
from math import exp, factorial, pi, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
LOW_BITS = (4, 2, 1)
HIGH_BITS = (3, 5, 6)
LOW = np.array([[1/sqrt(2), 1/sqrt(6)], [-1/sqrt(2), 1/sqrt(6)], [0, -2/sqrt(6)]])
HIGH = -LOW  # Rows ordered by the site that is empty.


def oscillator_element(m, n, eta):
    # Normal-ordered displacement with generalized Laguerre recurrence.
    if min(m, n) < 0:
        return 0j
    a, r = min(m,n), abs(m-n)
    prev, curr = 0.0, 1.0
    for j in range(a):
        prev, curr = curr, ((2*j+1+r-eta**2)*curr - (j+r)*prev)/(j+1)
    return exp(-eta**2/2)*(1j*eta)**r * sqrt(factorial(a)/factorial(a+r))*curr


def raising_block(initial, final, rigid, mobile):
    block = np.zeros((len(final), len(initial)), dtype=complex)
    for j, bits in enumerate(initial):
        for site in (1, 2, 4):
            if not bits & site and bits | site in final:
                block[final.index(bits | site), j] = mobile if site == 1 else rigid
    return block


def transfer(block, angle):
    left, singular, right = np.linalg.svd(block, full_matrices=False)
    return -1j * (left * np.sin(angle * singular)) @ right


def resolved(c, r):
    p, q, eta = (c[k] for k in ("hot_bit_excited_probability", "oscillator_Gibbs_ratio", "eta"))
    angle = pi*c["pulse_area_over_pi"]
    up = down = bell = scalar = 0.0
    for n in range(c["resolved_oscillator_terms"]):
        w = (1-q)*q**n
        f = oscillator_element(n+r, n, eta)
        g = oscillator_element(n-r, n, eta)
        absorb = transfer(raising_block(LOW_BITS,HIGH_BITS,int(r == 0),f), angle) @ LOW
        emit = transfer(raising_block((0,),LOW_BITS,int(r == 0),g).conj().T, angle) @ LOW
        up += p*w*np.linalg.norm(absorb)**2/2
        down += (1-p)*w*np.linalg.norm(emit)**2/2
        bell += p*w*abs(np.trace(HIGH.T @ absorb))**2/4
        scalar += w*np.sin(angle*abs(f))**2
    if r:
        assert abs(up-p*2*scalar/3) < 2e-14
        assert abs(down-(1-p)*q**r*scalar/3) < 2e-14
        assert abs(bell/up-1/6) < 1e-12
    return {"positive": up, "negative": down, "heat_and_old_Bell": bell,
            "old_Bell_given_absorption":bell/up, "net_excitation":up-down,
            "mean_mechanical_energy_in_hbar_Omega":r*(up-down)}


def finite_trap(c, r, size, coupling):
    # Full switched contact within spin+bit number conservation; no motional
    # rotating-wave approximation. Free preparation/measurement use the bare Hamiltonian.
    q, p = c["oscillator_Gibbs_ratio"], c["hot_bit_excited_probability"]
    levels = np.arange(size)
    thermal = (1-q)*q**levels/(1-q**size)
    position = np.diag(np.sqrt(levels[1:]),1)
    vals, vec = np.linalg.eigh(position + position.T)
    wave = (vec * np.exp(1j*c["eta"]*vals)) @ vec.T
    for m in range(5):
        for n in range(5):
            assert abs(wave[m,n]-oscillator_element(m,n,c["eta"])) < 1e-11
    duration = pi*c["pulse_area_over_pi"]/coupling
    up = down = bell = off_up = osc_change = 0.0
    bare_work_by_transition = 0.0
    for bit, incoming_weight in ((0,1-p), (1,p)):
        # The initial block is always the one-excitation material with the source in bit.
        outgoing = HIGH_BITS if bit else (0,)
        pieces = ((LOW_BITS,outgoing) if bit else (outgoing,LOW_BITS))
        rigid = raising_block(*pieces, 1, 0)
        moving = raising_block(*pieces, 0, 1)
        hop = np.kron(rigid,np.eye(size)) + np.kron(moving,wave)
        if bit == 0:
            hop = hop.conj().T
        # After subtracting the incoming constant energy, the outgoing material+
        # bit change is -r for absorption, +r for emission, in hbar*Omega units.
        offset = -r if bit else r
        bare_in = np.diag(np.tile(levels,3))
        bare_out = np.diag(np.tile(levels+offset,len(outgoing)))
        ham = np.block([[bare_in,coupling*hop.conj().T],[coupling*hop,bare_out]])
        eigen, modes = np.linalg.eigh(ham)
        prop = (modes * np.exp(-1j*duration*eigen)) @ modes.conj().T
        encoded = prop[:, :3*size] @ np.kron(LOW,np.eye(size))
        for start, count, changed in ((0,3,False),(3*size,len(outgoing),True)):
            block = encoded[start:start+count*size].reshape(count,size,2,size)
            weights = incoming_weight * thermal[None,:] * np.sum(abs(block)**2, axis=(0,2))/2
            diff = levels[:,None]-levels[None,:]
            osc_change += np.sum(weights*diff)
            bare_work_by_transition += np.sum(weights*(diff+(offset if changed else 0)))
            if changed and bit == 1:
                up += weights.sum()
                off_up += weights[diff != r].sum()
                amplitudes = np.einsum("ai,amin->mn", HIGH, block)/2
                bell += np.sum(incoming_weight*thermal[None,:]*abs(amplitudes)**2)
            if changed and bit == 0:
                down += weights.sum()
    balance = osc_change-r*(up-down)
    assert abs(bare_work_by_transition-balance) < 2e-12
    return dict(positive=up, negative=down, heat_and_old_Bell=bell,
                fraction_off_resonant_given_absorption=off_up/up,
                mean_switch_work_in_hbar_Omega=balance,
                mean_mechanical_energy_in_hbar_Omega=osc_change)


def tidy(row):
    return {k: round(float(v),9) for k,v in row.items()}


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    resolved_rows = {r:resolved(cfg,r) for r in cfg["resolved_orders"]}
    for r in (1,2):
        ratio = cfg["oscillator_Gibbs_ratio"]**r
        assert abs(resolved_rows[-r]["positive"]/resolved_rows[r]["positive"]-ratio)<1e-12
        assert abs(resolved_rows[r]["negative"]/resolved_rows[-r]["negative"]-ratio)<1e-12
    full_rows = []
    for r in cfg["finite_orders"]:
        for coupling in cfg["finite_g_over_Omega"]:
            small,big = [finite_trap(cfg,r,n,coupling) for n in cfg["finite_trap_sizes"]]
            diff = max(abs(big[key]-small[key]) for key in big)
            full_rows.append(dict(order=r,g_over_Omega=coupling, larger_trap=tidy(big),
                                  largest_reported_size_difference=round(diff,9)))
    return dict(resolved={str(r):tidy(row) for r,row in resolved_rows.items()},
                unretained_Gibbs_mass=cfg["oscillator_Gibbs_ratio"]**cfg["resolved_oscillator_terms"],
                full_switched_contact=full_rows,
                sideband_best_deterministic_Bell_given_positive=round((2+sqrt(3))/4,9),
                sideband_exact_recovery_fraction_given_positive=0.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = run()
    if args.check:
        assert result == json.loads((HERE/"results.json").read_bytes())
        print("Resolved/full trap, bidirectional energy ledger and old-partner sideband checks verified")
    else:
        print(json.dumps(result,indent=2))
