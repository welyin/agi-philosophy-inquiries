"""Exact winding-rotor blocks verified in the laboratory four-spin space."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
D = 2.0  # Delta/(2 B); the independent inertia and clamp gap fix this ratio.


def four_spins():
    def swap(i,j):
        return np.swapaxes(np.eye(16).reshape(2,2,2,2,16), i,j).reshape(16,16)

    square = sum(swap(i,j) for i,j in combinations(range(4),2))
    singlet = (square-2*np.eye(16)) @ (square-6*np.eye(16))/12
    z = swap(1,2)
    x = (2*swap(0,1)+z)/math.sqrt(3)
    _, vectors = np.linalg.eigh(singlet @ ((np.eye(16)+z)/2))
    first = vectors[:,-1]
    code = np.column_stack((first, x @ first))
    old = runpy.run_path(str(HERE.parent/"../archive_2241_2267/2249"/"check.py"))
    assert np.allclose(code.T @ z @ code,old["Q"])
    assert np.allclose(code.T @ swap(0,1) @ code,old["P"])
    assert np.allclose(code @ code.T,singlet)
    y = code @ np.array([[1,1],[1j,-1j]])/math.sqrt(2)
    # Check entire Fourier/spin Hamiltonian, including leakage from the code.
    grid = np.arange(-3,4)
    shift = np.diag(np.ones(len(grid)-1), -1)
    h = np.kron(np.diag(grid**2),np.eye(16)).astype(complex)
    up = np.kron(shift,D*(z-1j*x)/2)
    h += up + up.conj().T
    for i,m in enumerate(grid[:-1]):
        cols = np.zeros((len(grid),16,2),complex)
        cols[i,:,0], cols[i+1,:,1] = y[:,0],y[:,1]
        cols = cols.reshape(-1,2)
        assert np.allclose(h @ cols, cols @ block(m+.5,0))


def block(k,flux):
    return np.array([[(k-.5-flux)**2,D],[D,(k+.5-flux)**2]])


def finite_kick(h1,h2,time):
    """d=1 to d=0 raises orbital Fourier indices; d is energy-degenerate."""
    eye = np.eye(2)
    pulse = np.block([[time*h1, math.pi/2*eye],[math.pi/2*eye,time*h2]])
    energies,u = np.linalg.eigh(pulse)
    unitary = (u*np.exp(-1j*energies)) @ u.conj().T
    return unitary[:2,:2], unitary[2:,:2]


def thermal(beta,flux,time,limit=10):
    """Initial k=m+1/2 with |k-flux|<=limit+1/2; final sectors unrestricted."""
    sectors = [m+.5 for m in range(-limit-3, limit+3) if abs(m+.5-flux)<=limit+.5]
    z = sum(sum(np.exp(-beta*np.linalg.eigvalsh(block(k,flux)))) for k in sectors)
    # |k-flux|-.5 >= limit+1/2 (half-flux) or limit+1 (zero flux)
    # for the two nearest omitted rays. Consecutive terms increase by one.
    first = min(abs(m+.5-flux)-.5 for m in range(-limit-6,limit+6) if m+.5 not in sectors)
    tail = 4*math.exp(beta*D-beta*first**2)/(1-math.exp(-beta*(2*first+1)))/z
    mean = click = exact_zero = chosen_window = 0.0
    nonzero = []
    for k in sectors:
        h1,h2 = block(k,flux),block(k+1,flux)
        e1,v1 = np.linalg.eigh(h1)
        e2,v2 = np.linalg.eigh(h2)
        if time == 0:
            stay,transfer = np.zeros((2,2)),np.eye(2)
        else:
            stay,transfer = finite_kick(h1,h2,time)
        for a,initial in enumerate(e1):
            initial_p = math.exp(-beta*initial)/z
            weights = abs(v2.conj().T @ transfer @ v1[:,a])**2
            stays = abs(v1.conj().T @ stay @ v1[:,a])**2
            assert np.isclose(sum(weights)+sum(stays),1)
            mean += initial_p*np.dot(stays,e1-initial)
            for j,w in enumerate(weights):
                prob = initial_p*w
                work = e2[j]-initial
                click += prob
                mean += prob*work
                if abs(work)<1e-10:
                    exact_zero += prob
                else:
                    nonzero.append(abs(work))
                if abs(work)<=.10:
                    chosen_window += prob
    if not time:
        assert np.isclose(mean,1)
        if flux == 0:
            e = np.linalg.eigvalsh(block(-.5,0))
            assert np.isclose(exact_zero,16/17*sum(np.exp(-beta*e))/z)
    assert min(nonzero) > .15
    assert tail < 1e-43
    return dict(donor_transferred=click,donor_and_zero_work=exact_zero,
                donor_and_abs_work_within_point_one_B=chosen_window,
                mean_work_in_B_all_initial=mean,
                smallest_nonzero_transition_in_retained_table=min(nonzero),
                log10_omitted_probability_upper=math.log10(tail))


def main():
    four_spins()
    cold = []
    for k in [-.5,.5]:
        e1,v1=np.linalg.eigh(block(k,0))
        e2,v2=np.linalg.eigh(block(k+1,0))
        for j in range(2):
            cold.append([e2[j]-e1[0],abs(v2[:,j] @ v1[:,0])**2/2])
    cold.sort()
    assert np.isclose(cold[0][1],8/17)
    assert np.isclose(sum(e*p for e,p in cold),1)
    assert np.isclose(sum(p for _,p in cold),1)
    return dict(
        declared_units="B=hbar^2/(2 I_relative), energies in B, time in hbar/B",
        clamp_gap_over_B=2*D,
        balanced_ground_doublet_impulsive_work_and_full_prob=cold,
        zero_work_cold_conditional_change_of_mechanical_momentum_in_hbar=1-1/math.sqrt(17),
        beta_B_one={
            f"flux_{flux:g}_pulse_time_{time:g}":thermal(1,flux,time)
            for flux in (0,.5) for time in (0,.1)
        },
        constant_orientation_flux_zero=dict(exact_zero_work_with_charge_transfer=0,
                nearest_work_line_absolute_in_B=1),
        energy_readout_error_each_B=.025,near_zero_work_halfwindow_B=.10,
    )


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        y=round(float(x),11)
        return y if y else 0.0
    return x


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    data=(json.dumps(clean(main()),indent=2,sort_keys=True)+"\n").encode("utf8")
    target=HERE/"independent_results.json"
    if args.check:
        if data!=target.read_bytes():
            raise SystemExit("2278 independent result mismatch")
    else:
        target.write_bytes(data)
    print("2278 independent "+sha256(data).hexdigest()[:12])
