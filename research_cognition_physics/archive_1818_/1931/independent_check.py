"""Three physical fringe measurements with one finite source bank and one line."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
A, B = 0, 1
LEVELS = 3


def close(first, second):
    np.testing.assert_allclose(first, second, atol=2e-12, rtol=0)


def source(a, b):
    """Input bank, initially occupied parent. Both allowed columns are on shell."""
    columns = np.zeros((2, LEVELS, 2, 2),complex)
    for initial in range(2):
        columns[A,initial+1,:,initial] = 2*a[initial]/np.sqrt(5)
        columns[B,initial,:,initial] = -b[initial]/np.sqrt(5)
    energy = np.array([4,6])[:,None]+2*np.arange(LEVELS)[None,:]
    close(columns*(energy[:,:,None,None]-np.array([6,8])[None,None,None,:]), 0)
    flat = columns.reshape(-1,2)
    close(flat.conj().T@flat,np.eye(2))
    return columns


def both_orders(columns):
    first = columns[:,:2,:,0]
    two = np.einsum("bkfn,ane->abkef",columns,first)
    orders = np.stack([two[A,B],two[B,A]]).reshape(2,-1)
    raw = orders@orders.conj().T
    close(np.trace(raw),8/25)
    return 2*raw[0,1]/np.trace(raw)


def fringes(arms, effect):
    """arms[species,all unobserved degrees]; counts retain all raw trials."""
    read = []
    for angle in (0,np.pi/2,np.pi,3*np.pi/2):
        shifted = arms.copy()
        shifted[A] *= np.exp(1j*angle)
        rho = shifted@shifted.conj().T
        read.append(float(np.trace(effect@rho).real))
    norm = 8*np.sqrt(effect[0,0].real*effect[1,1].real)/5
    mass = np.sum(np.abs(arms)**2)
    contrast = ((read[2]-read[0])+1j*(read[1]-read[3]))/(mass*norm)
    return contrast, read


def prepare_cross(columns, latch=False):
    # Exactly one energy quantum is shared by the original bank and the full cell.
    seed = np.zeros((2,2))
    seed[0,1] = seed[1,0] = 1/np.sqrt(2)
    tensor = np.zeros((2,LEVELS,2,2,2),complex)  # species, bank, cell, env, old label
    for n in range(2):
        label = n if latch else 0
        tensor[:,:,:,:,label] += np.einsum("bke,r->bkre",columns[:,:,:,n],seed[n])
    # The first nondestructive flag asks only whether the original bank is now at 1.
    tensor[:,[0,2]] = 0
    close(np.sum(np.abs(tensor)**2), 0.5)
    # An actual lower-two-level exchange with the cell; upper bank level is idle.
    final = tensor.copy()
    final[:,:2] = tensor[:,:2].swapaxes(1,2)
    old_energy = 2*(np.arange(LEVELS)[:,None]+np.arange(2)[None,:])
    for i,j in ((1,0),(0,1),(0,0),(1,1)):
        assert old_energy[i,j]==old_energy[j,i]
    close(final[:,:,0],0)
    close(np.sum(np.abs(final[A,1,1])**2),.4)
    close(np.sum(np.abs(final[B,0,1])**2),.1)
    return np.stack([final[A,1,1],final[B,0,1]]).reshape(2,-1)


def r(value):
    return round(float(value),12)


def parts(z):
    return [r(z.real),r(z.imag)]


def execute():
    a = np.array([[1,0],[0,1]],complex)
    b = np.array([[.8*np.exp(-1j*np.pi/6),.6],
                  [.75*np.exp(1j*np.pi/4),np.sqrt(1-.75**2)]])
    columns = source(a,b)
    bare = np.vstack([columns[A,1,:,0],columns[B,0,:,0]])
    d = .7*np.exp(-.2j)
    lambdas = [.36,.49]
    edge = d*np.sqrt(np.prod(lambdas))
    effect = np.array([[lambdas[0],edge.conjugate()],[edge,lambdas[1]]])
    assert min(np.linalg.eigvalsh(effect))>=0 and max(np.linalg.eigvalsh(effect))<=1
    s, h = np.vdot(b[0],a[0]), np.vdot(a[0],b[1])
    order = both_orders(columns)
    fixed, fixed_raw = fringes(bare,effect)
    cross, cross_raw = fringes(prepare_cross(columns),effect)
    close([fixed,cross,order],[d*s,d*h.conjugate(),s*h])
    ratio = fixed*cross.conjugate()/order
    close(ratio,abs(d)**2)
    estimate = np.sqrt(ratio.real)
    physical = np.array([estimate, abs(fixed)/estimate, abs(cross)/estimate])
    close(physical, [.7,.8,.75])
    blind, blind_raw = fringes(prepare_cross(columns,latch=True),effect)
    close(blind,0)
    close(blind_raw,[.193]*4)
    half_range = .5*(4/5)*np.sqrt(np.prod(lambdas))*abs(cross)
    baseline = .5*(4*lambdas[0]+lambdas[1])/5
    return {
        "fixed_fringe_real_imag":parts(fixed),
        "conditional_double_order_real_imag":parts(order),
        "third_fringe_real_imag":parts(cross),
        "raw_spectral_counts_fixed_four_phases":[r(x) for x in fixed_raw],
        "raw_spectral_counts_cross_four_phases":[r(x) for x in cross_raw],
        "raw_extrema_cross_continuous_phase":[r(baseline-half_range),r(baseline+half_range)],
        "self_calibrated_line_same_level_cross_level_moduli":[r(x) for x in physical],
        "retained_battery_flag_rate":0.5,
        "block_latch_cross_probabilities_same_fixed_level_and_old_order":[r(x) for x in blind_raw],
        "all_three_fringe_errors_001_closure_distance_budget":r(.01*3+.01**2)
    }


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data=execute()
    path=HERE/"independent_results.json"
    wire=json.dumps(data,indent=2)+"\n"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8"))==data
    else:
        path.write_text(wire,encoding="utf8")
    print("1931 independent",hashlib.sha256(wire.encode()).hexdigest()[:12])
