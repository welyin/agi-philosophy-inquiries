"""Neutral signed-phase readout and count-word minimality, separately derived."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def row(n, m):
    return np.array([n, m, math.comb(n, 2), math.comb(m, 2), n*m], dtype=int)


def determinant(rows):
    value = 0
    for order in itertools.permutations(range(len(rows))):
        sign = (-1)**sum(a > b for a, b in itertools.combinations(order, 2))
        value += sign * math.prod(int(rows[i][j]) for i,j in enumerate(order))
    return value


def interference(phase):
    # Four color registers. Two neutral singlets; fourth stays at its root.
    v = np.zeros((3, 3, 3, 3))
    for i,j in itertools.product(range(3),repeat=2):
        v[i,j,i,j] = 1/3
    swap = lambda state: state.swapaxes(0,1)
    sym, antisym = (v+swap(v))/2, (v-swap(v))/2
    np.testing.assert_allclose([np.vdot(sym,sym),np.vdot(antisym,antisym)],[2/3,1/3])
    out = np.exp(-1j*phase)*sym + antisym
    # Jointly project the original pairs for both coherent choices.
    amps = np.array([np.vdot(v,out),np.vdot(v,swap(out))])/np.sqrt(2)
    pass_prob = np.vdot(amps,amps).real
    xiy = 2*np.conj(amps[0])*amps[1]/pass_prob
    z = (abs(amps[0])**2 - abs(amps[1])**2)/pass_prob
    bloch = np.array([xiy.real,xiy.imag,z])
    np.testing.assert_allclose(bloch,[3/5,-4*np.sin(phase)/5,4*np.cos(phase)/5],atol=1e-11)
    return pass_prob,bloch


def calculate():
    words = [(1,1),(3,0),(0,3),(2,2),(4,1)]
    mat = [row(*w) for w in words]
    null = np.array([-1,1,1,-1,0])
    # Neutral returning words must and can have n-m divisible by 3: contract
    # opposite pairs by delta, then exclusively like triples by epsilon.
    short = [(n,m) for n in range(6) for m in range(6-n) if 0<n+m<=4 and (n-m)%3==0]
    assert len(short)==4 and all(row(n,m)@null==0 for n,m in short)
    for n in range(16):
        for m in range(16):
            assert 2*(row(n,m)@null)==(n-m)*(n+m-3)
    det = determinant(mat)
    assert abs(det)==81 and np.linalg.matrix_rank(np.stack(mat[:-1]))==4
    np.testing.assert_array_equal(row(4,1)+row(1,4), row(3,0)+row(0,3)+3*row(2,2)-4*row(1,1))
    np.testing.assert_array_equal(row(4,1)-row(1,4)-row(3,0)+row(0,3),[0,0,3,-3,0])
    prob, signs = interference(.5)
    _, mirror = interference(-.5)
    huge_gap = 2*np.pi*408
    _, alias1 = interference(huge_gap)
    _, alias2 = interference(np.sqrt(2)*huge_gap)
    _, zero = interference(0)
    rounded = lambda xs:[round(float(x),10) for x in xs]
    return {'round':2343,'neutral_words_to_depth_four':short,'signed_determinant':det,
        'joint_original_singlet_return':round(float(prob),10),
        'route_Bloch_at_plus_minus_half':[rounded(signs),rounded(mirror)],
        'phase_error_for_0_01_each_YZ_rad':round(math.asin(np.sqrt(2)*.01/.8),10),
        'two_clock_near_alias_gap_in_hbar_over_T':round(huge_gap,10),
        'alias_distances_from_zero_in_Bloch_plane':rounded([np.linalg.norm(alias1-zero),np.linalg.norm(alias2-zero)]),
        'single_setting_probabilities_from_actual_samples':None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    data = (json.dumps(calculate(),indent=2,allow_nan=False)+'\n').encode()
    path = HERE/'independent_results.json'
    if parser.parse_args().check:
        if data!=path.read_bytes():
            raise SystemExit('2343 independent replay mismatch')
    else:
        with path.open('xb') as file:
            file.write(data)
    print('2343 independent',hashlib.sha256(data).hexdigest()[:12])


if __name__=='__main__':
    main()
