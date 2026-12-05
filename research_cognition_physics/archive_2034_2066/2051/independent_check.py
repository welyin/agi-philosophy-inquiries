"""Two-qutrit Bell readout, with the published two-node assignment matrix."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent

# Kurpiers et al., Nature 558, Extended Data Table 5, in gg,ge,gf,eg,ee,ef,fg,fe,ff order.
POP = np.array([.142,.343,.015,.480,0,.001,.012,.007,0])
EXCHANGE = .378 + 0j
DOUBLE = .001-.001j

# Extended Data Table 3, displayed percentages of assigned rows given true columns.
READ = np.array([
    [96.8, 3.9, 1.1, 4.9, .2, .1, 1.2, 0, 0],
    [.9, 91.9, 6, 0, 4.7, .3, 0, 1.2, .1],
    [.6, 2.5, 91.1, 0, .1, 4.6, 0, 0, 1.2],
    [1, 0, 0, 91.9, 3.7, 1.1, 4.7, .2, .1],
    [0, .9, .1, .8, 87.3, 5.7, 0, 4.5, .3],
    [0, 0, .9, .6, 2.4, 86.5, 0, .1, 4.4],
    [.8, 0, 0, 1.6, .1, 0, 92.5, 3.7, 1.1],
    [0, .7, 0, 0, 1.6, .1, .8, 87.9, 5.8],
    [0, 0, .7, 0, 0, 1.6, .6, 2.4, 87.1],
])/100


def near(x,y):
    np.testing.assert_allclose(x,y,atol=2e-12,rtol=0)


def qutrit_basis(phi):
    return np.array([[1,1,0],[np.exp(1j*phi),-np.exp(1j*phi),0],
                     [0,0,np.sqrt(2)]])/np.sqrt(2)


def categories(scores):
    return [sum(scores[[0,4]]),sum(scores[[1,3]]),sum(scores[[2,5,6,7,8]])]


def decimals(values):
    return [round(float(v),9) for v in values]


def calculate():
    near(POP.sum(),1)
    weight = sum(POP[[0,1,3,4]])
    f = (POP[1]+POP[3])/2 + EXCHANGE.real
    near(f,.7895)
    # Only the observable-relevant elements enter. Rounded displayed matrices
    # need not be exactly positive semidefinite.
    relevant = np.diag(POP.astype(complex))
    relevant[1,3], relevant[0,4] = EXCHANGE, DOUBLE
    relevant[3,1], relevant[4,0] = EXCHANGE.conjugate(), DOUBLE.conjugate()
    # Add independent arbitrary omitted entries, verify the four-setting
    # twirl eliminates their contributions to every one of the nine counts.
    probe = relevant.copy()
    for i in range(9):
        for j in range(i):
            if (i,j) not in ((3,1),(4,0)):
                probe[i,j]=.01*(i+1)+.02j*j
                probe[j,i]=probe[i,j].conjugate()
    checks = {}
    assert max(abs(READ.sum(axis=0)-1)) <= .0021
    for key,delta in (("equal_axes",0),("relative_pi_over_three",np.pi/3)):
        contrast = 2*(EXCHANGE*np.exp(-1j*delta)).real
        same_each, opposite_each = (weight+contrast)/4,(weight-contrast)/4
        leak_b,leak_a = (POP[2]+POP[5])/2, (POP[6]+POP[7])/2
        expected = np.array([same_each,opposite_each,leak_b,opposite_each,
                             same_each,leak_b,leak_a,leak_a,POP[8]])
        for rho in (relevant,probe):
            measured = np.zeros(9)
            for phase in np.arange(4)*np.pi/2:
                axes=np.kron(qutrit_basis(phase),qutrit_basis(phase+delta))
                measured += np.diag(axes.conj().T@rho@axes).real/4
            near(measured,expected)
        assigned=READ@expected
        checks[key]={"ideal_same_opposite_leak":decimals(categories(expected)),
                     "raw_same_opposite_leak_from_printed_columns":
                         decimals(categories(assigned)),
                     "raw_sum_from_printed_columns":round(float(sum(assigned)),9)}
    # Sharp joint sign couplings, both margins 1/4 (rows/columns: no flip, flip).
    multipliers = []
    for common in (0,1/16,1/4):
        joint = np.array([[.5+common,.25-common],[.25-common,common]])
        near(joint.sum(axis=1),[.75,.25])
        near(joint.sum(axis=0),[.75,.25])
        sign = np.array([1,-1])
        multipliers.append(sign@joint@sign)
    near(multipliers,[0,.25,1])
    return {"round":2051,"bell_protocol_reported_F_and_error":[.789,.001],
            "overlap_from_printed_table":round(f,9),
            "codomain_qubit_block_weight":round(weight,9),
            "contrast_bound_at_reported_central_and_lower_one_error":[.578,.576],
            "XX_YY_from_printed_table":decimals([2*(EXCHANGE+DOUBLE).real,
                                                2*(EXCHANGE-DOUBLE).real]),
            "common_twirl":checks,"joint_phase_flip_multipliers":decimals(multipliers),
            "same_axes_contrast_after_independent_quarter_flips":.189}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    blob=(json.dumps(calculate(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if path.read_bytes().replace(b"\r\n",b"\n")!=blob:
            raise SystemExit("Stored Bell predictions differ")
    else:
        path.write_bytes(blob)
    print("2051 independent verified",hashlib.sha256(blob).hexdigest()[:12])
