from pathlib import Path
import argparse
import itertools
import json
import math

import numpy as np


def color_amplitudes():
    # CAR slot order is fixed at creation; a different singlet convention only
    # changes column signs. Use the actual 3^5 basis, including compensating pair.
    basis=list(itertools.product(range(3), repeat=5))
    cols=np.zeros((len(basis),4))
    for row, colors in enumerate(basis):
        for port in range(4):
            rest=[colors[k] for k in range(4) if k!=port]
            if colors[port]!=colors[4] or len(set(rest))!=3:
                continue
            parity=sum(a>b for a,b in itertools.combinations(rest,2))
            cols[row,port]=(-1)**(parity+port)/math.sqrt(18)
    return cols


def calculate():
    columns=color_amplitudes()
    np.testing.assert_allclose(columns.T@columns,4*np.eye(4)/3-np.ones((4,4))/3,atol=1e-14)
    # u,u,d,u. The d-antiu return has electric charge -1; the corresponding
    # residual uuu has charge +2. The h+ endpoint only covers the three u routes.
    selected=columns[:,[0,1,3]]
    basis,_,_=np.linalg.svd(selected,full_matrices=False)
    forward=selected.T@basis/math.sqrt(3)
    left,s,right=np.linalg.svd(forward,full_matrices=False)
    filt=left@np.diag(min(s)/s)@left.conj().T
    transfer=filt@forward
    np.testing.assert_allclose(transfer.conj().T@transfer,np.eye(3)/9,atol=1e-14)
    back=transfer.conj().T@transfer
    phi=np.eye(3).ravel()/math.sqrt(3)
    phi_returned=np.kron(back,np.eye(3))@phi
    assert np.linalg.norm(phi_returned-phi/9)<1e-13
    return dict(all_color_columns_rank=int(np.linalg.matrix_rank(columns)),
                raw_extreme_success=[float(min(s)**2),float(max(s)**2)],
                admissible_route_spectrum=sorted(np.linalg.eigvalsh(selected.T@selected).tolist()),
                forward_minimax_uniform=float(min(s)**2),
                entangled_input_joint_return=float(np.vdot(phi_returned,phi_returned).real))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    p=Path(__file__).resolve().parent/"independent_results.json"
    if args.check:
        old=json.loads(p.read_text(encoding="utf8"))
        for k in result:
            np.testing.assert_allclose(result[k],old[k],atol=1e-13,rtol=1e-13)
    else:
        p.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("2823 independent: 243 explicit color slots, charge-selected contraction and unknown-partner return")
