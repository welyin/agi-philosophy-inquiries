"""Local swap signs compare an actual distributed qutrit template without aligned axes."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I=np.eye(3)
IDENT=np.eye(81)
PHI=I.reshape(9)/np.sqrt(3)


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2e-12)


def pair(transport):
    ket=np.kron(I,transport) @ PHI
    return np.outer(ket,ket.conj())


def signs():
    # Tensor order: target left, target right, template left, template right.
    axes=IDENT.reshape(3,3,3,3,81)
    sl=axes.swapaxes(0,2).reshape(81,81)
    sr=axes.swapaxes(1,3).reshape(81,81)
    return [(IDENT+a*sl)@(IDENT+b*sr)/4 for a,b in itertools.product((1,-1),repeat=2)]


def run():
    phase=np.exp(2j*np.pi/3)
    axes={"aligned":I,"central":phase*I,"blind":np.diag([1,-1,-1]),
          "cyclic":np.roll(I,1,axis=0)}
    ps=signs()
    ranks=[int(round(np.trace(x))) for x in ps]
    assert ranks==[36,18,18,9]
    out={}
    sig=pair(I)
    test_states=[sig,(np.eye(9)-sig)/8]
    for name,axis in axes.items():
        template=pair(axis)
        f=abs(np.trace(axis))**2/9
        tables=[]
        for expected_overlap,rho in zip((f,(1-f)/8),test_states):
            full=np.kron(rho,template)
            measured=np.array([np.einsum("ij,ji->",p,full).real for p in ps])
            close(measured,[(1+(a+b)/3+a*b*expected_overlap)/4
                            for a,b in itertools.product((1,-1),repeat=2)])
            tables.append(measured)
        delta=tables[0]-tables[1]
        distance=np.abs(delta).sum()/2
        close(distance,abs(9*f-1)/16)
        # The independently twirled chambers are orthogonal, with no multiplicity.
        invariant_difference=sum(w*p/d for w,p,d in zip(delta,ps,ranks))
        close(np.abs(np.linalg.eigvalsh(invariant_difference)).sum()/2,distance)
        out[name]={"singlet_sign_table": [str(Fraction(float(x)).limit_denominator()) for x in tables[0]],
                   "octet_sign_table": [str(Fraction(float(x)).limit_denominator()) for x in tables[1]],
                   "optimal_equal_prior_error":str(Fraction(float((1-distance)/2)).limit_denominator())}
    # All unbiased orientations at the two trials independently erase the link.
    mixed=np.eye(9)/9
    for rho in test_states:
        close([np.einsum("ij,ji->",p,np.kron(rho,mixed)).real for p in ps],[4/9,2/9,2/9,1/9])
    return {"local_swap_sector_dimensions":ranks,"target_and_template":out,
            "ready_two_roots_selected_one_positive_each":str(Fraction(3,8)**2),
            "accepted_pair_differs_probability_singlet_octet_aligned":["0","1/2"],
            "symmetric_calibration_identity":"q_octet=1/2-q_singlet/8"}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    payload=(json.dumps(run(),indent=2)+"\n").encode()
    out=HERE/"independent_results.json"
    if parser.parse_args().check:
        if out.read_bytes().replace(b"\r\n",b"\n")!=payload:
            raise SystemExit("stored results differ")
    else:
        out.write_bytes(payload)
    print("2057 independent physical template verified",hashlib.sha256(payload).hexdigest()[:12])
