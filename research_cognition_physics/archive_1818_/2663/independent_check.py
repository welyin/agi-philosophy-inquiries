"""Static susceptibility with contact terms and with an actual source-dependent constraint."""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().with_name("independent_results.json")


def run():
    k0 = np.array([[4.,1.,0.25],[1.,3.,1.],[0.25,1.,2.]])
    k2 = np.array([[1.,-0.15,0.],[-0.15,0.6,0.34],[0.,0.34,1.3]])
    c = np.array([[1.,0.1],[0.2,1.1],[0.5,-0.7]])
    d0 = np.array([[3.,-4.],[-4.,0.5]])
    d1 = np.array([[-0.8,1.3],[1.3,-1.7]])
    assert np.linalg.norm(k0@k2-k2@k0) > 0.1
    assert min(np.linalg.eigvalsh(k0))>0 and min(np.linalg.eigvalsh(k2))>0
    x = np.array([1.,4.,9.])
    weights = np.array([5.,-8.,3.])
    assert weights@x == weights.sum() == 0
    finite_response = np.array([c.T@np.linalg.solve(k0+xi*k2,c) for xi in x])
    dressed = finite_response+d0+x[:,None,None]*d1
    test = np.tensordot(weights,dressed,axes=1)
    assert np.allclose(test, np.tensordot(weights,finite_response,axes=1))
    assert min(np.linalg.eigvalsh(test))>0
    target = np.array([[0.5,1.],[1.,0.]])
    target_difference = np.tensordot(weights, np.array([target/xi for xi in x])+d0+x[:,None,None]*d1, axes=1)
    assert np.allclose(target_difference, (10/3)*target)
    physical_choices = [(1,0),(1,-1)]
    trials = []
    for density,pressure in physical_choices:
        # Nonnegative rest/beam inventories modulated by a normalized zero-mean cosine.
        # Here amplitudes are defined relative to cosine peak; common RMS factors cancel.
        d_b = Fraction(15,8)*pressure
        d_a = Fraction(density)-Fraction(5,3)*d_b
        assert Fraction(5)-abs(d_a)>0 and Fraction(3)-abs(d_b)>0
        assert d_a+Fraction(5,3)*d_b==density and Fraction(8,15)*d_b==pressure
        s = np.array([float(density),float(pressure)])
        output = []
        for freq in [1.,2.,3.]:
            fl = np.array([1/np.sqrt(2.),np.sqrt(2.)])
            gl = np.array([0.,np.sqrt(2.)])
            f,g = fl@s,gl@s
            saddle = np.array([[freq**2,0.,0.],[0.,1.,freq],[0.,freq,0.]])
            phi,v,mult = np.linalg.solve(saddle, [f,0.,g])
            actual_energy = 0.5*(freq*phi)**2-f*phi+0.5*v*v
            # The longitudinal constraint fixes v. Test a free phi perturbation and one
            # additional transverse flux component in the same positive energy functional.
            d_phi, d_transverse = -0.37, 0.6
            off_energy = 0.5*(freq*(phi+d_phi))**2-f*(phi+d_phi)+0.5*(v*v+d_transverse**2)
            assert np.isclose(off_energy-actual_energy,(freq**2*d_phi**2+d_transverse**2)/2)
            conjugate = fl*phi+gl*mult
            assert np.allclose(conjugate,target@s/freq**2)
            assert abs(-2*actual_energy-s@target@s/freq**2) < 1.e-13
            output.append(dict(k=freq,q_phi=phi,constraint_displacement=v,
                               conjugate=conjugate.tolist(),negative_twice_energy=-2*actual_energy,
                               work_cost_from_constraint=v*v/2))
        trials.append(dict(source=[density,pressure],rest_peak=str(d_a),moving_peak=str(d_b),
                           three_scale_quadratic=s@target_difference@s,constrained_trials=output))
    # A positive full quadratic response can have an indefinite separated-port block.
    full = np.block([[2*np.eye(2),target],[target,2*np.eye(2)]])
    assert min(np.linalg.eigvalsh(full))>0 and min(np.linalg.eigvalsh(full[:2,2:]))<0
    assert np.allclose(np.linalg.inv(np.linalg.inv(full))[:2,2:],target)
    return dict(round=2663,wave_numbers=[1,2,3],x_weights=weights.tolist(),
                free_contact_canceled_eigenvalues=np.linalg.eigvalsh(test).tolist(),
                target_canceled_matrix=target_difference.tolist(), polarized_trials=trials,
                opposite_signs_certified_if_each_work_error_below=str(Fraction(5,48)),
                separated_port_full_min_eigenvalue=min(np.linalg.eigvalsh(full)),
                separated_port_block_eigenvalues=np.linalg.eigvalsh(full[:2,2:]).tolist())


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,(np.floating,float)):
        return 0. if abs(x)<1.e-13 else float(f"{x:.10g}")
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    body = clean(run())
    payload = json.dumps(body,indent=2)+"\n"
    if args.check:
        if json.loads(OUT.read_text(encoding="utf-8")) != body:
            raise SystemExit("stored results differ")
    else:
        OUT.write_text(payload,encoding="utf-8")
    print("2663 independent PASS",hashlib.sha256(payload.encode()).hexdigest()[:12])
