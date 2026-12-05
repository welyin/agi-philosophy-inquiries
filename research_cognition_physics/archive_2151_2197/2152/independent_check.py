"""Two real transverse pair shells, independent-beam bound and a translated arm."""
import argparse
import hashlib
import json
from math import pi, sqrt
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
MASS=1/1.00811342523
K,Q=.11,1.


def rounded(x):
    return round(float(x),10) or 0.


def port_model(dx,dy):
    # Coordinates |X+,X->, |X+,Z->, |Z+,X->, |Z+,Z-> for each total sign.
    bell=np.array([1.,0,0,1.])/sqrt(2)
    accept=np.zeros((2,8),dtype=complex)
    emit=np.zeros((8,2),dtype=complex)
    translate=np.zeros(8,dtype=complex)
    for index,s in enumerate((1,-1)):
        sl=slice(4*index,4*index+4)
        accept[index,sl]=bell
        emit[sl,index]=bell
        translate[sl]=np.exp(1j*(s*Q*dy+K*dx*np.array([1,1,0,0])))
    out=accept@(translate[:,None]*emit)
    factor=(1+np.exp(1j*K*dx))/2
    expected=factor*np.diag(np.exp(1j*np.array([1,-1])*Q*dy))
    assert np.max(abs(out-expected))<1e-13
    accepted=np.trace(out.conj().T@out).real/2
    joint=abs(np.trace(out)/2)**2
    incoherent_terms=(abs(accept[0,:4])**2)*(abs(emit[:4,0])**2)
    return {"returned_heavy_over_r_bright":rounded(accepted),
            "returned_and_old_Bell_over_r_bright":rounded(joint),
            "Bell_given_return":rounded(joint/accepted) if accepted>1e-12 else None,
            "matched_classical_return_over_r_bright":rounded(sum(incoherent_terms))}


def compute():
    # Populate the two transverse shells using the registered materials and a second long axis.
    heavy=sqrt(MASS*MASS+3)
    pair=lambda n:2*sqrt(MASS*MASS+Q*Q+n*K*K)
    dk, dq=.0001,.002
    ex,ey=.02,.01
    dx0=pi/(3*K)
    dy0=pi/(2*Q)
    eps_x=dk*dx0+(K+dk)*ex
    eps_y0=(Q+dq)*ey
    eps_yd=dq*dy0+(Q+dq)*ey
    eps0,epsd=eps_x+eps_y0,eps_x+eps_yd
    # In a normalized bright basis the inverse row has matrix diag(1,1)/sqrt(2).
    mat=np.eye(2)/sqrt(2)
    assert abs(np.linalg.norm(mat,ord=2)**2-.5)<1e-14
    rng=np.random.default_rng(2152)
    for _ in range(300):
        a,b=[rng.normal(size=2)+1j*rng.normal(size=2) for _ in range(2)]
        a,b=a/np.linalg.norm(a),b/np.linalg.norm(b)
        assert abs(np.vdot(mat,np.outer(a,b)))**2<=.5+1e-13
    return {"same_material_modified_box":{"m":rounded(MASS),"x_z_momentum":K,"q_y":Q,
              "energy_parent_at_2q":rounded(sqrt(heavy*heavy+4*Q*Q)),
              "pair_energies_transverse_n2_0_1_2":list(map(rounded,[pair(0),pair(1),pair(2)])),
              "lowest_y_unbalanced_pair_energy":rounded(MASS+sqrt(MASS*MASS+4*Q*Q))},
            "reverse_entanglement_bound":{"bright_one":1,"any_separable_max":.5,
              "classically_matched_even_mixture":.5,"independent_mixed_each_arm":.25},
            "placements":{"dx_holdout":rounded(dx0),"dy_sign_phase_holdout":rounded(dy0),
              "zero_zero":port_model(0,0),"dx_zero_longitudinal":port_model(dx0,0),
              "dx_quarter_longitudinal":port_model(dx0,dy0),
              "transverse_half_cycle":port_model(pi/K,0)},
            "finite_packet_prospective":{"half_spread_kx":dk,"half_spread_ky":dq,
              "placement_error_x":ex,"placement_error_y":ey,
              "state_norm_budget_at_dy_zero":rounded(eps0),
              "state_norm_budget_at_quarter_longitudinal":rounded(epsd),
              "bright_r_min_for_strict_separable_separation_ignoring_other_errors":
                    rounded((eps0/(sqrt(.75)-sqrt(.5)))**2),
              "returned_and_old_Bell_absolute_upper_at_quarter":rounded(epsd**2)}}


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    opt=arg.parse_args()
    data=json.dumps(compute(),ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    path=HERE/"independent_results.json"
    if opt.check:
        if path.read_text(encoding="utf-8")!=data:
            raise SystemExit("independent results differ")
    else:
        path.write_text(data,encoding="utf-8",newline="\n")
    print(hashlib.sha256(data.encode()).hexdigest()[:12])
