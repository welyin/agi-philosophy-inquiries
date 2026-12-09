"""Resolve the external vector endpoint between its local partner inventory and tensor flux."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def direct(d,u,v):
    # Rows of the divergence on the orthonormal symmetric Frobenius coordinates.
    basis=[]
    for i in range(3):
        for j in range(i,3):
            b=np.zeros((3,3))
            b[i,j]=b[j,i]=1 if i==j else 1/np.sqrt(2)
            basis.append(b)
    div=np.column_stack([d@b for b in basis])
    solution=np.linalg.solve(u*np.eye(6)+v*div.conj().T@div,v*div.conj().T)
    partner=np.eye(3)-div@solution
    cost=u*solution.conj().T@solution+v*partner.conj().T@partner
    np.testing.assert_allclose(cost,v*partner,atol=1e-12)
    return cost


def run(cfg):
    core=json.loads((HERE/cfg["same_bearing_material"]).read_bytes())
    u,v=core["U_tensor_electric"],core["V_partner_density"]
    k1,k2=core["K1_single_curl"],core["K2_double_curl"]
    n=cfg["periodic_length"]
    d=np.expm1(2j*np.pi*np.fft.fftfreq(n))
    dx,dy,dz=d[:,None,None],d[None,:,None],d[None,None,:]
    q2=abs(dx)**2+abs(dy)**2+abs(dz)**2
    trans=v/(1+v*q2/(2*u))
    long=v/(1+v*q2/u)
    longitudinal_share=abs(dx)**2/np.where(q2>0,q2,1.)
    kernel=trans+(long-trans)*longitudinal_share
    for inds in [(0,0,0),(0,0,1),(1,2,3),(2,0,0),(n//2,n//2,n//2)]:
        vec=d[np.array(inds)]
        assert abs(direct(vec,u,v)[0,0]-kernel[inds]) < 1e-12
    spatial=np.fft.ifftn(kernel).real
    source=np.array(cfg["source_vector"])
    assert np.array_equal(source,[1,0,0])
    # Two opposite endpoint inventories keep the global charge zero.
    pair=[round(float(spatial[0,0,0]-spatial[tuple(r)]),12) for r in cfg["source_separations"]]
    def window(qsq,penalty):
        t=penalty*qsq/(2*u)
        return {"lattice_wave_number_squared":qsq,"transverse_static_fraction":t/(1+t),
                "partner_charge_fraction":1/(1+t),
                "mixed_phase_speed_over_long_wave":np.sqrt(1+t),
                "transverse_tensor_phase_speed_over_long_wave":np.sqrt(1+k2*qsq/k1)}
    qtest=4*np.sin(np.pi/cfg["window_test_length"])**2
    at_original=window(qtest,v)
    changed=window(qtest,cfg["additional_partner_cost_in_units_of_U"]*u)
    tolerance=cfg["linear_speed_relative_tolerance"]
    threshold=cfg["static_fraction_required"]
    assert changed["transverse_static_fraction"]>threshold
    assert changed["transverse_tensor_phase_speed_over_long_wave"]<1+tolerance
    assert changed["mixed_phase_speed_over_long_wave"]>3
    return {"opposite_endpoint_pair_energies":pair,"point_self_kernel":round(float(spatial[0,0,0]),12),
            "original_maximum_transverse_static_fraction_in_zone":window(12.,v)["transverse_static_fraction"],
            "original_material":at_original,"changed_material":changed,
            "window_feasibility_minimum_V_over_U":2*threshold/(1-threshold)*k2/k1/((1+tolerance)**2-1),
            "minimum_mixed_speed_ratio_at_requested_static_fraction":1/np.sqrt(1-threshold)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    path=HERE/"results.json"
    result=run(json.loads((HERE/"inputs.json").read_bytes()))
    if parser.parse_args().check:
        assert json.loads(path.read_bytes())==result
        print("3301 static endpoint split, mixed-mode dispersion and finite-window co-existence verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
