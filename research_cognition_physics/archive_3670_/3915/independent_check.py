"""Independent ideal-bus, local readout, and two-Bell-pair tests."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def pt_eigen(rho):
    return np.linalg.eigvalsh(rho.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4))


def local_noise(rho, va, vb):
    # A random Z sign in each laboratory; neither label is read.
    s = np.array([[1.,va],[va,1.]])
    t = np.array([[1.,vb],[vb,1.]])
    return rho*np.kron(s,t)


def transfer_to_partners(rho):
    # Tensor slots R,A,B,S; encode |a,b> into |a,a,b,b>.
    idx = [0,3,12,15]
    full = np.zeros((16,16),complex)
    full[np.ix_(idx,idx)]=rho
    cube=full.reshape(2,2,2,2,2,2,2,2)
    average_without_records=np.einsum("rabstabu->rstu",cube).reshape(4,4)
    assert np.allclose(average_without_records,np.eye(4)/4)
    with_records=np.zeros((4,4),complex)
    for s in (1,-1):
        for t in (1,-1):
            ux = np.array([1.,s])/math.sqrt(2)
            vx = np.array([1.,t])/math.sqrt(2)
            part=np.einsum("a,b,c,d,rabktcdh->rkth",ux,vx,ux,vx,cube).reshape(4,4)
            assert abs(np.trace(part)-.25)<1e-13
            z=np.diag([1.,t,s,s*t])
            with_records += z@part@z
    assert np.allclose(with_records,rho)
    return with_records


def closed_phase(weight, a, b, phi):
    # Chronological pulses; D(g_new) multiplies D(sum g_old) on the left.
    net,area=0j,0.
    x=math.sqrt(weight)*a
    y=math.sqrt(weight)*b*np.exp(1j*phi)
    for g in (x,y,-x,-y):
        area+=(g*net.conjugate()).imag
        net+=g
    assert abs(net)<1e-13
    return area


def calculate(c):
    theta=closed_phase(c["nominal_pulse_overlap_squared"],c["area_A"],
                       c["area_B"],c["relative_angle_rad"])
    ss=abs(math.sin(theta/2))
    vec=np.array([1,1,1,np.exp(1j*theta)])/2
    pure=np.outer(vec,vec.conjugate())
    assert abs(min(pt_eigen(pure))+ss/2)<1e-13
    threshold=math.sqrt(1+ss*ss)-ss
    rows=[]
    for va,vb in c["trial_visibilities"]:
        r=local_noise(pure,va,vb)
        trans=transfer_to_partners(r)
        least=float(min(pt_eigen(trans)))
        det=((1-va**2)*(1-vb**2)-4*va*vb*ss*ss)/16
        assert (least < -1e-10) == (det < -1e-10)
        if va==vb:
            assert abs(least-((1-va*va)/4-va*ss/2))<1e-13
        rows.append({"r_A":va,"r_B":vb,"min_PT":least,"det_odd_block":det})
    erasures=[]
    for eps in c["binary_read_error_each_examples"]:
        observed=transfer_to_partners(pure)
        r=1-2*eps
        erasures.append({"local_outcome_flip_probability":eps,"partner_negativity":
                         max(0.,-float(min(pt_eigen(local_noise(observed,r,r)))))})
    direct_limit=2*(ss/2-2*c["witness_halfwidth_each_candidate"])
    exp=c["empirical_benchmark"]
    fidelity=exp["even_population"]/2+exp["element_abs"]
    F_lower=fidelity-exp["even_halfwidth"]/2-exp["element_halfwidth"]
    return {"lossless_gate_phase":theta,"ideal_negativity":ss/2,
            "strict_equal_visibility_threshold":threshold,
            "largest_equal_local_bit_error_no_other_noise":(1-threshold)/2,
            "negativity_by_local_dephasing":rows,"partner_readout_examples":erasures,
            "maximum_bypass_absolute_phase_action_rad_sufficient":direct_limit,
            "bypass_mean_abs_shift_Hz":direct_limit/(2*math.pi*c["drive_window_s"]),
            "empirical_two_Be_ion":{"F_reconstructed_from_population_parity":fidelity,
                        "negativity_lower_central":fidelity-.5,
                        "negativity_lower_one_marginal_box":F_lower-.5}}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a: verify(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for v,w in zip(a,b): verify(v,w)
    else: assert math.isclose(a,b,rel_tol=1e-11,abs_tol=5e-14)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=calculate(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8")))
    target=HERE/"independent_results.json"
    if args.check:
        verify(out,json.loads(target.read_text(encoding="utf8")))
        print("3915 independent: bus gate, local-noise PT and reference transfer OK")
    else:
        target.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
