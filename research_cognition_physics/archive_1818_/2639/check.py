"""Null-pump DBI: two separately prepared species and bounded arrival observables."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "inputs.json").read_text(encoding="utf-8-sig"))


def tensor_check():
    eta = np.diag([0.,0.,1.,1.])
    eta[0,1] = eta[1,0] = -1
    errors = []
    for field in [0.0,0.35,0.91,1.73]:
        f = np.zeros((4,4))
        f[0,2], f[2,0] = field, -field
        matrix = eta + f
        sym_inv = (np.linalg.inv(matrix) + np.linalg.inv(matrix).T)/2
        effective = eta - f@eta@f
        errors.append(np.max(abs(sym_inv - np.linalg.inv(effective))))
        assert np.isclose(np.linalg.det(matrix),np.linalg.det(effective))
        assert np.isclose(effective[0,0],field**2)
        grad=np.array([0.2,0.6,-0.1,0.3])
        lhs=np.linalg.det(matrix+np.outer(grad,grad))
        rhs=np.linalg.det(matrix)*(1+grad@sym_inv@grad)
        errors.append(abs(lhs-rhs))
    assert max(errors)<1e-12
    return float(max(errors))


def distribution(amplitude_omega):
    lo,hi=P["omega_band"]
    ans = np.zeros_like(amplitude_omega)
    mask=(amplitude_omega>=lo)&(amplitude_omega<=hi)
    ans[mask]=np.sqrt(2/(hi-lo))*np.sin(np.pi*(amplitude_omega[mask]-lo)/(hi-lo))
    return ans


def transfer(omega,mass,on,pump_coefficient):
    kinetic = (P["probe_transverse_k"]**2+mass**2)*P["distance_u"]
    phase = -kinetic/(2*omega) + on*pump_coefficient*omega*P["pump_integral"]/2
    return distribution(omega)*np.exp(1j*phase)


def characteristic(mass,on,pump_coefficient):
    lo,hi=P["omega_band"]
    nu=P["sample_frequency"]
    # Piecewise support overlap is exactly [lo+nu, hi].
    nodes,weights=np.polynomial.legendre.leggauss(64)
    half=(hi-lo-nu)/2
    omega=half*nodes+(hi+lo+nu)/2
    return half*np.dot(weights,transfer(omega,mass,on,pump_coefficient)*
                       np.conj(transfer(omega-nu,mass,on,pump_coefficient)))


def run():
    tensor_error=tensor_check()
    spec=[0,P["mass"]]
    result={}
    visibility=[]
    for coupling in [0,P["candidate_lambda"]]:
        stats=[[characteristic(m,on,1+(coupling if i else 0)) for on in (False,True)]
               for i,m in enumerate(spec)]
        visibility.extend(abs(s) for pair in stats for s in pair)
        r=[pair[1]*np.conj(pair[0]) for pair in stats]
        z=r[1]*np.conj(r[0])
        angle=float(np.angle(z))
        target=P["sample_frequency"]*coupling*P["pump_integral"]/2
        assert abs(angle-target)<1e-12
        result[str(coupling)]={"observed_phase":angle,"predicted_phase":target,
                               "visibility":[abs(pair[0]) for pair in stats]}
    r0=P["lower_characteristic"]
    assert min(visibility)>=r0
    nu=P["sample_frequency"]
    eps=P["omitted_fraction"]+nu*P["time_tag_error"]+P["sampling_error"]
    angular_error=float(4*np.arcsin(eps/r0))
    separation=nu*P["candidate_lambda"]*P["pump_integral"]/2
    assert 2*angular_error < separation
    false_probability=float(16*np.exp(-P["shots_per_arm"]*P["sampling_error"]**2/4))
    assert false_probability < 0.001
    return {"round":2639,"tensor_max_error":tensor_error,"species":result,"per_port_error":eps,
            "joint_angle_bound":angular_error,"separation":separation,
            "family_probability_bound":false_probability,
            "uncalibrated_species_time_offset_that_mimics_deformation":
            P["candidate_lambda"]*P["pump_integral"]/2}


def tidy(entry):
    if isinstance(entry,dict):
        return {k:tidy(v) for k,v in entry.items()}
    if isinstance(entry,list):
        return [tidy(v) for v in entry]
    if isinstance(entry,float):
        return round(entry,11)
    return entry


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=tidy(run())
    dest=HERE/"results.json"
    if args.check:
        assert json.loads(dest.read_text(encoding="utf-8-sig"))==data
    else:
        dest.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:12])


if __name__=="__main__":
    main()