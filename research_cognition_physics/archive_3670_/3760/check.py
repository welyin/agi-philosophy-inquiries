"""Two neutral dipoles in the same constrained periodic circuit."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8-sig"))


class Clamp:
    def __init__(self, apparatus, x, defect):
        self.n = n = apparatus["L"]
        z = apparatus["z0"]
        self.hf_MHz = apparatus["f0_Hz"] * 1e-6
        self.hf_over_length_aN = apparatus["h_J_s"]*apparatus["f0_Hz"]/apparatus["ell_m"]*1e18
        self.K = K = np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,0.]])
        self.A = z*np.eye(3)+x*K+x*x*(K@K)/(2*z)
        self.derivative = K + x*(K@K)/z
        self.defect = defect*z
        inv = np.linalg.inv(self.A)
        k = np.stack(np.meshgrid(*([2*np.pi*np.arange(n)/n]*3),indexing="ij"),axis=-1)
        div = 1-np.exp(-1j*k)
        left = div.conj() @ inv
        den = np.einsum("...i,...i->...",left,div).real
        den[0,0,0] = 1.0
        self.gradient = left/den[...,None]
        # Inverse electric stiffness on fluctuations obeying Dn=0 and sum n=0.
        projection_column = inv[:,0] - self.gradient*np.einsum("...i,i->...",div,inv[:,0])[...,None]
        projection_column[0,0,0] = 0.
        self.pcol = np.fft.ifftn(projection_column,axes=(0,1,2)).real

    def charge(self, coords, pairs, extra=None):
        rho = np.zeros((self.n,)*3)
        length = np.zeros(3)
        for i,j in pairs:
            rho[tuple(coords[i])] += 1
            rho[tuple(coords[j])] -= 1
            length += np.array(coords[j])-coords[i]
        if extra is not None:
            length += extra
        field_k = self.gradient * np.fft.fftn(rho)[...,None]
        field_k[0,0,0] = length
        field = np.fft.ifftn(field_k,axes=(0,1,2)).real
        init = field[0,0,0,0]
        field -= self.defect*init/(1+self.defect*self.pcol[0,0,0,0])*self.pcol
        gauss = sum(field[...,i]-np.roll(field[...,i],1,axis=i) for i in range(3))
        np.testing.assert_allclose(gauss,rho,atol=1e-12)
        np.testing.assert_allclose(field.sum(axis=(0,1,2)),length,atol=1e-12)
        E = .5*(np.sum((field@self.A)*field) + self.defect*field[0,0,0,0]**2)
        dE = .5*np.sum((field@self.derivative)*field)
        return np.array([E*self.hf_MHz,-dE*self.hf_over_length_aN])


def compute(inputs):
    dev, sites = read(inputs["parent"]),inputs["vertices"]
    h = dev["h_J_s"]
    fscale = h*1e6/dev["ell_m"]*1e18
    labels = inputs["single_plus"]+inputs["single_minus"]+inputs["target"]
    combos = {label:[label] for label in labels}
    combos["both"] = inputs["target"]
    combos["empty"] = []
    result = {"materials":{}, "contact":{}, "worst_case_halfwidths":{}}
    for name,defect in [("nominal",0),("unmeasured_local_inverse_capacitance",inputs["nonuniform_extra_inverse_over_z0"])]:
        def at(x):
            circuit = Clamp(dev,x,defect)
            rows = {k:circuit.charge(sites,pairs) for k,pairs in combos.items()}
            cal = sum(rows[i] for i in inputs["single_plus"])-sum(rows[i] for i in inputs["single_minus"])
            obs = rows["both"]+rows["empty"]-sum(rows[i] for i in inputs["target"])
            np.testing.assert_allclose(cal,obs,atol=2e-10)
            return circuit,rows,cal
        circuit,raw,v = at(0.)
        ex = inputs["finite_difference_verifier_step"]
        slope = -fscale*(at(ex)[2][0]-at(-ex)[2][0])/(2*ex)
        assert math.isclose(slope,v[1],abs_tol=8e-8)
        xx = inputs["displacement_test"]
        sec = -fscale*(at(xx)[2][0]-at(-xx)[2][0])/(2*xx)
        wrong = circuit.charge(sites,["ad"],inputs["wrong_lift_extra_cells"])-raw["ad"]
        reversed_joint = (circuit.charge(sites,["ab","dc"])-raw["ab"]
                          -circuit.charge(sites,["dc"])+raw["empty"])
        np.testing.assert_allclose(reversed_joint,-v,atol=1e-10)
        result["materials"][name] = {"rows_work_over_h_MHz_and_force_aN":{k:t.tolist() for k,t in raw.items()},
            "calibration_prediction_and_joint_truth":v.tolist(),"force_from_small_step_aN":slope,
            "force_from_finite_secant_aN":sec,"wrong_ad_lift_calibration_addition":wrong.tolist(),
            "second_dipole_reversed_interaction":reversed_joint.tolist()}
    for slope in inputs["contact_slopes"]:
        delta = [inputs["contact_MHz"], -inputs["contact_MHz"]*slope*fscale]
        result["contact"][str(slope)] = {"extra_interaction_over_h_MHz_and_force_aN":delta,
            "nominal_total_interaction_and_force":(np.array(delta)+result["materials"]["nominal"]["calibration_prediction_and_joint_truth"]).tolist()}
    for key,err in [("work_over_h_MHz",inputs["work_read_error_MHz"]),("force_aN",inputs["force_read_error_aN"])]:
        result["worst_case_halfwidths"][key] = {"calibration":4*err,"direct_interaction":4*err,
                                                  "residual_of_joint_vs_prediction":8*err}
    assert abs(result["contact"]["100"]["extra_interaction_over_h_MHz_and_force_aN"][1]) > 16*inputs["force_read_error_aN"]
    return result


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=2e-9,abs_tol=9e-8)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=compute(read("inputs.json"))
    if args.check:
        assert close(result,read("results.json"))
        print("3760 PASS: signed four-dipole identity, Gauss constraints, inhomogeneous link, force and contact")
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
