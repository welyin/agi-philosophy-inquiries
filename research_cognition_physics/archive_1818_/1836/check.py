"""Compare two actually prepared local fields at the old boundary temperature."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def close(a,b):
    np.testing.assert_allclose(a,b,atol=1.8e-11,rtol=0)


def entropy(state):
    eig = np.linalg.eigvalsh(state)
    if eig[0]<-1e-12:
        raise ValueError("Negative spectrum")
    eig = eig[eig>1e-14]
    return -np.dot(eig,np.log(eig))


def distance_from_reference(rho,reference):
    # Every reference used here is diagonal and full rank.
    return -entropy(rho)-np.dot(np.diag(rho).real,np.log(np.diag(reference).real))


def prep():
    reader = runpy.run_path(str(HERE/CFG["birth_control"]))
    flags = reader["native_source"]()
    weights = [np.trace(k.conj().T@k).real/2 for k in flags]
    close(weights,[.5,.5])
    controls = runpy.run_path(str(HERE/CFG["contact_and_field_source"]))
    old_cfg = controls["IN"]
    material = controls["HERE"]
    field = runpy.run_path(str(material/old_cfg["field_code"]))
    archive = json.loads((material/old_cfg["field_battery_archive"]).read_bytes())
    candidates = {}
    for stopped in (False,True):
        pulse = controls["old_output"](field,archive,stopped)
        excited = np.einsum("rmb,rnb->mn",pulse,pulse.conj())
        blank = np.zeros((3,3),complex)
        old_void = archive[f"pulse_False_store_clock_frozen_{stopped}"][1]
        for rec in old_void["joint_field_store_densities"]:
            # Ground and excited labels carry distinct bank levels.
            joint = np.array(rec["real"])+1j*np.array(rec["imag"])
            joint[0,1:] = 0
            joint[1:,0] = 0
            blank += joint
        close(blank,np.diag([1.,0.,0.]))
        candidates[stopped] = weights[0]*blank + weights[1]*excited
    gamma = np.diag([5.,2.,2.])/9
    close(candidates[True],gamma)
    close(candidates[False]-gamma,2*np.array([[0,0,0],[0,0,1],[0,1,0]])/9)
    for p in (0,.25,.5,.75,1):
        ratio = (4*p)/(9-8*p)
        assert bool(np.isclose(ratio,2/5)) == (p==.5)
    old_spin = runpy.run_path(str(material/old_cfg["spin_code"]))
    pairs = runpy.run_path(str(material/old_cfg["pair_code"]))["embed_pairs"](old_spin)
    w,v = [pairs[tuple(key)] for key in old_cfg["pairs_zero_based"]]
    _,generator,_ = controls["contact"](field,w,v)
    shell = runpy.run_path(str(HERE/CFG["measured_shell"]))
    radar_cfg = json.loads((material/old_cfg["clock_shell_inputs"]).read_bytes())
    s4,_,areas,_,_ = shell["reconstruction"](np.array(radar_cfg["survey_vertices"],float))
    close(np.mean(areas),1.5*s4)
    duration = math.pi/(2*math.sqrt(2)*old_cfg["coupling_g"])
    return gamma,candidates[False],field,generator,duration,s4,np.mean(areas)


def ergotropy(rho,h_eigen):
    occupation = np.linalg.eigvalsh(rho)[::-1]
    return float(np.dot(np.diag(rho).real,h_eigen)-np.dot(occupation,np.sort(h_eigen)))


def cleaned(x):
    value = round(float(x),10)
    return value if value else 0.


def run():
    gamma,live,old,h,duration,s4,s6 = prep()
    sigma = np.diag([float(Fraction(x)) for x in CFG["boundary_probabilities_per_internal_state"]])
    gap = np.array([0.,1.,1.])
    b = np.array([0.,0.,1.,1.,1.,1.,1.])
    beta = math.log(2.5)
    pair_energy = (gap[:,None]+gap[None,:]).ravel()
    threshold = (math.sqrt(105)-9)/4
    rows = {}
    zero = np.kron(gamma,sigma)
    close(zero@h,h@zero)
    max_balance_error = 0.
    for x in CFG["coherence_inputs"]:
        lam = float(Fraction(x))
        field = gamma + lam*(live-gamma)
        product = np.kron(field,sigma)
        d0 = distance_from_reference(field,gamma)
        value = sum(t*math.log(t) for t in (1+lam,1-lam) if t)
        close(d0,(2/9)*value)
        work2 = ergotropy(np.kron(field,field),pair_energy)
        close(ergotropy(field,gap),0)
        assert (work2>1e-10)==(abs(lam)>threshold)
        records=[]
        for tick in CFG["times_in_units_of_calibrated_contact"]:
            u = old["unitary"](h,tick*duration)
            final = u@product@u.conj().T
            reduced = final.reshape(3,7,3,7)
            f = np.trace(reduced,axis1=1,axis2=3)
            boundary = np.trace(reduced,axis1=0,axis2=2)
            q = np.dot(b,np.diag(boundary-sigma).real)
            close(q,-np.dot(gap,np.diag(f-field).real))
            close(q,lam*math.sin(tick*math.pi/2)**2/18)
            df = distance_from_reference(f,gamma)
            db = distance_from_reference(boundary,sigma)
            ds = entropy(boundary)-entropy(sigma)
            mutual = entropy(boundary)+entropy(f)-entropy(final)
            residual = abs(d0-df-db-mutual)
            max_balance_error = max(max_balance_error,residual)
            close(residual,0)
            close(ds,beta*q-db)
            close(np.trace(final@h),0)
            if lam==0:
                close(final,zero)
            if tick==2:
                split = abs(lam)*math.sin(math.pi/math.sqrt(2))**2/18
                close(np.linalg.eigvalsh(boundary[2:,2:]),[.1-split,.1,.1,.1,.1+split])
                close(boundary[:2,:2],sigma[:2,:2])
            records.append({"time_fraction":tick,"P6_change":cleaned(q),
                            "shell_area_change":cleaned((s6-s4)*q),
                            "boundary_entropy_change":cleaned(ds),"boundary_D":cleaned(db),
                            "remaining_field_D":cleaned(df),"mutual_information":cleaned(mutual)})
        if abs(lam)==1:
            close(work2,16/81)
        rows[x] = {"source_D":cleaned(d0),"two_copy_cyclic_work":cleaned(work2),
                   "full_contact":records[-2],"doubled_duration":records[-1]}
    return {"scope":"local field and boundary", "time_points_checked":len(CFG["times_in_units_of_calibrated_contact"])*len(rows),
            "Gibbs_ratio_excited_to_ground":"2/5","strict_two_copy_activation_threshold_abs_lambda":cleaned(threshold),
            "initial_four_shell_area":cleaned(s4),"balance_residual_below_1e_12":bool(max_balance_error<1e-12),
            "rows":rows}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    output=HERE/"results.json"
    if args.check:
        if json.loads(output.read_bytes())!=result:
            raise ValueError("Stored calculation differs")
        print("1836 PASS",hashlib.sha256(output.read_bytes()).hexdigest()[:12])
    else:
        output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
