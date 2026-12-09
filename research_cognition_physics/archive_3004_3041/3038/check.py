"""Predict mixed-charge axial equilibria and radial lines from single-ion calibration."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def laplacian(z, charges):
    diff = z[:,None] - z
    np.fill_diagonal(diff, np.inf)
    weight = np.outer(charges,charges) / np.abs(diff)**3
    return np.diag(weight.sum(axis=1))-weight


def equilibrium(charges):
    charges = np.array(charges, dtype=float)
    z = np.linspace(-1.,1.,len(charges))*(len(charges)/3)**0.65
    for _ in range(70):
        lap = laplacian(z,charges)
        residual = charges*z - lap@z
        if np.max(np.abs(residual)) < 5e-13:
            break
        step = np.linalg.solve(np.diag(charges)+2*lap,residual)
        weight = 1.
        while np.any(np.diff(z-weight*step) <= 0):
            weight /= 2
        z -= weight*step
    assert np.max(abs(charges*z-laplacian(z,charges)@z)) < 1e-10
    return z, laplacian(z,charges)


def critical(charges, dc):
    # dc is the positive radial static deconfinement in units of the axial
    # single-charge squared frequency. Charge squared multiplies the RF part.
    charges = np.array(charges,dtype=float)
    _, lap = equilibrium(charges)
    norm = np.diag(1/charges)
    whitened = norm @ lap @ norm - np.diag(dc*(1-1/charges))
    return 1/np.linalg.eigvalsh(whitened)[-1]


def scan_thresholds(ds):
    data = {}
    centre, outer, pure = [1,2,1], [2,1,1], [1,1,1]
    for label,charges in (("outer",outer),("pure",pure),("central_local_branch",centre)):
        values = [critical(charges,dc) for dc in ds]
        z, _ = equilibrium(charges)
        data[label] = {"alpha":values[0],"extrema_at_input_corners":[min(values[1:]),max(values[1:])],
                       "axial_positions_in_single_Coulomb_unit":z.tolist()}
    return data


def root(fn,lo,hi):
    lower = fn(lo)
    assert lower*fn(hi)<0
    for _ in range(46):
        mid=(lo+hi)/2
        if fn(mid)*lower>0:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def char_a(beta,q):
    n=np.arange(-4,5)
    mat=np.diag((2*n+beta)**2)+q*(np.eye(9,k=1)+np.eye(9,k=-1))
    return np.linalg.eigvalsh(mat)[0]


def trap(x,y,z,rf):
    bz2=(2*z/rf)**2
    q=root(lambda q:char_a(2*x/rf,q)+char_a(2*y/rf,q)+bz2,.05,.25)
    return q, char_a(2*x/rf,q), bz2


def rf_lines(charges, z_lap, calibrated, rf, nstep=96, mass=None):
    q, ax, az=calibrated
    c=np.asarray(charges)
    n=len(c)
    mass=np.ones(n) if mass is None else np.array(mass)
    inv=np.diag(1/np.sqrt(mass))
    static=inv@(np.diag(c*ax)-az*z_lap)@inv
    drive=2*q*np.diag(c/mass)
    def flow(t,u):
        return np.concatenate((u[n:], -(static-drive*np.cos(2*t))@u[:n]))
    u=np.eye(2*n)
    dt=np.pi/nstep
    for j in range(nstep):
        t=j*dt
        k1=flow(t,u)
        k2=flow(t+dt/2,u+k1*(dt/2))
        k3=flow(t+dt/2,u+k2*(dt/2))
        k4=flow(t+dt,u+k3*dt)
        u += dt/6*(k1+2*k2+2*k3+k4)
    eig=np.linalg.eigvals(u)
    assert max(abs(abs(eig)-1))<2e-6
    return np.sort(np.angle(eig[eig.imag>0]))*rf/(2*np.pi)


def six_variant(charges, freq, rf):
    charges=np.array(charges,dtype=float)
    x,y,z=freq
    positions, lap = equilibrium(charges)
    radio=(x*x+y*y+z*z)/2
    tangent = np.diag(charges*x*x+(charges**2-charges)*radio) - z*z*lap
    spec, modes = np.linalg.eigh(tangent)
    levels = np.sqrt(spec)
    imp = int(np.argmax(charges))
    weights = modes**2
    single = trap(x,y,z,rf)
    floquet = rf_lines(charges,lap,single,rf)
    return {"positions_axial_units":positions.tolist(), "pseudo_lines_kHz":levels.tolist(),
            "floquet_lines_kHz":floquet.tolist(), "q_for_single":single[0],
            "mode_norm_left":weights[:imp].sum(axis=0).tolist(),
            "mode_norm_impurity":weights[imp].tolist(),
            "mode_norm_right":weights[imp+1:].sum(axis=0).tolist()}


def best_assignment(lines, measurements):
    best = (float("inf"), ())
    for indices in itertools.combinations(range(len(lines)), len(measurements)):
        errs = np.asarray(lines)[list(indices)] - measurements
        best = min(best, (np.ptp(errs)/2, indices))
    return {"minimax_kHz":best[0],"ranks_starting_at_one":[i+1 for i in best[1]]}


def inspect(data):
    six=data["six_ion"]
    xyz=six["single_calcium_kHz_xyz"]
    rf=six["rf_kHz"]
    six_orders={"third_or_fourth":[1,1,2,1,1,1], "second_or_fifth":[1,2,1,1,1,1],
                "end":[2,1,1,1,1,1],"all_single":[1]*6}
    measured=np.array(six["measured_four_middle_kHz"])
    variants={}
    for label,charges in six_orders.items():
        values=six_variant(charges,xyz,rf)
        for key in ("pseudo_lines_kHz","floquet_lines_kHz"):
            four=np.array(values[key][1:5])
            residual=four-measured
            values[key.split("_")[0]+"_middle_minus_measured_kHz"]=residual.tolist()
            values[key.split("_")[0]+"_centred_maximum_kHz"]=float(np.max(abs(residual-residual.mean())))
            values[key.split("_")[0]+"_minimum_max_error_any_additive_offset_kHz"]=float(np.ptp(residual)/2)
            values[key.split("_")[0]+"_allow_any_four_lines_and_common_offset"] = best_assignment(values[key],measured)
        if label=="all_single":
            for key in ("mode_norm_left","mode_norm_impurity","mode_norm_right"):
                del values[key]
        variants[label]=values
    c=np.array(six["charges_in_order"])
    _, lap=equilibrium(c)
    base=trap(*xyz,rf)
    ref=rf_lines(c,lap,base,rf,192)
    mass=np.ones(6)
    mass[2] -= 0.00001373  # one electron in a 40-u ion, upper sensitivity scale
    charged_mass=rf_lines(c,lap,base,rf,192,mass)
    x,y,z = xyz
    radio=(x*x+y*y+z*z)/2
    radial2=c*x*x+(c**2-c)*radio
    tangent=np.diag(radial2)-z*z*lap
    added = float(.3*radial2[2])
    tangent[2,2] += added
    dark_rival=np.sqrt(np.linalg.eigvalsh(tangent))
    original=np.array(variants["third_or_fourth"]["pseudo_lines_kHz"])
    three=data["three_ion"]
    beta,be=three["beta_kV_per_m2"]
    rad,re=three["beta_rad_kV_per_m2"]
    ds=[(1+rad/beta)/2]
    ds += [(1+(rad+j*re)/(beta+i*be))/2 for i,j in itertools.product((-1,1),repeat=2)]
    regimes=scan_thresholds(ds)
    ratio=(9/5)**(1/3)
    span=lambda label: np.ptp(regimes[label]["axial_positions_in_single_Coulomb_unit"])
    assert abs(ratio-span("central_local_branch")/span("pure"))<1e-11
    constants=data["SI_nominal_length"]
    reference_mass=constants["mass_label_u"]*constants["mass_unit_kg"]
    w_ax=2*math.pi*1000*xyz[2]
    l_um=1.e6*(constants["elementary_charge_C"]**2 /
               (4*math.pi*constants["epsilon0_F_per_m"]*reference_mass*w_ax**2))**(1/3)
    return {"three_critical_inverse_aspect":regimes, "central_length_ratio":ratio,
            "outer_length_ratio":float(span("outer")/span("pure")),
            "nominal_axial_unit_um":l_um,
            "central_nominal_length_increase_um":l_um*(span("central_local_branch")-span("pure")),
            "six_ion_variants":variants,
            "alternative_impurity_only_transverse_stiffness_extra_kHz_squared":added,
            "alternative_minus_pseudo_six_kHz":(dark_rival-original).tolist(),
            "alternative_minus_measured_middle_four_kHz":(dark_rival[1:5]-measured).tolist(),
            "max_96_192_floquet_grid_shift_kHz":max(abs(ref-variants["third_or_fourth"]["floquet_lines_kHz"])),
            "max_one_electron_mass_effect_kHz":max(abs(ref-charged_mass))}


def rounded(value):
    if isinstance(value,dict):
        return {k:rounded(v) for k,v in value.items()}
    if isinstance(value,list):
        return [rounded(v) for v in value]
    if isinstance(value,(float,np.floating)):
        return round(float(value),7)
    return value


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    op=parser.add_mutually_exclusive_group(required=True)
    op.add_argument("--write",action="store_true")
    op.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=rounded(inspect(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    path=HERE/"results.json"
    if args.write:
        path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    elif json.loads(path.read_text(encoding="utf-8")) != result:
        raise SystemExit("3038 stored results differ")
    print("3038 passed")
