"""A signed complete B cycle and independent stationary mass-current readout."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent


def audit_transactions():
    matter = json.loads((STAGE/"../archive_2198_2240/2225/inputs.json").read_bytes())
    kicks = json.loads((STAGE/"../archive_2198_2240/2227/inputs.json").read_bytes())["recoil_steps_for_early_and_late"]
    m = matter["matter_levels"]
    def path(role, backwards):
        levels = (["A_parent","A_daughter","B_daughter"] if role == 0 else
                  ["A_parent","B_parent","B_daughter"])
        edges = list(zip(levels, levels[1:]))
        if backwards:
            edges = [(y,x) for x,y in edges[::-1]]
        return [(x,y,-kicks[role] if backwards else kicks[role]) for x,y in edges]
    outputs = {}
    for sign in (1,-1):
        j,w,r,level = 0,13,14,"B_daughter"
        initial = j*j+w+r+m[level]
        steps = []
        for x,y,k in path(int(sign==1),True)+path(int(sign==-1),False):
            assert x==level
            if x.split("_")[0] == y.split("_")[0]:
                r += m[x]-m[y]
            else:
                w += m[x]-m[y]+j*j-(j+k)**2
                j += k
            level = y
            assert 0 <= w <= matter["work_top"] and 0 <= r <= matter["radiation_top"]
            assert j*j+w+r+m[level] == initial
            steps.append([level,j,w,r])
        assert level=="B_daughter" and j==3*sign
        outputs[str(sign)] = steps
    return outputs


def ring_kernel(radius, offset, rotor_radius, panels):
    phi = (np.arange(panels)+0.5)*(2*math.pi/panels)
    distance = np.sqrt(radius**2+rotor_radius**2-2*radius*rotor_radius*np.cos(phi)+offset**2)
    return float(2*radius/rotor_radius*np.mean(np.cos(phi)/distance))


def exact_double_loop(radius, z, rotor_radius, spacing, panels):
    return (ring_kernel(radius,z-spacing,rotor_radius,panels)
            -ring_kernel(radius,z+spacing,rotor_radius,panels))


def calculate():
    histories = audit_transactions()
    # The optical mounting can reverse both rotor axes without changing the
    # booked scalar payment. Verify the two-stage identity with arbitrary
    # route-only, mounting-only and setting-independent offsets in each stage.
    def odd_contrast(where, coefficient, backgrounds):
        base, by_route, by_mount = backgrounds
        total = 0.
        for s in (-1, 1):
            j = histories[str(s)][where][1]
            for mount in (-1, 1):
                reading = base+by_route*s+by_mount*mount+coefficient*j*mount
                total += s*mount*reading/4
        return total
    mid = odd_contrast(1, 0.375, (2.,-0.7,0.1))
    end = odd_contrast(3, 0.375, (-1.,0.4,-0.2))
    assert abs(2*mid-end)<1e-13
    radius, rotor = .75, .25
    geometries = []
    for z in (0., .5, 1., 1.5, 2., 3.):
        current = exact_double_loop(radius,z,rotor,1.,4096)
        checked = exact_double_loop(radius,z,rotor,1.,256)
        reflected = exact_double_loop(radius,-z,rotor,1.,256)
        assert abs(checked-current) < 3e-14 and abs(checked+reflected)<3e-14
        assert exact_double_loop(radius,z,rotor,0.,256)==0
        dipole = radius**2*((radius**2+(z-1)**2)**-1.5-(radius**2+(z+1)**2)**-1.5)
        thin_limit = exact_double_loop(radius,z,0.001,1.,4096)
        assert abs(thin_limit-dipole)<2e-6
        geometries.append(dict(z_over_a=z, full_Ka=round(current,10), dipole_Ka=round(dipole,10)))
    peak = geometries[2]["full_Ka"]
    G,c,hbar = 6.67430e-11,299792458.,1.054571817e-34
    scale = 1e-6
    # Half the branch difference at one positive loop, or quarter of the
    # difference between the two source settings and two plane locations.
    tof = (8*math.pi*G*3*hbar/(c**4))*peak/scale
    effective_omega = tof*c*c/(4*math.pi*(radius*scale)**2)
    return dict(signed_paid_traces=histories, units="a=half the separation; q is rotor angular momentum in hbar",
                ring_radius_over_a=rotor, probe_radius_over_a=radius, kernel=geometries,
                transfer_z2_over_z1=round(geometries[4]["full_Ka"]/peak,10),
                transfer_z3_over_z1=round(geometries[5]["full_Ka"]/peak,10),
                dimensional_example=dict(a_m=scale, single_pass_double_odd_seconds=float(f"{tof:.9g}"),
                    phase_rad_for_one_micrometre=float(f"{2*math.pi*c/1e-6*tof:.9g}"),
                    same_size_odd_rotation_rad_per_s=float(f"{effective_omega:.9g}")),
                actual_gravitational_measurement=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    payload=(json.dumps(calculate(), indent=2, allow_nan=False)+"\n").encode()
    target=HERE/"independent_results.json"
    if args.check:
        if target.read_bytes()!=payload:
            raise SystemExit("2309 independent replay mismatch")
    else:
        with target.open("xb") as f:
            f.write(payload)
    print("2309 independent", hashlib.sha256(payload).hexdigest()[:12])
