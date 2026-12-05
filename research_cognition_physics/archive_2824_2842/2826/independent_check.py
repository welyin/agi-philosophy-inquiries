"""Independent local inverse for a vacuum exterior, and full-trial rare-ticket bounds."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent


def read(rel):
    return json.loads((BASE/rel).read_text(encoding="utf-8-sig"))


def fit(a,b,z,tide):
    # Linear equations from f(a)-z f(b)=0 and the measured orthonormal tide.
    return np.linalg.solve([[2/a-2*z/b,(a*a-z*b*b)/3],
                            [2/b**3,1/3]],[1-z,tide])


def lapse(r,mu,lam):
    return 1-2*mu/r-lam*r*r/3


def calculate():
    args=read("inputs.json")
    old=read(args["exterior"])["diagnostics"]
    a,b=args["scaled_radii"]
    c=args["likelihood_check_third_radius"]
    extremes=[]
    for L in args["two_chart_scales"]:
        lam=args["vacuum_curvature_in_old_coordinates"]*L**2
        for row in old[str(L)]["branches"]:
            mu=row["mu_in_material_chart"]
            z=lapse(a,mu,lam)/lapse(b,mu,lam)
            d=2*mu/b**3+lam/3
            trial=[]
            for dz,dd in itertools.product((-1,1),repeat=2):
                m0,l0=fit(a,b,z+dz*args["squared_clock_ratio_error"],d+dd*args["signed_radial_tide_error"])
                assert m0>0 and l0>0
                trial.append((l0,lapse(c,m0,l0)/lapse(b,m0,l0)))
            rng=np.array(trial)
            third=lapse(c,mu,lam)/lapse(b,mu,lam)
            assert rng[:,0].min()<lam<rng[:,0].max() and rng[:,1].min()<third<rng[:,1].max()
            m_clock,zero=fit(a,b,z,d)
            assert abs(zero-lam)<2e-14 and abs(m_clock-mu)<2e-16
            extremes.append({"L":L,"lambda_min":rng[:,0].min(),"lambda_max":rng[:,0].max(),
                             "third_ratio_center":third,"third_max_error":abs(rng[:,1]-third).max()})
    hs=read(args["actual_histories"])["cases"]
    p1,p2=(i["flag"] for i in hs)
    dp=args["history_population_error"]; e=args["per_history_unconditional_false_receipt_error"]
    eff=args["capture_efficiency_common_lower"]; B=args["cells"]
    alpha=args["sampling_risk"]
    def trials(cells,err):
        lower=eff*((p1-dp)-(p2+dp))/cells-2*err
        vmax=(p1+p2+2*dp)/cells+2*err
        assert lower>0
        return {"per_history_required":math.ceil(vmax/(alpha*lower**2)),
                "conditional_gap":lower}
    counter=(eff*p1-p2)/B
    assert 0<counter<e and max(p1,p2)/B<args["old_absolute_ticket_error"]
    old_mass=read(args["spectrum"])["electron_MeV"]*1e6
    base=read("../../archive_1798_1815/1799/results.json")
    points=(base["same_two_tensor_mixed_type_I_and_II"]|
            base["at_identical_signed_CP_and_identical_charged_and_oscillation_inputs"])
    cells_per_point={}
    for name,row in points.items():
        m1=row["low"]["masses_eV"][0]
        required=math.ceil((p1+dp)*1.1*old_mass/(4096*m1*args["allocated_J_over_b0"]))
        cells_per_point[name]=required
    common=1<<(max(cells_per_point.values())-1).bit_length()
    return {"local_holdouts":extremes,"old_point_count":trials(B,e),
            "independent_efficiencies_fake_gap_by_dark":counter,
            "fitted_point_cells":cells_per_point,"common_power_two":common,
            "all_points_count_with_tighter_error":trials(common,e/4),
            "all_points_count_if_same_unconditional_error":trials(common,e)}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for i,j in zip(a,b):
            compare(i,j)
    elif isinstance(a,int):
        assert a==b
    else:
        np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-16)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--check",action="store_true")
    opts=ap.parse_args()
    val=calculate()
    if opts.write:
        with (BASE/"independent_results.json").open("x",encoding="utf-8") as h:
            json.dump(val,h,indent=2)
            h.write("\n")
    if opts.check or not opts.write:
        compare(val,read("independent_results.json"))
    print("2826 independent PASS")
