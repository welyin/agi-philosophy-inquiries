"""A symmetric differential field probe coupled to a reversible thermal receipt."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def one_site_accel(phi,off,z,cfg,screening_length=None):
    mass=cfg["gap_J"]/cfg["c_m_per_s"]**2
    total=0.0
    for radial,vertical in itertools.product((-1,1),repeat=2):
        radius=cfg["radius_m"]+radial*cfg["radial_width_m"]/2
        dz=vertical*cfg["vertical_height_m"]/2-z
        d2=radius**2+off**2-2*radius*off*math.cos(phi)+dz**2
        weight = 1.0
        if screening_length is not None:
            distance_over_length=math.sqrt(d2)/screening_length
            weight=(1+distance_over_length)*math.exp(-distance_over_length)
        total += (radial*vertical)*dz/d2**1.5*weight
    return cfg["G_SI"]*mass*total


def geometry_steps(off,cfg):
    z0,z1=cfg["test_heights_m"]
    phases=[2*math.pi*j/cfg["ring_size"] for j in cfg["example_ring_addresses"]]
    return np.array([one_site_accel(phi,off,z0,cfg)-one_site_accel(phi,off,z1,cfg)
                     for phi in phases])


def exact_stock_probability(cfg):
    old=json.loads((HERE/cfg["inventory"]).read_text(encoding="utf8"))
    warm,cold=old["warm_counts"],old["cold_counts"]
    rows=[warm,cold,cold,warm]
    f=[0,2,2,0]
    size=sum(warm)
    prob=Fraction(4)
    available=[]
    for row,level in zip(rows,f):
        prob*=Fraction(math.perm(row[1],3)*row[level],math.perm(size,4))
        available.append(row[1]-3)
    assert rows[1][2]==rows[2][2]==1
    n=size-4
    term=nodark_exceptions=Fraction(1)
    for j in range(min(available)):
        term*=-Fraction(math.prod(v-j for v in available),(j+1)*(n-j)**3)
        nodark_exceptions+=term
    return float(prob*nodark_exceptions)


def report():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    step=geometry_steps(0,cfg)[0]
    assert abs(step)>0
    # Conditional source map K_t / sqrt(p_t) for t=1 and t=3.
    for t in (1,3):
        words=list(itertools.combinations(range(4),t))
        h=np.array([[(-1 if j in word else 1) for j in range(4)] for word in words])/2
        assert np.linalg.norm(h.T@h-np.eye(4))<1e-12
    def precision(x):
        return float(f"{x:.10g}")
    reference_z,first_z=cfg["test_heights_m"]
    second_z=cfg["holdout_height_m"]
    ell=cfg["screening_length_m"]
    assert ell>0 and len({reference_z,first_z,second_z})==3
    baselines={}
    for model,length in (("newton",None),("screened",ell)):
        at_origin=one_site_accel(0,0,reference_z,cfg,length)
        first=at_origin-one_site_accel(0,0,first_z,cfg,length)
        second=at_origin-one_site_accel(0,0,second_z,cfg,length)
        assert first!=0
        gain=step/first
        assert math.isclose(gain*first,step,rel_tol=1e-12)
        baselines[model]={"first_before_matching_m_per_s2":precision(first),
                          "second_before_matching_m_per_s2":precision(second),
                          "gain_matching_first":precision(gain),
                          "second_after_matching_m_per_s2":precision(gain*second),
                          "second_over_first":precision(second/first)}
    assert math.isclose(baselines["newton"]["second_over_first"],1.07044,abs_tol=5e-6)
    assert math.isclose(baselines["screened"]["second_over_first"],1.02806,abs_tol=5e-6)
    cases=[]
    for off in cfg["radial_offsets_m"]:
        steps=geometry_steps(off,cfg)/abs(step)
        for ratio in cfg["rms_read_noise_over_axial_step"]:
            centers=np.array([steps, np.sum(steps)-steps])
            overlaps=[np.exp(-(a[:,None]-a)**2/(8*ratio**2)) for a in centers]
            assert np.max(abs(overlaps[0]-overlaps[1]))<2e-13
            cases.append({"offset_m":off,"sigma_over_axial_step":ratio,
                          "four_response_steps_over_abs_axial":[precision(x) for x in steps],
                          "mean_t3_minus_t1_over_abs_axial":precision(centers[1].mean()-centers[0].mean()),
                          "old_max_entangled_return":precision(np.mean(overlaps[0]))})
    prop=exact_stock_probability(cfg)
    axial_mistake={str(sigma):precision(math.erfc(1/(math.sqrt(2)*sigma))/2)
                   for sigma in cfg["rms_read_noise_over_axial_step"]}
    m=cfg["ring_size"]
    warm,cold=(604,302,151),(1024,32,1)
    assert sum(warm)==sum(cold)==m
    means=[]
    for rows in ((warm,cold,cold,warm),(cold,warm,warm,cold)):
        start=math.prod(Fraction(row[1],m) for row in rows)
        end=math.prod(Fraction(row[x],m) for row,x in zip(rows,(0,2,2,0)))
        means.append(m*(start-end)/2)
    assert means[1]==-256*means[0]
    return {"single_flip_axial_differential_m_per_s2":precision(step),
            "second_axial_baseline_holdout":baselines,
            "effective_energy_equivalent_mass_kg":precision(cfg["gap_J"]/cfg["c_m_per_s"]**2),
            "fixed_geometric_quartet_probability":precision(prop),
            "t3_per_stock_fixed_quartet":precision(prop/4),
            "any_four_and_one_f_probability":precision(prop*math.comb(1057,4)),
            "t3_per_stock_any_quartet_in_axial_ring":precision(prop*math.comb(m,4)/4),
            "ideal_pi_over_4_mean_cold_steps":[precision(float(x)) for x in means],
            "ideal_pi_over_4_mean_acceleration_changes":[precision(step*float(x)) for x in means],
            "axial_two_receipt_equal_prior_mistake":axial_mistake,"probe_cases":cases}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    data=json.dumps(report(),indent=2)+"\n"
    target=HERE/"results.json"
    if check:
        assert json.loads(target.read_text(encoding="utf8"))==json.loads(data)
        print("2530 main",hashlib.sha256(data.encode()).hexdigest()[:12])
    else:
        target.write_bytes(data.encode())
