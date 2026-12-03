"""Rotating one-sided flux, resolved true CM pairs and an independent shape measurement."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path


HERE=Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def unit(a):
    norm=math.sqrt(dot(a,a))
    return tuple(x/norm for x in a)


def reflect(a,n):
    return tuple(x-2*dot(a,n)*y for x,y in zip(a,n))


def flux(n,rays,weights):
    # Per registered leg for equal-mark antipodal pairs.
    return sum(w*abs(dot(n,u))/2 for w,u in zip(weights,rays))


def kernel_checks():
    # Obtain P_l by rational coefficient recurrence and integrate the half kernel.
    previous,current=[F(1)],[F(0),F(1)]
    rows={}
    for ell in range(17):
        if ell==0:
            poly=previous
        elif ell==1:
            poly=current
        else:
            tmp=[F(0)]+[F(2*ell-1,ell)*v for v in current]
            for j,value in enumerate(previous):
                tmp[j]-=F(ell-1,ell)*value
            previous,current=current,tmp
            poly=current
        coefficient=sum(((-1)**j)*value/F(2*(j+2)) for j,value in enumerate(poly))
        if ell==0:
            predicted=F(1,4)
        elif ell==1:
            predicted=F(-1,6)
        elif ell%2==1:
            predicted=F(0)
        else:
            k=ell//2
            p_zero=F((-1)**k*math.comb(ell,k),4**k)
            predicted=-p_zero/(2*(ell-1)*(ell+2))
        assert coefficient==predicted
        rows[str(ell)]=str(coefficient)
    return rows


def finite_material(cfg):
    old=load(cfg["boundary_survey"])
    wall=load(cfg["wall_and_incidence"])
    assert wall["speed"]>0 and old["survey_vertices"][0]==[0,0,0]
    edges=[point[i] for i,point in enumerate(old["survey_vertices"][1:])]
    normal=unit([1/edge for edge in edges])
    axes=[(1,0,0),(0,1,0),(0,0,1)]
    reflected=[reflect(axis,normal) for axis in axes]
    rays=cfg["allowed_cubic_images_of_old_pair_momenta"]
    source=load(cfg["pair_mass_shell"])
    orbit={tuple(sorted(abs(t) for t in u)) for u in source["two_dirac_outgoing_particle_momenta"]}
    assert all(tuple(sorted(abs(t) for t in p)) in orbit and dot(p,p)==9 for p in rays)
    normalized=[unit(p) for p in rays]
    b=3*(math.sqrt(61)-5)/32
    weights=[.25-b/3,b,.75-b,b/3]
    assert min(weights)>0 and abs(sum(weights)-1)<1e-13
    originals=[flux(n,normalized,weights) for n in axes+[normal]]
    assert max(abs(value-.25) for value in originals)<1e-13
    holdout=[flux(n,normalized,weights) for n in reflected]
    # Independent finite angular quadrupole using a,b orthonormal, blind on old normals.
    ell=cfg["continuous_even_quadrupole"]
    second_axis=unit([0,3,-4])
    def quadrupole(n):
        return .25+ell*dot(n,axes[0])*dot(n,second_axis)/8
    assert max(abs(quadrupole(n)-.25) for n in axes+[normal])<1e-13
    # A finite ordinal sampler with no irrational coin: round cumulative edges.
    resolution=2**cfg["finite_clock_bits"]
    cumulative=[0]+[round(resolution*sum(weights[:j])) for j in range(1,5)]
    tickets=[end-start for start,end in zip(cumulative,cumulative[1:])]
    rational=[tickets_i/resolution for tickets_i in tickets]
    tv=sum(abs(p-q) for p,q in zip(weights,rational))/2
    angles=axes+[normal]+reflected
    measured_error=max(abs(flux(n,normalized,weights)-flux(n,normalized,rational)) for n in angles)
    assert measured_error<=tv/2+1e-14
    angular_tolerance=cfg["independent_track_precision"]
    needed=math.ceil(math.log(2/cfg["tail_probability"])/(2*angular_tolerance**2))
    assert holdout[1]-holdout[2]>2*angular_tolerance+tv
    return {"weights":weights,"old_four_normalized_fluxes":originals,
            "reflected_normals":reflected,"reflected_fluxes":holdout,
            "new_y_minus_z":holdout[1]-holdout[2],
            "speed_in_old_Dirac_units":3/math.sqrt(9+source["positive_masses_scalar_dirac"][1]**2),
            "tickets_16bit":tickets,"rounded_law_tv":tv,
            "largest_observed_rounding_delta":measured_error,"all_orientations_rounding_max":tv/2,
            "independent_track_sample_sufficient":needed,
            "smooth_quadrupole_new_fluxes":[quadrupole(n) for n in reflected]}


def electromagnetic_pairs(cfg):
    archive=load(cfg["empirical_pair"])
    mass=archive["lambda_mass_GeV"]
    def station(energy,ratio):
        tau=(energy/(2*mass))**2
        eta=(tau-ratio**2)/(tau+ratio**2)
        f_perp=(.25+eta/16)/(1+eta/3)
        f_parallel=(.25+eta/8)/(1+eta/3)
        return eta,f_perp,f_parallel,f_parallel/f_perp
    table=[]
    for sample in archive["continuum_2025"]:
        energy=sample["energy_GeV"]
        ratio,stat,syst=sample["R"]
        central=station(energy,ratio)
        interval=sorted(station(energy,ratio+delta)[3] for delta in (-stat-syst,stat+syst))
        table.append({"GeV":energy,"R":ratio,"eta":central[0],"perp_parallel":list(central[1:3]),
                      "normalized_rate_ratio":central[3],"linear_marginal_R_box_ratio":interval})
    return table


def tidy(x):
    if isinstance(x,dict):
        return {a:tidy(b) for a,b in x.items()}
    if isinstance(x,(tuple,list)):
        return [tidy(v) for v in x]
    if isinstance(x,float):
        return round(x,12)
    return x


def run():
    cfg=load("inputs.json")
    h=cfg["tagged_odd_l3_amplitude"]
    # With normalized angular measure, integral over the positive hemisphere equals
    # 1/2 + h/2 * integral_0^1 P3(t) dt = 1/2 - h/16.
    return tidy({"kernel_normalized_sphere":kernel_checks(),"finite_material":finite_material(cfg),
                 "tagged_uniform_plane_competitor":{
                     "all_normalized_one_sided_planes":.25,
                     "source_positive_hemisphere_A_B":[.5-h/16,.5+h/16]},
                 "BESIII_2025_virtual_normal_readout":electromagnetic_pairs(cfg)})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    path=HERE/"results.json"
    data=json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.check:
        if result!=load("results.json"):
            raise SystemExit("stored results differ")
    else:
        path.write_text(data,encoding="utf-8")
    print("1959",hashlib.sha256(data.encode("utf-8")).hexdigest()[:12])
