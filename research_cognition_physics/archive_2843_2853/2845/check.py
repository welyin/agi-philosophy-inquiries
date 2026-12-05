"""Enclose unresolvable carrier oscillations by exact cellwise cosine integrals."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def g(x):
    u = 1/(1+math.exp(-2*(x-5)))
    return u*(1-u)**2


def taper(x, centers):
    distance = min(abs(x-center) for center in centers)
    t = max(0.0, min(1.0, (0.1-distance)/0.05))
    return t**3*(10-15*t+6*t*t)


def source_bounds(config, wall, c_lo, c_hi, slope):
    k = wall["wall_inverse_length_eV"]*1e-9
    gw2 = (wall["scalar_radial_vev_GeV"]/wall["planck_energy_GeV"])**2
    prefactor = 4*math.pi*gw2
    centers = config["inner_outer_centers"]
    sites = [5-math.log(3)/2, 5+math.log(3)/2]
    halfspan = config["halfspan"]
    slack = (config["sampling_cell_halfwidth"]+config["max_polar_exposure_over_Rc"]
             +config["shell_center_position_error_over_Rc"])
    edges = {4.34,5.66}
    windows = []
    for site in sites:
        pair = [(site-halfspan+slack,site+halfspan-slack),
                (site-halfspan-slack,site+halfspan+slack)]
        windows.append(pair)
        edges.update(x for span in pair for x in span)
    for center in centers:
        edges.update(center+z for z in (-0.1,-0.05,0,0.05,0.1))
    limits = sorted(edges)
    tally = [[0.0,0.0],[0.0,0.0]]
    # Bound the slow background everywhere including the cutoff. All extra
    # source energies, even if relocated within the outer apparatus, enter hi.
    reader = 2*k*config["max_full_reader_energy_GeV"]/wall["planck_energy_GeV"]**2
    slow = prefactor*8**3*12/3
    init_lo,init_hi = 1.15875*c_lo,1.15875*c_hi+slow+reader
    mu_lo,mu_hi = init_lo,init_hi
    omega = slope/config["amplitude"] if slope else math.inf
    for left,right in zip(limits,limits[1:]):
        nstep = math.ceil((right-left)/config["step"])
        width = (right-left)/nstep
        mid_interval = (left+right)/2
        flags = [[a<mid_interval<b for a,b in spans] for spans in windows]
        for j in range(nstep):
            a=left+j*width
            b=a+width
            d1,d2=taper(a,centers),taper(b,centers)
            g1,g2=g(a),g(b)
            gmax=4/27 if a<=5-math.log(2)/2<=b else max(g1,g2)
            # |f' - slope*b0*D*cos| < 1 on the fast supports.
            residual=prefactor*b*b*(2*slope+12)*width
            coserr=1/(2*omega)
            high_kin=prefactor*slope**2*b*b*gmax*max(d1,d2)**2*(width/2+coserr)
            low_kin=prefactor*slope**2*a*a*min(g1,g2)*min(d1,d2)**2*max(0,width/2-coserr)
            gain_hi=high_kin*(1-mu_lo/b)+residual
            gain_lo=max(0.0,low_kin*(1-(mu_hi+gain_hi)/a)-residual)
            assert 0 <= gain_lo <= gain_hi and mu_hi+gain_hi < a
            mu_hi+=gain_hi
            mu_lo+=gain_lo
            for site_index, flag in enumerate(flags):
                if flag[0]:
                    tally[site_index][0]+=gain_lo
                if flag[1]:
                    tally[site_index][1]+=gain_hi
    # Multiplicative slack overwhelms ordinary double rounding on the positive
    # cell sums. Do not form a small gain as a difference of two core masses.
    for bounds in tally:
        bounds[0]=max(0.0,bounds[0]*(1-1e-7)-2*reader)
        bounds[1]=bounds[1]*(1+1e-7)+2*reader
    p_error=config["stat_error_p"]+config["calibration_error_p"]
    normalized=[]
    raw=[]
    for x,(low,high) in zip(sites,tally):
        # per estimate: dm/dp <= 2*x_right*(1+Smax)^2 < 10*x_right.
        mass_err=20*(x+halfspan+slack)*p_error
        raw.append([low,high])
        normalized.append([(low-mass_err)/(x*x),(high+mass_err)/(x*x)])
    if normalized[1][0] > 0:
        interval=[normalized[0][0]/normalized[1][1],normalized[0][1]/normalized[1][0]]
    else:
        interval=None
    return dict(initial_compactness_range=[c_lo,c_hi], mass_gain_intervals=raw,
                observed_ratio_interval=interval, total_mu_upper=mu_hi+slow+2e-9)


def compute():
    config=read(HERE/"inputs.json")
    wall=read(HERE/config["wall"])
    base=read(HERE/config["inherited_results"])
    slope=config["extra_dimensionless_slope"]
    lo_edge,hi_edge=base["echo_only_compactness_class_edges"]
    prior=read(HERE/config["core"])
    dc=prior["compactness_tolerance"]
    cases={"low":(0.04-dc,0.04+dc),"high":(0.32-dc,0.32+dc),
           "echo_low":(0,lo_edge),"echo_high":(hi_edge,0.40)}
    # Each endpoint mass gain is affine in the *same* core mass before
    # adding the bounded reader. Its ratio to a positive second gain is
    # linear-fractional. Each exact endpoint bound is extremized at an end.
    rows={}
    for name,(cmin,cmax) in cases.items():
        ends=[source_bounds(config,wall,c,c,slope) for c in (cmin,cmax)]
        rows[name]=dict(initial_compactness_range=[cmin,cmax],
                        observed_ratio_interval=[min(r["observed_ratio_interval"][0] for r in ends),
                                                 max(r["observed_ratio_interval"][1] for r in ends)],
                        mass_gain_intervals=[[min(r["mass_gain_intervals"][i][0] for r in ends),
                                              max(r["mass_gain_intervals"][i][1] for r in ends)]
                                             for i in (0,1)],
                        total_mu_upper=max(r["total_mu_upper"] for r in ends))
    native=source_bounds(config,wall,0.32,0.32,0)
    assert native["observed_ratio_interval"] is None
    for low,high in (("low","high"),("echo_low","echo_high")):
        assert rows[low]["observed_ratio_interval"][0]>rows[high]["observed_ratio_interval"][1]
    risk=8*math.exp(-2*config["tries_per_cell"]*config["stat_error_p"]**2)
    old=next(row for row in base["clocks"] if row["C"]==0.32 and row["L"]==1)
    mass=rows["high"]["total_mu_upper"]
    hand=config["max_inner_handoff_mass_parameter"]
    end=config["receiver_radius_over_Rc"]
    assert mass<hand and risk<0.001
    collection=read(HERE/config["collection"])
    link=read(HERE/config["collection_inputs"])
    color=read(HERE/config["color"])
    assert hand <= collection["inner_certificate_areal_r_over_Rc_lower"]
    assert config["source_handoff_proper_time_over_Rc_upper"] >= collection["handoff_s_over_Rc_uniform_upper"]
    packet_bits=link["bits_per_receipt"]
    probes=int(config["tries_per_cell"])
    count_bits=probes.bit_length()
    bits_per_head=math.ceil(count_bits/packet_bits)*packet_bits
    bits=4*bits_per_head+packet_bits
    wall_launch=config["patch_count_time_s"]+bits_per_head*link["bit_slot_duration_s"]
    central_extra=color["loaded_gate_and_return_time_s"]-collection["physical_gate_s"]
    assert wall_launch < link["wall_read_and_launch_proper_time_s"]
    assert central_extra+packet_bits*link["bit_slot_duration_s"] < link["extra_central_launch_delay_s"]
    assert config["patch_width_m"]/299792458 < config["patch_count_time_s"]
    photon_count=bits*link["independent_emission_quanta_per_bit"]
    pilot_mu=mass
    mass+=link["total_external_compactness_allowance"]
    assert mass < hand
    packet=dict(count_bits_each=count_bits, bits=bits, simultaneous_wall_encoding_and_send_s=wall_launch,
                emission_J=photon_count*link["local_emission_energy_eV_per_quantum"]*1.602176634e-19,
                union_miss_upper=bits*collection["union_probability_bound_for_any_missing"]/collection["transmitted_bits"])
    gap_M_GeV=(pilot_mu-1.15875*(0.32+dc))*wall["planck_energy_GeV"]**2/(2*wall["wall_inverse_length_eV"]*1e-9)
    fit=read(HERE.parent/"../archive_2824_2842/2830"/"results.json")
    neutral=read(HERE.parent/"../archive_2824_2842/2829"/"results.json")
    duration=wall["local_read_duration_eV_inverse"]
    sampling_time=4*wall["wall_inverse_length_eV"]*duration
    f_error=1.5*2*config["amplitude"]/(3*math.sqrt(3))+8*sampling_time+250*sampling_time**2
    mass_error=8*duration*max(neutral["light_neutral_masses_eV"])*fit["minimum_worst_majorana_fraction"]*f_error
    assert mass_error < 6e-6
    return dict(material_amplitude_error_in_same_metric=mass_error, packets=packet, pumped_added_mass_GeV_upper=gap_M_GeV, rows=rows, unchanged_wall_benchmark=native, simultaneous_failure_probability=risk,
                physical_frequency_GeV=wall["wall_inverse_length_eV"]*1e-9*slope/config["amplitude"],
                local_mass_fraction_perturbation_upper=config["amplitude"],
                added_mu_high_case_upper=pilot_mu-1.15875*(0.32+dc),
                reader_energy_fraction_of_high_core=config["max_full_reader_energy_GeV"]/old["proper_core_rest_GeV"],
                positive_exterior_handoff_margin=hand-mass,
                conditional_outer_light_time_over_Rc=end-hand+mass*math.log((end-mass)/(hand-mass)),
                conditional_center_late_signal_cutoff_seconds=
                    (config["source_handoff_proper_time_over_Rc_upper"]/(1-mass/hand)
                     +end-hand+mass*math.log((end-mass)/(hand-mass)))
                    *6.582119569e-16/wall["wall_inverse_length_eV"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    value=compute()
    target=HERE/"results.json"
    if args.check or target.exists():
        assert read(target)==value
    else:
        with target.open("x",encoding="utf-8") as stream:
            stream.write(json.dumps(value,indent=2)+"\n")
    print("2845: enclosed shell masses, four volume counters and common receipt margin checked")
