"""Even-charge calibration and odd-charge transfer on the finite sheared network."""
import argparse
import cmath
import importlib.util
import itertools
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))


def old_ports():
    spec=importlib.util.spec_from_file_location("neutral_ports_3762",ROOT/"../3762/check.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pinned_energy(net,z,x,sites,t,r):
    """Direct Fourier Gauss solve in vertex coordinates with a real lifted path."""
    n=net["cells_per_axis"]
    c=z+x*x/(2*z)
    invdiag, invcross=c/(c*c-x*x), -x/(c*c-x*x)
    # lengths from initial negative plate to both positive cargoes,
    # and the one-step transport of the negative countercharge, with its sign.
    length=[(1-t)*sites[0][i]+t*sites[1][i]-sites[2+r][i] for i in range(3)]
    zero=c*(length[0]**2+length[1]**2)+2*x*length[0]*length[1]+z*length[2]**2
    total=zero
    for idx in itertools.product(range(n),repeat=3):
        if not any(idx):
            continue
        k=[2*math.pi*v/n for v in idx]
        grad=[1-cmath.exp(-1j*y) for y in k]
        den=invdiag*(abs(grad[0])**2+abs(grad[1])**2)
        den+=2*invcross*(grad[0].conjugate()*grad[1]).real+abs(grad[2])**2/z
        def at(site):
            return cmath.exp(-1j*sum(a*b for a,b in zip(site,k)))
        rho=(1-t)*at(sites[0])+t*at(sites[1])-at(sites[2+r])
        total+=abs(rho)**2/den
    conversion=net["f0_Hz"]/(2*n**3)*1e-6
    return total*conversion,zero*conversion


def sum_port_energy(mom,c):
    return 0.5*sum(mom[i]*c[i]**2 for i in range(3))+sum(
        m*c[i]*c[j] for m,(i,j) in zip(mom[3:],[(0,1),(0,2),(1,2)]))


def calculate(d):
    net=read(d["network"])
    z=read(d["clamp"])["z0"]
    h,k,ell=net["Planck_Js"],net["Boltzmann_J_per_K"],net["length_unit_m"]
    sites=[d[i] for i in ("cargo_A","cargo_B","countercharge_initial","countercharge_second")]
    pconfig={"isotropic_z":z,"cutoff_GHz":100.0,"source_and_monitors":[
        {"r":sites[2],"axis":0},{"r":sites[0],"axis":0},{"r":sites[2],"axis":1}]}
    ports=old_ports()
    xp=d["strain_stations"][-1]
    distance=2*xp*ell
    scale=h*1e6/distance*1e18
    rows=[]
    for x in d["strain_stations"]:
        shells,static,_=ports.spectra(pconfig,net,x)
        diagonal=z+x*x/(2*z)
        instant=[diagonal,diagonal,diagonal,0.,x,0.]
        spectral=[net["f0_Hz"]*1e-6*v-sum(col[j] for col in shells.values())
                  for j,v in enumerate(instant)]
        assert max(abs(a-b) for a,b in zip(spectral,static))<1e-7
        by_t={}
        for tag,t in (("AA",0.),("AB",.5),("BB",1.)):
            raw,harm=[],[]
            for r in (0,1):
                energy,uniform=pinned_energy(net,z,x,sites,t,r)
                estimate=sum_port_energy(spectral,[1,t,-r])
                assert math.isclose(energy,estimate,abs_tol=1e-7)
                raw.append(energy)
                harm.append(uniform)
            by_t[tag]={"endpoints_energy_over_h_MHz":raw,
                       "countercharge_move_work_over_h_MHz":raw[1]-raw[0],
                       "uniform_winding_contribution_to_move_MHz":harm[1]-harm[0]}
        a,b,s=(by_t[j]["countercharge_move_work_over_h_MHz"] for j in ("AA","BB","AB"))
        assert math.isclose(.5*(a+b),s,abs_tol=1e-8)
        separate=.5*spectral[1]
        midpoint=[by_t["AB"]["endpoints_energy_over_h_MHz"][i]-
                  .5*(by_t["AA"]["endpoints_energy_over_h_MHz"][i]+
                      by_t["BB"]["endpoints_energy_over_h_MHz"][i]) for i in (0,1)]
        assert all(abs(v+separate/4)<1e-8 for v in midpoint)
        rows.append({"x":x,"sectors":by_t,"field_only_geometrical_midpoint_deficit_MHz":midpoint[0]})
    def force(j,kind="countercharge_move_work_over_h_MHz"):
        return -scale*(rows[-1]["sectors"][j][kind]-rows[0]["sectors"][j][kind])
    band=4*d["single_anchor_transfer_work_halfwidth_MHz"]*scale
    f_mark=read(d["marker"])["marker_gap_Hz"]
    temperatures=d["temperatures_K"]
    def residual(T,g):
        b=h/(k*T)
        def free_energy_Hz(f):
            return -math.log1p(math.exp(-b*f))/b
        return -(free_energy_Hz(f_mark+g*xp)-free_energy_Hz(f_mark-g*xp))*h/distance*1e18
    g0=d["hidden_marker_gap_shift_per_strain_Hz"]
    cold,hot=(residual(T,g0) for T in temperatures)
    def infer(cold_value):
        lo,hi=-d["calibration_family_slope_limit_Hz"],d["calibration_family_slope_limit_Hz"]
        assert residual(temperatures[0],lo)>cold_value>residual(temperatures[0],hi)
        for _ in range(60):
            mid=.5*(lo+hi)
            if residual(temperatures[0],mid)>cold_value:
                lo=mid
            else:
                hi=mid
        return .5*(lo+hi)
    g_range=[infer(cold+band),infer(cold-band)]
    hot_range=[residual(temperatures[1],v) for v in reversed(g_range)]
    # Additional conditional test: apply the old preparation tolerance uniformly
    # over the loaded marker-gap window, which requires a new calibration.
    p_error=read("../3758/inputs.json")["excited_population_halfwidth_each"]
    max_slope=d["calibration_family_slope_limit_Hz"]
    extra=h*max_slope/ell*1e18*p_error
    robust_g=[infer(cold+band+extra),infer(cold-band-extra)]
    robust_hot=[residual(temperatures[1],v) for v in reversed(robust_g)]
    state=read(d["split_source"])["one_way_probability_with_registered_errors"]
    return {
       "strain_rows":rows,"anchor_move_secant_force_in_equilibrium_field_model_aN":
        {j:force(j) for j in ("AA","AB","BB")},
       "odd_anchor_secant_uniform_winding_part_aN":force("AB","uniform_winding_contribution_to_move_MHz"),
       "nominal_midpoint_intrinsic_field_secant_force_aN":
        -scale*(rows[-1]["field_only_geometrical_midpoint_deficit_MHz"]-rows[0]["field_only_geometrical_midpoint_deficit_MHz"]),
       "work_inferred_force_halfwidth_single_sector_aN":band/2,
       "even_to_odd_residual_halfwidth_work_aN":band,
       "even_to_odd_residual_halfwidth_direct_force_aN":4*d["single_clamp_force_halfwidth_aN"],
       "cold_thermal_marker_residual_aN":cold,"hot_thermal_marker_residual_aN":hot,
       "cold_calibrated_slope_interval_GHz_per_unit_x":[v/1e9 for v in g_range],
       "predicted_hot_marker_residual_aN":hot_range,
       "hot_reading_interval_including_new_work_measurements_aN":[hot_range[0]-band,hot_range[1]+band],
       "optional_thermal_population_halfwidth_throughout_loaded_window":p_error,
       "hot_reading_interval_including_uniform_population_halfwidth_aN":
           [robust_hot[0]-band-extra,robust_hot[1]+band+extra],
       "temperature_independent_contact_hot_reading_interval_aN":[cold-2*band,cold+2*band],
       "thermal_candidate_total_odd_anchor_force_aN":[force("AB")+cold,force("AB")+hot],
       "unheralded_hot_residual_if_instantaneous_old_split_fraction_only_aN":[hot*state[1],hot*state[0]]
    }


def rounded(v):
    if isinstance(v,dict): return {k:rounded(y) for k,y in v.items()}
    if isinstance(v,list): return [rounded(y) for y in v]
    return float(format(v,".10g")) if isinstance(v,float) else v


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=rounded(calculate(read("inputs.json")))
    p=ROOT/"results.json"
    if args.check:
        assert out==read("results.json")
        print("3774: odd midpoint, two neutral anchors, spectral/static work and cross-temperature force verified.")
    else:
        with p.open("x",encoding="utf-8") as f:
            f.write(json.dumps(out,indent=2,allow_nan=False)+"\n")
