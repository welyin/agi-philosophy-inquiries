"""Kepler forcing and two-frequency dissipative quadrupole response of Io."""
from pathlib import Path
import argparse
import cmath
import json
import math

HERE = Path(__file__).resolve().parent


def coefficients(e, mesh):
    # Integrate over eccentric anomaly; mean-anomaly Jacobian cancels one inverse radius.
    out = []
    for h in (1,2):
        samples = []
        for i in range(mesh):
            E = 2*math.pi*(i+0.5)/mesh
            M = E-e*math.sin(E)
            samples.append(math.cos(h*M)/(1-e*math.cos(E))**2)
        out.append(2*math.fsum(samples)/mesh)
    return out


def debye(real, loss, x):
    delta = loss*(1+x*x)/x
    instant = real-loss/x
    assert instant >= 0 and delta > 0
    return instant,delta


def calculate(c):
    p,o = c["joint_solution"],c["orbit"]
    omega = 2*math.pi/(86400*o["period_days"])
    R = p["gravity_R_km"]
    shape = .5*o["GM_J_km3_s2"]/o["GM_Io_km3_s2"]*(R/o["a_km"])**3
    mass = o["GM_Io_km3_s2"]*1e9/c["G_SI"]
    moment_scale = mass*(R*1000)**2
    datasets = [coefficients(o["e"],size) for size in c["quadrature"]]
    a1,a2 = datasets[-1]
    assert max(abs(x-y) for x,y in zip(datasets[0],datasets[-1])) < 1e-14
    r,d = p["Re"],p["loss"]
    phase = math.atan2(d,r)
    out = {"forcing_fourier_amplitudes":datasets[-1],"forcing_ratio":a2/a1,
           "complex_lag_degrees":math.degrees(phase),"equivalent_time_seconds":phase/omega,
           "Q_based_time_seconds":math.atan(1/p["Q"])/omega,
           "J2_inphase_n":shape*a1*r,"J2_lag_quadrature_n":shape*a1*d,
           "quadrupole_quadrature_n_kg_m2":moment_scale*shape*a1*d,
           "relaxation_J2_quadrature_2n_range_center":[shape*a2*d*j for j in (.5,2.)],
           "relaxation_J2_quadrature_2n_range_loss_1s_box":
                [shape*a2*(d-p["loss_1s"])*.5,shape*a2*(d+p["loss_1s"])*2],
           "explicit_relaxations":{}}
    def encode(k):
        return {"real":k.real,"loss":-k.imag,"zonal_quadrature":shape*a2*(-k.imag),
                "axial_moment_quadrature_kg_m2":shape*a2*(-k.imag)*moment_scale}
    for x in c["Debye_n_tau"]:
        kinf,delta = debye(r,d,x)
        k = lambda u:kinf+delta/(1+1j*x*u)
        assert abs(k(1)-(r-1j*d))<1e-14
        out["explicit_relaxations"][str(x)] = {
            "instantaneous":kinf,"static":kinf+delta,"at_2n":encode(k(2))}
    sec = c["oscillator"]
    def osc(u):
        return sec["strength"]/(sec["resonance_n"]**2-u*u+1j*sec["width_over_n"]*u)
    resid = r-1j*d-osc(1)
    x = sec["compensation_n_tau"]
    kinf,delta = debye(resid.real,-resid.imag,x)
    k = lambda u:kinf+delta/(1+1j*x*u)+osc(u)
    assert abs(k(1)-(r-1j*d))<1e-14 and -k(2).imag>2*d
    out["positive_damped_resonance_2n"] = encode(k(2))
    choice = [row["at_2n"]["zonal_quadrature"] for row in out["explicit_relaxations"].values()]
    out["common_halfwidth_below_to_separate_centers"] = abs(choice[0]-choice[1])/2
    out["mean_to_paper_R_Love_factor_for_same_dimensional_response"]=(o["mean_R_km"]/R)**5
    return out


def same(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(same(v,y[k]) for k,v in x.items())
    if isinstance(x,list):
        return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-20)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args = ap.parse_args()
    result = calculate(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8")))
    path = HERE/"independent_results.json"
    if args.check:
        assert same(result,json.loads(path.read_text(encoding="utf8")))
        print("3794 Io zonal quadrature, matched dispersive and resonant loads reproduced")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
