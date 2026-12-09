from pathlib import Path
import argparse
import itertools
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def phi(x):
    return 3*(x*math.cosh(x)-math.sinh(x))/x**3


def main(n):
    i = load("independent_inputs.json")
    ref = load(i["apparatus"])
    old = load(i["force_inputs"])
    assert old["tableV"]["geraci_limit95"][-1] == i["alpha_design"]
    R, Rt = ref["source_radius_m"], ref["target_radius_m"]
    ms, mt = ref["source_mass_kg"], ref["target_mass_kg"]
    z0 = R + Rt + ref["example_surface_gap_m"]
    a, scale = i["patch_radius_m"], i["lambda_m"]
    eps = i["local_contrast"]
    rho = ms / (4*math.pi*R**3/3)
    signs, sites = [], []
    for bits in itertools.product((0,1),repeat=3):
        sites.append(np.array([i["axes_m"][j][b] for j,b in enumerate(bits)]))
        signs.append((-1)**sum(bits))
    for j,site in enumerate(sites):
        assert np.linalg.norm(site) + a < R
        assert all(np.linalg.norm(site-other) > 2*a for other in sites[:j])
    for j in range(3):
        grouped = {}
        for site,s in zip(sites,signs):
            key=tuple(np.delete(site,j))
            grouped[key]=grouped.get(key,0)+s
        assert not any(grouped.values())
    u = ref["drive_peak_m"]
    g = ref["G_vertical_fit"]
    tg = i["alpha_design"]
    phases = np.cos(2*math.pi*np.arange(n)/n)
    # Signed mass coefficients multiply a normalized monopole potential.
    mcoef = eps*ms*(a/R)**3/7
    contrast_Y = mcoef*(phi(a/(2*scale))-phi(a/scale))
    def read(xs):
        z = z0 + u*phases
        def fz(site, charge, finite):
            dx, dy, dz = xs-site[0], -site[1], z-site[2]
            r = np.sqrt(dx*dx + dy*dy + dz*dz)
            if finite:
                term = tg*phi(Rt/scale)*(1+r/scale)*np.exp(-r/scale)
            else:
                term = 1.
            return g*mt*charge * dz*term / r**3
        def harmonic(arr):
            return -2*float(np.mean(phases*arr))*1e18
        origin = np.zeros(3)
        baseline = harmonic(fz(origin,ms,False) + fz(origin,ms*phi(R/scale),True))
        # All eight zero-total-mass concentric redistributions have zero exterior Newtonian field.
        perturb = harmonic(sum(s*fz(v,contrast_Y,True) for s,v in zip(signs,sites)))
        return baseline,perturb
    a0,p0 = read(0)
    a1,p1 = read(i["offaxis_m"])
    ref_amp = load(i["calibration"])["axial_fit_calibration_aN"]
    # Avoid subtraction of near-equal normalized forces.
    dcal = ref_amp * 2*(p1*a0-a1*p0)/((a0+p0)*(a0-p0))
    def ray(site,direction):
        total = 0
        for pos,sgn in zip(sites,signs):
            offset = pos-site
            dist = np.linalg.norm(offset-np.dot(direction,offset)*direction)
            length = lambda rad: 2*math.sqrt(max(0.,rad*rad-dist*dist))
            total += sgn*(8*length(a/2)-length(a))
        return 2*eps*rho/7*total
    direction = np.array(i["oblique_ray_unit_proportional"],dtype=float)
    direction /= np.linalg.norm(direction)
    diffs = [ray(site,direction) for site in sites]
    assert max(abs(ray(site,dr)) for site in sites for dr in np.eye(3)) < 1e-10
    return dict(source_mean_density_kg_m3=rho, patch_radius_um=a*1e6,
        axial_difference_aN=2*p0, uncalibrated_offaxis_difference_aN=2*p1,
        after_axial_calibration_offaxis_difference_aN=dcal,
        axial_uniform_aN=a0, offaxis_uniform_aN=a1,
        max_oblique_center_ray_column_difference_kg_m2=max(map(abs,diffs)),
        selected_ray_center_index=0,selected_ray_center_m=sites[0].tolist(),
        signed_projected_density_differences_along_8_rays_kg_m2=diffs)


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=1e-15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    fine = main(512)
    assert close(fine,main(128))
    out=ROOT/"independent_results.json"
    if args.check:
        assert close(fine,json.loads(out.read_text(encoding="utf8")))
        print("3844 independent projection nulls and finite-range comparison verified")
    else:
        out.write_text(json.dumps(fine,indent=2)+"\n",encoding="utf8")
