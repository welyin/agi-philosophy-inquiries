"""Use external ray times and directional pressure to predict an interior clock."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def run():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    u, eps = cfg["external_compactness"], cfg["deformation_amplitude"]
    b = np.sqrt(1-u)
    optical_edge, curvature = 1/b, u*(9*b*b-1)/4
    edge2 = optical_edge**2
    nodes, weights = np.polynomial.legendre.leggauss(cfg["quadrature_nodes"])
    theta, weights = np.pi*(nodes+1)/4, np.pi*weights/4

    def flight(z):
        return 2*np.arcsin(np.sqrt(curvature*(edge2-z)/(1-curvature*z)))/np.sqrt(curvature)

    def abel(z):
        # s=z+(L²-z)sin²(theta) regularizes both ends of the measured travel-time integral.
        s = z+(edge2-z)*np.sin(theta)**2
        return 2*np.sqrt(edge2-z)*sum(weights*np.cos(theta)*flight(s))

    def optical_slope(x):
        step = 0.0001
        z = x*x
        derivative = (abel(z-2*step)-8*abel(z-step)+8*abel(z+step)-abel(z+2*step))/(12*step)
        return -derivative/np.pi

    test_x = np.array([.2,.65,1.05])
    recovered = [optical_slope(x) for x in test_x]
    np.testing.assert_allclose(recovered, 1/np.sqrt(1-curvature*test_x**2), atol=2e-10,rtol=0)
    # Optical curvature is constant in this test. The homogeneous lapse equation
    # integrates once, with slope fixed by the exterior, without an interior clock.
    center_from_rays = 1/(1/b + u/(2*curvature)*(1-np.sqrt(1-curvature*edge2)))
    n0 = (3*b-1)/2
    np.testing.assert_allclose(center_from_rays,n0,atol=1e-14)

    def matter(r):
        z = np.sqrt(1-u*r*r)
        lapse = (3*b-z)/2
        B = 1/z
        y = 1+eps*(1-r*r)**4
        dy_per_r = -8*eps*(1-r*r)**3
        dy = r*dy_per_r
        ddy = dy_per_r+48*eps*r*r*(1-r*r)**2
        radial = z*z*ddy-u*r*dy
        transverse = z*z*dy_per_r
        spatial_lap = radial+2*transverse
        spacetime_lap = spatial_lap + z*u*r*dy/(2*lapse)
        grad2 = z*z*dy**2
        rho0 = 3*u/(8*np.pi)
        p0 = rho0*(z-b)/(3*b-z)
        rho = y*y*rho0+(2*y*spatial_lap-3*grad2)/(8*np.pi)
        pr = y*y*p0+(2*y*(radial-spacetime_lap)+3*grad2)/(8*np.pi)
        pt = y*y*p0+(2*y*(transverse-spacetime_lap)+3*grad2)/(8*np.pi)
        return B, lapse, y, rho, pr, pt

    def rhs(r, pair):
        B, _, _, _, pr, pt = matter(r)
        y, v = pair
        return np.array([r*B*v,4*np.pi*B*(pr-pt)/(r*y) if r>1e-10 else 0.])

    def integrate(steps):
        dr = -1/steps
        pair = np.array([1.,0.])
        for i in range(steps):
            r = 1-i/steps
            k1 = rhs(r,pair)
            k2 = rhs(r+dr/2,pair+k1*dr/2)
            k3 = rhs(r+dr/2,pair+k2*dr/2)
            k4 = rhs(r+dr,pair+k3*dr)
            pair += dr*(k1+2*k2+2*k3+k4)/6
        return pair[0]

    inferred = [integrate(n) for n in (cfg["radial_steps"]//2,cfg["radial_steps"])]
    np.testing.assert_allclose(inferred,[1+eps]*2,atol=2e-11,rtol=0)
    def optical_receipt(x):
        # Only the synthetic issuer uses the inside source as ground truth.
        r = x*(6*b-2*np.sqrt(1-curvature*x*x))/(4+u*x*x)
        _, n_star, relative_y, _, p_r, p_t = matter(r)
        return (p_r-p_t)*(n_star/relative_y)**4

    def boundary_solution(steps):
        # The inverse reader consumes work per optical volume, not local clock data.
        dx = -optical_edge/steps
        pair = np.array([1/b,-u/2])
        def work_equation(x,state):
            slope = 1/np.sqrt(1-curvature*x*x)
            y_abs, v_abs = state
            return np.array([slope*x*v_abs,4*np.pi*slope*optical_receipt(x)*y_abs**3/x
                             if x>1e-10 else 0.])
        for i in range(steps):
            x = optical_edge*(1-i/steps)
            k1 = work_equation(x,pair)
            k2 = work_equation(x+dx/2,pair+dx*k1/2)
            k3 = work_equation(x+dx/2,pair+dx*k2/2)
            k4 = work_equation(x+dx,pair+dx*k3)
            pair += dx*(k1+2*k2+2*k3+k4)/6
        return 1/pair[0]

    work_clock = [boundary_solution(n) for n in (cfg["radial_steps"]//2,cfg["radial_steps"])]
    np.testing.assert_allclose(work_clock,n0/(1+eps),atol=2e-11,rtol=0)
    x = optical_edge*(nodes+1)/2
    # One independent, nonnegative shell weighting, chi=1-(x/L)^2.
    shape_work = 4*np.pi*np.sum((weights*2*optical_edge/np.pi)*x*x
                            *(1-(x/optical_edge)**2)*optical_receipt(x)/np.sqrt(1-curvature*x*x))
    clock_sites = np.array([.35,1.,.7])
    z_s = np.sqrt(1-curvature*clock_sites**2)
    physical_r = clock_sites*(6*b-2*z_s)/(4+u*clock_sites**2)
    received_rates = (3*b-np.sqrt(1-u*physical_r**2))/2
    weight = (z_s[2]-z_s[0])/(z_s[1]-z_s[0])
    local_ratio = received_rates[1]/received_rates[0]
    predicted_ratio = 1/(1-weight+weight/local_ratio)
    np.testing.assert_allclose(predicted_ratio,received_rates[2]/received_rates[0],atol=1e-14)
    r = np.linspace(0,1,2001)
    B,N,y,rho,pr,pt = matter(r)
    np.testing.assert_allclose((B/y)/(N/y),B/N,atol=1e-14)
    np.testing.assert_allclose((r/y)/(N/y),r/N,atol=1e-14)
    assert np.all(rho>np.maximum(abs(pr),abs(pt)))
    # Analytic bounds that hold between samples. 0<=r<=1 and y<=1+eps.
    # Radial minus tangential Hessian = 48*eps*z²*r²(1-r²)² + 8*u*eps*r²(1-r²)³.
    pi_bound = (1+eps)*eps*(48+8*u)/(4*np.pi)*4/27
    assert np.max(abs(pr-pt)) <= pi_bound
    A = np.pi/(1-u)*pi_bound
    assert 0<A<.25
    minimum_y = (1+np.sqrt(1-4*A))/2
    clock_bound = A/minimum_y**2
    true_clock_shift = 1/(1+eps)-1
    assert abs(true_clock_shift)<clock_bound
    return {"calibrated_optical_edge_and_curvature":[round(float(k),12) for k in (optical_edge,curvature)],
            "ray_time_chords":[[float(x),round(float(flight(x*x)),12)] for x in test_x],
            "optical_radial_factor_from_abel":[round(float(x),10) for x in recovered],
            "perfect_fluid_center_clock_from_optical_data": round(float(center_from_rays),12),
            "deformed_center_clock_from_complete_pressure": round(float(n0/inferred[-1]),12),
            "clock_from_boundary_work_per_optical_volume_two_meshes":[round(float(x),12) for x in work_clock],
            "integrated_dimensionless_shape_work_on_registered_window":round(float(shape_work),12),
            "isotropic_internal_two_clock_prediction":{
                "optical_radii":clock_sites.tolist(),
                "second_over_first_input":round(float(local_ratio),12),
                "third_over_first":round(float(predicted_ratio),12)},
            "relative_clock_shift":round(float(true_clock_shift),12),
            "relative_inverse_lapse_two_meshes":[round(float(x),12) for x in inferred],
            "sampled_minimum_dominant_energy_margin":round(float(np.min(rho-np.maximum(abs(pr),abs(pt)))),12),
            "rigorous_global_pressure_difference_bound":round(float(pi_bound),12),
            "rigorous_relative_clock_shift_upper_bound":round(float(clock_bound),12)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data = (json.dumps(run(),indent=2)+"\n").encode()
    path = HERE/"results.json"
    if parser.parse_args().check:
        if path.read_bytes()!=data:
            raise SystemExit("Changed optical data or pressure-to-clock prediction")
    else:
        path.write_bytes(data)
    print("2294",sha256(data).hexdigest()[:12])
