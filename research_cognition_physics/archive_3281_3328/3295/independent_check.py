"""Finite-volume shell forces, a mass-conserving Newtonian mimic, and registration tolerances."""
import argparse
import json
from math import exp, sinh
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss

HERE=Path(__file__).resolve().parent


def force_integral(r,mu,layers,charge,shifts,anisotropy,order=48):
    """Positive radial coordinate points outward; mass/charge is fixed in each layer."""
    z,w=leggauss(order)
    result=0.
    for (a,b),q,c,eps in zip(layers,charge,shifts,anisotropy):
        s=(a+b)/2+(b-a)*z/2
        radial=3*s*s*w*(b-a)/(2*(b**3-a**3))
        u=z[None,:]
        dist=np.sqrt((r-c)**2+s[:,None]**2-2*(r-c)*s[:,None]*u)
        angle=w/2*(1+eps*(3*z*z-1)/2)
        kernel=-(r-c-s[:,None]*u)*(1+mu*dist)*np.exp(-mu*dist)/dist**3
        result+=q*(radial@kernel@angle)
    return float(result)


def quad_kernel(r,mu):
    return (1+mu*r)*exp(-mu*r)/r**2


def ten_point_readout(radius,mu,order):
    """Two pentagons form five opposite pairs; their second moment is exactly isotropic."""
    az=2*np.pi*np.arange(5)/5
    one=np.c_[np.sqrt(2/3)*np.cos(az),np.sqrt(2/3)*np.sin(az),np.ones(5)/np.sqrt(3)]
    cells=np.vstack((one,-one))
    np.testing.assert_allclose(cells.T@cells/10,np.eye(3)/3,atol=3e-15)
    if order==0:
        dirs,weights=np.array([[0.,0.,1.]]),np.array([1.])
    else:
        z,w=leggauss(order)
        angle=2*np.pi*np.arange(2*order)/(2*order)
        u,phi=np.meshgrid(z,angle,indexing="ij")
        dirs=np.c_[(np.sqrt(1-u*u)*np.cos(phi)).ravel(),
                   (np.sqrt(1-u*u)*np.sin(phi)).ravel(),u.ravel()]
        weights=np.repeat(w/(4*order),2*order)
    dot=dirs@cells.T
    total=0.
    for s,q in ((1.,-1.),(2.5,1.)):
        d=np.sqrt(radius**2+s**2-2*radius*s*dot)
        total-=q*(weights@np.mean((radius-s*dot)*(1+mu*d)*np.exp(-mu*d)/d**3,axis=1))
    return float(total)


def calc():
    c=json.loads((HERE/"independent_inputs.json").read_bytes())
    mu=c["mu"]
    shells=np.array(c["shell_intervals"])
    qs=c["signed_shell_charges"]
    radii=c["readout_radii"]
    z=[0.,0.]
    def base(r):
        return force_integral(r,mu,shells,qs,z,z)
    def bent(r):
        return force_integral(r,mu,shells,qs,c["example_axial_center_shifts"],c["example_angular_P2_coeff"])
    y=np.array([base(r) for r in radii])
    # A zero-monopole pattern on the ordinary outer sphere: l=1 and l=2.
    mat=np.array([[-2/r**3,-3/r**4] for r in radii])
    moments=np.linalg.solve(mat[:2],y[:2])
    def ordinary(r):
        return -2*moments[0]/r**3-3*moments[1]/r**4
    b=c["ordinary_shell_radius"]
    amplitudes=moments*np.array([3/b,5/b**2])
    assert sum(abs(amplitudes))<c["max_common_source_modulated_mass_L1"]
    # Direct integral of the Newtonian angular pattern verifies the multipole normalization.
    u,wu=leggauss(80)
    pattern=amplitudes[0]*u+amplitudes[1]*(3*u*u-1)/2
    for r in radii:
        d=np.sqrt(r*r+b*b-2*r*b*u)
        integral=-(wu/2)@(pattern*(r-b*u)/d**3)
        np.testing.assert_allclose(integral,ordinary(r),atol=2e-14)
    g1,g2=c["probe_scalar_charges_per_inertial_mass"]
    contrast=g1-g2
    ds=c["probe_difference_calibration_halfwidth"]
    mismatch=c["probe_pair_position_mismatch"]
    drift=c["cycle_change_of_mismatch"]
    off=c["max_center_shift"]
    ang=c["max_angular_density_L1_per_shell"]
    dq=c["max_charge_amplitude_error_per_shell"]
    undo=c["raw_switched_acceleration_error_per_probe"]
    ordinary_l1=c["max_common_source_modulated_mass_L1"]
    big=c["calibrated_common_spherical_background_mass"]
    rows=[]
    for j,r in enumerate(radii):
        gap=r-shells[:,1]-off-mismatch-drift
        efield=np.exp(-mu*gap)*(1+mu*gap)/gap**2
        hess=np.exp(-mu*gap)*(2/gap**3+2*mu/gap**2+mu**2/gap)
        coeff=lambda x:sinh(mu*x)/(mu*x)
        minimum=quad_kernel(r,mu)*(coeff(shells[1,0])-coeff(shells[0,1]))
        maximum=quad_kernel(r,mu)*(coeff(shells[1,1])-coeff(shells[0,0]))
        # Purely radial profiles retain the transfer factor. Angular/dose corrections below
        # are allowed on both readings, even when they would cancel in the radial ratio.
        shape=(1+dq)*(ang*efield.sum()+off*hess.sum())+dq*efield.sum()
        newton_grad=2*ordinary_l1/gap.min()**3
        common_grad=2*big/(r-mismatch-drift)**3
        scalar_grad=(1+dq)*(1+ang)*hess.sum()
        signal_max=maximum+shape
        errors={
            "ordinary_relocation":newton_grad*(mismatch+drift)/contrast,
            "ordinary_static_pair_drift":common_grad*drift/contrast,
            "scalar_relocation":(abs(g2)+ds)*(scalar_grad*mismatch+
                                  c["scalar_abs_charge_in_either_source"]*max(hess)*drift)/contrast,
            "charge_contrast":ds*signal_max/contrast,
            "readout":2*undo/contrast}
        box=sum(errors.values())
        # Synthetic source has both scalar signal and 0.4 times the Newtonian mimic.
        raw1=g1*bent(r)+.4*ordinary(r)
        raw2=g2*bent(r+mismatch)+.4*ordinary(r+mismatch)
        read=(raw1-raw2)/contrast
        np.testing.assert_allclose(y[j],force_integral(r,mu,shells,qs,z,z,80),atol=1e-14)
        assert abs(read-bent(r))<=box
        rows.append({"r":r,"uniform_volume":y[j],"example_defects_force":bent(r),
                     "spherical_profile_force_interval":[-maximum,-minimum],
                     "extra_shape_halfwidth":shape,"ordinary_two_multipole_mimic":ordinary(r),
                     "double_material_synthetic":read,"readout_halfwidth":box,
                     "switched_errors_breakdown":errors,
                     "maximum_cycle_drift_for_null_rejection":max(0.,(minimum-shape-box+
                         errors["ordinary_static_pair_drift"])*contrast/common_grad)})
    ratio=quad_kernel(radii[1],mu)/quad_kernel(radii[0],mu)
    first,second=rows[:2]
    predicted=ratio*first["double_material_synthetic"]
    transfer_err=(ratio*(first["extra_shape_halfwidth"]+first["readout_halfwidth"])+
                  second["extra_shape_halfwidth"]+second["readout_halfwidth"])
    assert predicted+transfer_err<0
    assert abs(predicted-second["double_material_synthetic"])<transfer_err
    discrete={}
    for r in radii:
        thin=-quad_kernel(r,mu)*(np.sinh(mu*2.5)/(mu*2.5)-np.sinh(mu)/mu)
        readings=[ten_point_readout(r,mu,n) for n in (0,8,16,32)]
        assert abs(readings[-1]-thin)<1e-10
        discrete[str(r)]={"one_axis":readings[0],"rotated_128":readings[1],
                          "rotated_512":readings[2],"rotated_2048":readings[3],"uniform_thin":float(thin)}
    assert discrete["3.5"]["one_axis"]>0
    return {"outer":rows,"ten_local_cells_per_shell":discrete,
            "newton_moments":moments.tolist(),"angular_mass_coeffs":amplitudes.tolist(),
            "two_radius_calibration":{
              "near_to_far_factor":ratio,"far_center_from_near":predicted,
              "far_measured_prediction_interval":[predicted-transfer_err,predicted+transfer_err],
              "far_zero_signal_pure_ordinary_halfwidth":sum(second["switched_errors_breakdown"][k]
                   for k in ("ordinary_relocation","ordinary_static_pair_drift","readout"))}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,atol=3e-13,rtol=4e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    test=parser.parse_args().check
    data=calc()
    out=HERE/"independent_results.json"
    if test:
        compare(data,json.loads(out.read_bytes()))
        print("3295 independent: finite shells, conserved ordinary-mass mimic and material-differential tolerance passed")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
