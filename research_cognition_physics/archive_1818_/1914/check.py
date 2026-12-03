"""Born ISR and FSR with finite lepton masses and a reversible charge tag."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I2 = np.eye(2)
I4 = np.eye(4)
Z2 = np.zeros((2, 2))
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
G0 = np.diag([1., 1., -1., -1.])
G = np.array([G0, *(np.block([[Z2, a], [-a, Z2]]) for a in PAULI)])
GL = np.array([1, -1, -1, -1])[:, None, None] * G


def dot(a, b):
    return a[0]*b[0] - a[1:] @ b[1:]


def slash(a):
    return np.tensordot(a, GL, axes=1)


def spinors(p, m, particle):
    upper = np.sqrt(p[0]+m)*I2
    lower = np.tensordot(p[1:], PAULI, axes=1)/np.sqrt(p[0]+m)
    return np.vstack((upper, lower) if particle else (lower, upper))


def combine(electron_line, muon_line):
    return np.einsum("iab,icd->abcd", electron_line, muon_line)


def kernels(E, me, mm, mass, cg, cm, phi, test_ward=False):
    e = E/2.
    p = math.sqrt(e*e-me*me)
    p1, p2 = np.array([e,0,0,p]), np.array([e,0,0,-p])
    sg = math.sqrt(1-cg**2)
    n = np.array([sg,0,cg])
    x = np.array([-cg,0,sg])
    y = np.cross(n,x)
    photon_e = (E**2-mass**2)/(2*E)
    k = photon_e*np.r_[1.,n]
    gam = (E-photon_e)/mass
    v = -photon_e/(E-photon_e)
    q = math.sqrt((mass/2)**2-mm**2)
    transverse = q*math.sqrt(1-cm**2)*(math.cos(phi)*x+math.sin(phi)*y)

    def outgoing(sign):
        parallel = sign*q*cm
        return np.r_[gam*(mass/2+v*parallel),
                     sign*transverse+gam*(parallel+v*mass/2)*n]

    p3, p4 = outgoing(1), outgoing(-1)
    assert np.allclose(p3+p4+k, p1+p2, atol=1e-13)
    u1 = spinors(p1,me,True)
    barv2 = spinors(p2,me,False).conj().T @ G0
    baru3 = spinors(p3,mm,True).conj().T @ G0
    v4 = spinors(p4,mm,False)
    e1 = (slash(p1-k)+me*I4)/(-2*dot(p1,k))
    e2 = (slash(k-p2)+me*I4)/(-2*dot(p2,k))
    m3 = (slash(p3+k)+mm*I4)/(2*dot(p3,k))
    m4 = (-slash(p4+k)+mm*I4)/(2*dot(p4,k))
    le, lm = barv2 @ G @ u1, baru3 @ GL @ v4
    totals = np.zeros(3)
    for eps in [np.r_[0.,x], np.r_[0.,y], *([k] if test_ward else [])]:
        se = slash(eps)
        ji = barv2 @ (G @ e1 @ se + se @ e2 @ G) @ u1
        jf = baru3 @ (se @ m3 @ GL + GL @ m4 @ se) @ v4
        ai, af = combine(ji,lm)/mass**2, combine(le,jf)/E**2
        if eps is k:
            assert np.max(np.abs(ai)) < 2e-10 and np.max(np.abs(af)) < 2e-10
            continue
        totals += [np.vdot(ai,ai).real, np.vdot(af,af).real,
                   2*np.vdot(ai,af).real]
    return totals/4


def cell(config, mbin, order):
    # Uniform azimuth of the whole event cancels; dPhi3/dm contributes the factor below.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    intervals = [mbin, config["cos_theta_gamma"], config["cos_theta_mu"],
                 config["phi_folded_rad"]]
    grids = [[((a+b+x*(b-a))/2.,w*(b-a)/2.) for x,w in zip(nodes,weights)]
             for a,b in intervals]
    E, me, mm = (config[key] for key in ("sqrt_s_GeV","m_e_GeV","m_mu_GeV"))
    total = np.zeros(3)
    for sample in itertools.product(*grids):
        pars, ws = zip(*sample)
        m = pars[0]
        phase_space = m*(1.-m*m/E**2)*math.sqrt(1.-4*mm**2/m**2)
        total += math.prod(ws)*phase_space*kernels(E,me,mm,*pars)
    return total


def fit_and_predict(b,c,observed):
    two = c[:2]/observed[:2]
    slope = (two[1]-two[0])/(b[1]-b[0])
    intercept = two[0]-slope*b[0]
    return [intercept,slope,c[2]/(intercept+slope*b[2])]


def rigidity(g):
    cfg = g['rigidity_example']
    E = g['sqrt_s_GeV']
    m = sum(g['mass_bins_GeV'][2])/2
    k = (E*E-m*m)/(2*E)
    pstar = math.sqrt(m*m/4-g['m_mu_GeV']**2)
    beta = cfg['cm_to_lab_boost_z']
    gamma = 1/math.sqrt(1-beta*beta)
    phi = sum(g['phi_folded_rad'])/2
    half_energy = (E-k)/2
    tracks = np.array([[-k/2,-j*pstar*math.sin(phi),
                        gamma*(j*pstar*math.cos(phi)+beta*half_energy)] for j in [1,-1]])
    magnitudes = np.linalg.norm(tracks,axis=1)
    directions = (tracks/magnitudes[:,None]).T
    missing = np.array([-k,0.,gamma*beta*(E-k)])
    p_reco = np.linalg.lstsq(directions,missing,rcond=None)[0]
    assert np.allclose(p_reco,magnitudes)
    singular = np.linalg.svd(directions,compute_uv=False)[-1]
    assert abs(singular-math.sqrt(1-abs(directions[:,0]@directions[:,1])))<1e-13
    eps = cfg['measured_direction_error_norm']
    momentum_error = (cfg['missing_three_momentum_error_GeV']+gamma*E*eps)/singular
    pT = np.linalg.norm(tracks[:,:2],axis=1)
    # ||p_rec n_rec,T - p n_T|| <= |p_rec-p|+p eps, p<=E_lab.
    pt_rel = (momentum_error+gamma*E*eps)/pT.min()
    br = cfg['field_times_radius_relative_error']
    # If the two estimates are centred on |q|=1, these are bounds for the true value.
    return {'smallest_direction_singular_value':round(float(singular),8),
            'lab_momentum_GeV':np.round(p_reco,8).tolist(),
            'lab_pT_GeV':np.round(pT,8).tolist(),
            'unit_charge_curvature_radius_m':np.round(pT/(0.299792458*cfg['solenoid_T']),8).tolist(),
            'absolute_p_error_GeV':round(momentum_error,8),
            'q_magnitude_interval_around_unit_central_reading':
                [round((1-pt_rel)/(1+br),8),round((1+pt_rel)/(1-br),8)]}


def holdout_enclosure(b,c,observed,kerr,aerr):
    # On this box b0<b1<b2 and all c,A<0. A ratio on positive denominators
    # has its extremal values at endpoints. Treat common b's independently
    # after differencing to keep the final enclosure conservative.
    def band(v,e):
        return (v-e,v+e)

    def binary(fn, left, right):
        opts = [fn(x,y) for x in left for y in right]
        return (min(opts),max(opts))

    from operator import add, sub, mul, truediv
    bs = [band(v,kerr) for v in b]
    cs = [band(v,kerr) for v in c]
    amps = [band(v,aerr) for v in observed[:2]]
    assert max(v[1] for v in amps)<0 and bs[1][0]>bs[0][1]
    t = binary(truediv,binary(sub,bs[2],bs[0]),binary(sub,bs[1],bs[0]))
    y0,y1 = [binary(truediv,vals,amps[i]) for i,vals in enumerate(cs[:2])]
    extrapolated = binary(add,y0,binary(mul,t,binary(sub,y1,y0)))
    assert extrapolated[0]>0
    return binary(truediv,cs[2],extrapolated)


def run():
    g = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    ancestor = json.loads((HERE/g["ancestor"]).read_text(encoding="utf-8"))
    assert ancestor["old_physical_birth_router_and_first_window_replayed"]
    # A geometry-indexed (not charge-indexed) half-plane is chosen with a physical fair bit.
    for orientation,bit in itertools.product((-1,1),(0,1)):
        half = 1-2*bit
        q_selected = -orientation*half
        assert -half*q_selected == orientation
    assert sum(1-2*b for b in (0,1)) == 0
    E = g["sqrt_s_GeV"]
    for m,ca,cb,phi in [(2.5,.2,.3,.94),(4.2,-.13,.15,1.),(5.9,.21,-.23,1.18)]:
        i,f,o = kernels(E,0,0,m,ca,cb,phi,True)
        sg,sm = math.sqrt(1-ca*ca), math.sqrt(1-cb*cb)
        qed = -2*E*m*sg*sm*math.cos(phi)/(E**2*sm**2+m*m*sg**2)
        assert math.isclose(o/(i+f),qed,abs_tol=3e-13)
        mirrored = kernels(E,g["m_e_GeV"],g["m_mu_GeV"],m,ca,-cb,phi+math.pi)
        normal = kernels(E,g["m_e_GeV"],g["m_mu_GeV"],m,ca,cb,phi,True)
        assert np.allclose(mirrored, normal*[1,1,-1], rtol=2e-12,atol=2e-12)
    runs = []
    for order in g["quadrature_orders"]:
        rows = np.array([cell(g,mb,order) for mb in g["mass_bins_GeV"]])
        b,c = rows[:,1]/rows[:,0], rows[:,2]/rows[:,0]
        runs.append((b,c,c/(1+b)))
    b,c,primary = runs[-1]
    drift = np.max(np.abs(np.array(runs[-1])-np.array(runs[-2])))
    assert drift < 0.0003 and np.all(np.diff(b)>0)
    r,eta = (g["alternative"][key] for key in ("r","eta"))
    alt = eta*r*c/(1+r*r*b)
    alt_i,alt_s,pred = fit_and_predict(b,c,alt)
    assert math.isclose(alt_s/alt_i,r*r,rel_tol=1e-10)
    assert math.isclose(1/(alt_i*alt_s),eta*eta,rel_tol=1e-10)
    assert abs(pred-alt[-1])<1e-13
    limits = holdout_enclosure(b,c,alt,g['proposed_absolute_kernel_error'],
                               g['proposed_absolute_training_error'])
    assert limits[0]<alt[-1]<limits[1]<0
    mix = (b[2]-b[0])/(b[1]-b[0])
    assert abs(c[2]/primary[2] - ((1-mix)*c[0]/primary[0]+mix*c[1]/primary[1]))<1e-13
    # Last cell competing environment can mark the emission sector without changing either earlier cell.
    assert np.all(np.abs(c) <= 2*np.sqrt(b)+1e-12)
    def rounded(arr):
        return np.round(arr,9).tolist()
    data = g["babar"]
    div = [v/e for v,e in (data["table_I_difference_forward_backward_1p5_to_4"],
                            data["table_I_difference_forward_backward_4_to_7"])]
    low, high = (data['table_I_difference_forward_backward_1p5_to_4'],
                 data['table_I_difference_forward_backward_4_to_7'])
    return {"absolute_born_kernel_units":"ratios; common electric coupling, flux and phase-space constants cancel",
            "FSR_over_ISR_b":rounded(b),"two_Re_IF_over_ISR_c":rounded(c),
            "physical_QED_charge_asymmetry":rounded(primary),"alternative_charge_asymmetry":rounded(alt),
            "rescaled_inverse_prediction_weights":rounded([1-mix,mix]),
            "alternative_recovered_abs_charge_multiplier":round(math.sqrt(alt_s/alt_i),9),
            "alternative_recovered_abs_real_visibility":round(1/math.sqrt(alt_i*alt_s),9),
            "example_third_asymmetry_with_training_and_kernel_budgets":rounded(limits),
            "conditional_high_bin_odd_if_dephased":0,
            "maximum_which_sector_guess_probability_from_each_QED_asymmetry":
                rounded((1+np.sqrt(1-primary**2))/2),
            "calibrated_kernel_max_change_last_two_orders":round(float(drift),10),
            "reference_Jpsi_twice_printed_width":rounded([data["Jpsi_A0"][0]+s*2*data["Jpsi_A0"][1] for s in (-1,1)]),
            "data_minus_MC_forward_minus_backward_in_printed_stat_widths":rounded(div),
            "success_flag_independent_of_arm_if_return_slots":g["recovery_slots"],
            "gap_between_two_stat_width_boxes_for_common_FB_residual":round(low[0]-2*low[1]-high[0]-2*high[1],8),
            "same_event_magnetic_and_kinematic_reference":rigidity(g),
            "delivery_probability_conditional_good_event":1-2**(-g["recovery_slots"])}


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    options = parser.parse_args()
    result = run()
    dest = HERE/"results.json"
    if options.check:
        assert json.loads(dest.read_text(encoding="utf-8")) == result, "Stored results differ"
    else:
        dest.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("1914",hashlib.sha256(dest.read_bytes()).hexdigest()[:12])
