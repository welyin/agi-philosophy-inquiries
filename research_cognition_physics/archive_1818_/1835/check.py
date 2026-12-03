"""Two oriented transitions of the archived finite flux source pay for the same boundary."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import math
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
IN = json.loads((HERE/"inputs.json").read_bytes())
OUT = HERE/"results.json"


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=3e-11)


def number(x):
    value = round(float(x),10)
    return value if value else 0.0


def old_output(old, archived, stopped):
    """Return amplitudes in (old output rail, field m, finite battery b)."""
    loop = old["FluxLoop"](1)
    magnetic = loop.magnetic[np.ix_([loop.indices[0,m] for m in range(3)],
                                     [loop.indices[0,m] for m in range(3)])]
    alpha = old["unitary"](magnetic,math.pi/3)[:,0]
    amplitude = np.zeros((2,3,3),complex)
    for m in range(3):
        i = loop.indices[0,m]
        j = int(np.argmax(abs(loop.exchange[:,i])))
        assert loop.labels[j] == (1,(m-1)%3)
        a_energy = loop.energy[i,i].real if stopped else 2
        b_energy = loop.energy[j,j].real if stopped else 2
        a, b = (alpha[m]*np.exp(-1j*math.pi*en) for en in (a_energy,b_energy))
        stored = 2-int(m!=0)
        amplitude[:,m,stored] = [(a+b)/2,(a-b)/2]
    old_record = archived[f"pulse_True_store_clock_frozen_{stopped}"][1]
    close(np.sum(abs(amplitude)**2,axis=(1,2)),old_record["plus_minus"])
    for i, density in enumerate(old_record["joint_field_store_densities"]):
        v = np.array([amplitude[i,m,2-int(m!=0)] for m in range(3)])
        close(np.outer(v,v.conj()),np.array(density["real"])+1j*np.array(density["imag"]))
    return amplitude


def contact(old, w, v):
    up = np.zeros((21,21),complex)
    up[2:7,7:9] = w
    up[2:7,14:16] = v
    coupling = IN["coupling_g"]*(up+up.conj().T)
    field_e = np.diag(np.repeat([0,1,1],7))*IN["field_gap_kappa"]
    boundary_e = np.diag(np.tile([0,0,1,1,1,1,1],3))*IN["boundary_gap_2e"]
    close(coupling@(field_e+boundary_e),(field_e+boundary_e)@coupling)
    current = 1j*(coupling@boundary_e-boundary_e@coupling)
    close(current,-1j*(coupling@field_e-field_e@coupling))
    time = math.pi/(2*math.sqrt(2)*IN["coupling_g"])
    return old["unitary"](coupling,time), coupling, current


def run_contact(amplitude, old_code, unitary, coupling):
    q = np.zeros(7,complex)
    q[:2] = old_code
    before = np.einsum("rmb,d->rmdb",amplitude,q).reshape(2,21,3)
    after = np.einsum("ji,rib->rjb",unitary,before).reshape(2,3,7,3)
    prob = abs(after)**2
    close(prob.sum(),1)
    bv = np.arange(3)
    source = np.sum(abs(amplitude)**2,axis=(0,2))
    field_e = prob[:,1:,:,:].sum()
    boundary_e = prob[:,:,2:,:].sum()
    work = np.dot(prob.sum(axis=(0,1,2)),bv)
    close(np.array([source[1:].sum(),work]),[8/9,10/9])
    close(field_e+boundary_e+work,2)
    for state in (before,after.reshape(2,21,3)):
        close(np.vdot(state,np.einsum("ji,rib->rjb",coupling,state)),0)
    return number(boundary_e), number(field_e), number(work)


def run():
    field = runpy.run_path(str(HERE/IN["field_code"]))
    archive = json.loads((HERE/IN["field_battery_archive"]).read_bytes())
    old_spin = runpy.run_path(str(HERE/IN["spin_code"]))
    pairs = runpy.run_path(str(HERE/IN["pair_code"]))["embed_pairs"](old_spin)
    w,v = [pairs[tuple(x)] for x in IN["pairs_zero_based"]]
    # Physical state is (12 singlet)(34 singlet) in the inherited logical basis.
    sing = np.array([0,1,-1,0])/math.sqrt(2)
    basis = old_spin["singlet_basis"](4)
    s = basis.conj().T@np.kron(sing,sing)
    k = w.conj().T@v
    close(k,np.outer(s,s.conj()))
    close(w@s,v@s)
    complement = np.array([-s[1].conjugate(),s[0].conjugate()])
    unitary, coupling, current = contact(field,w,v)
    # Operator-valued probabilities check all old inputs, not just the common line.
    outcome = unitary[2:7,:].conj().T@unitary[2:7,:]
    h = math.sin(math.pi/(2*math.sqrt(2)))**2
    for sign in (-1,1):
        source = np.zeros((21,2),complex)
        source[7:9,:] = np.eye(2)/math.sqrt(2)
        source[14:16,:] = sign*np.eye(2)/math.sqrt(2)
        close(source.conj().T@outcome@source, (sign+1)*k/2 + h*(np.eye(2)-k))
    archive_live = old_output(field,archive,False)
    stopped = old_output(field,archive,True)
    # Reading in the additional X-menu uses the original still-coherent rails.
    splitter = np.array([[1,1],[1,-1]])/math.sqrt(2)
    extra = np.einsum("ij,jmb->imb",splitter,stopped)
    close(np.sum(abs(extra)**2,axis=(1,2)),[.5,.5])
    cases = {"old_live_clock_unconditioned":archive_live,"old_frozen_clock_unconditioned":stopped}
    for index, sign in enumerate(("bright","dark")):
        kept = np.zeros_like(extra)
        kept[index] = extra[index]*math.sqrt(2)
        cases["same_clock_"+sign] = kept
    radar = runpy.run_path(str(HERE/IN["clock_shell_code"]))
    radar_in = json.loads((HERE/IN["clock_shell_inputs"]).read_bytes())
    s4, _, six, _, _ = radar["reconstruction"](np.array(radar_in["survey_vertices"],float))
    close(np.mean(six),1.5*s4)
    expectations = [8/9,4/9,8/9,0]
    rows = {}
    for (name,state), expected in zip(cases.items(),expectations):
        p6, ef, eb = run_contact(state,s,unitary,coupling)
        assert abs(p6-expected)<1e-9
        original_field = np.einsum("rmb,rnb->mn",state,state.conj())
        close(np.diag(original_field),[1/9,4/9,4/9])
        exc = original_field[1:,1:]/(8/9)
        ergotropy = 8/9 - (1-np.max(np.linalg.eigvalsh(original_field)))
        p_other = run_contact(state,complement,unitary,coupling)[0]
        assert abs(p_other-(8/9)*h) < 1e-9
        areas = s4+(six-s4)*expected
        rows[name] = {"P6":p6,"final_field_energy_over_kappa":ef,"old_battery_over_kappa":eb,
                      "excited_flux_coherence_real":number(exc[0,1].real),
                      "standalone_field_ergotropy_over_kappa":number(ergotropy),
                      "radar_means_by_seam":list(map(number,areas)),
                      "mean_radar_area":number(np.mean(areas)),
                      "P6_on_other_old_code":p_other}
    close(np.mean([rows["same_clock_bright"]["P6"],rows["same_clock_dark"]["P6"]]),4/9)
    currentspectrum = np.linalg.eigvalsh(current)
    close(np.max(currentspectrum), math.sqrt(2))
    # One-flux training runs keep BOTH terms of the material contact active.
    # The four phase settings and area norm are held out from these runs.
    quadratures = []
    for g1,g2,theta in [(1,1,math.pi/(2*math.sqrt(2))),
                         (1.3*np.exp(.4j),.7*np.exp(-.8j),.8)]:
        generator = np.zeros((21,21),complex)
        generator[2:7,7:9],generator[2:7,14:16] = g1*w,g2*v
        u = field["unitary"](generator+generator.conj().T,theta)
        amps = [u[2:7,7:9]@s,u[2:7,14:16]@s]
        p1,p2 = [np.vdot(a,a).real for a in amps]
        readings = []
        for phase in (0,math.pi/2,math.pi,3*math.pi/2):
            bright_amplitude = (amps[0]+np.exp(1j*phase)*amps[1])/math.sqrt(2)
            readings.append(8/9*np.vdot(bright_amplitude,bright_amplitude).real)
        visibility = math.hypot(readings[0]-readings[2],readings[1]-readings[3])
        close(visibility,2*(8/9)*math.sqrt(p1*p2))
        quadratures.append({"one_flux_ready_probabilities": list(map(number,[p1,p2])),
                            "four_held_out_P6_in_phase_order": list(map(number,readings)),
                            "held_out_quadrature_norm": number(visibility),
                            "held_out_clock_area_norm": number(visibility*s4/2)})
    # Reading m=1 versus m=2 without returning the marker dephases both
    # eraser outputs and equates their integrated physical energy transfer.
    for name in ("same_clock_bright","same_clock_dark"):
        p = 0.
        for phase in (1,-1):
            a = cases[name].copy()
            a[:,2,:] *= phase
            p += run_contact(a,s,unitary,coupling)[0]/2
        assert abs(p-4/9)<1e-9
    return {"schema":1, "source_population_all_cases":["1/9","4/9","4/9"],
            "gap_match":"kappa=2e", "singular_values_of_combined_insertions":["sqrt(2)","1","1","0"],
            "orthogonal_old_code_response_h":number(h),"old_4_area":number(s4),
            "arbitrary_complex_contact_phase_holdout":quadratures,
            "additional_X_menu_outcome_probabilities":["1/2","1/2"],"cases":rows,
            "dephased_same_clock_bright_and_dark_P6":"4/9",
            "same_clock_area_difference_averaged_over_independent_seams":number(s4*4/9),
            "scalar_current_maximum_in_units_g_kappa":"sqrt(2)"}


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    if args.check:
        if result != json.loads(OUT.read_bytes()):
            raise SystemExit("Stored results differ from the original dynamic sources.")
    else:
        OUT.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("1835 PASS",sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
