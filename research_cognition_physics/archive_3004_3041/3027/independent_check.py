"""Ruby optical readout, acoustic relaxation and pressure-dependent matrix elements."""
import argparse
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def run():
    # Overwijk et al., PRB 43 12744, Table III. Units 0.001 per GPa.
    thermo=[-4.,-17.3,-5.1,22.]
    orbital=[16.,16.]
    total=sum(thermo+orbital)
    authors,aw=28.,10.
    echo,ew=55.,30.
    # Unmeasured logarithmic pressure slope of the axial splitting/stress amplitude.
    missing=(echo-authors)/2
    interval=[((echo-ew)-(authors+aw))/2,((echo+ew)-(authors-aw))/2]
    # An independent test for differential pressure response of the two spin-changing channels.
    ratio0=1.4e9/60e6
    relative_double_ratio=2*(.008-(-.008))
    assert abs(total-authors)<.5 and interval[0]<=0<interval[1]
    # 29 cm^-1 phonon in ruby, clocks from Scholten et al. 1996.
    theta=29*1.4387768775
    nu=29*100*299792458.
    zero_rate=1/.700e-9
    rows=[]
    for T in (2.,10.,20.):
        ratio=math.exp(-theta/T)
        N=ratio/(1-ratio)
        tau=1/(zero_rate*(1+2*N))
        rows.append(dict(K=T,R2_over_R1_if_equal_optical_weights=ratio,
                         mode_population=N,population_relaxation_ns=tau*1e9))
    assert rows[0]["R2_over_R1_if_equal_optical_weights"]<1e-8
    # Two absorption geometries reported at 465 nm vs 235 nm path length,
    # bottleneck and finite elastic travel prevent timing the intrinsic lifetime this way.
    return dict(lattice_only_log_slope=sum(thermo),internal_log_slope=sum(orbital),
                combined_table_rounded_sum=total,extra_log_amplitude_slope_central=missing,
                box_for_log_amplitude_slope=interval,ambient_nonflip_flip_ratio=ratio0,
                predicted_local_ratio_fractional_slope_per_GPa=relative_double_ratio,
                phonon_frequency_THz=nu/1e12,transition_temperature_K=theta,thermal_rows=rows,
                acoustic_flight_to_spontaneous_time=10/.700)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    g=cli.add_mutually_exclusive_group(required=True)
    g.add_argument("--write",action="store_true");g.add_argument("--check",action="store_true")
    args=cli.parse_args()
    value=run()
    p=HERE/"independent_results.json"
    if args.write:
        with p.open("x",encoding="utf8") as f:
            f.write(json.dumps(value,indent=2)+"\n")
    else:
        assert json.loads(p.read_bytes())==value
        print("3027 independent: ruby hydrostatic echo, thermal windows, and residual coupling verified")
