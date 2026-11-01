import argparse, os, sys, time
import numpy as np
import openmm as mm
from openmm import app, unit

ap = argparse.ArgumentParser()
ap.add_argument("--pdb", required=True, help="prepared protein with hydrogens (NAME_MDinput.pdb)")
ap.add_argument("--out-dir", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--ns", type=float, required=True, help="TOTAL production length in ns")
ap.add_argument("--temp", type=float, default=338.0)
ap.add_argument("--ref-temp", type=float, default=300.0)
ap.add_argument("--ensemble", choices=["npt", "nvt"], default="npt")
ap.add_argument("--pressure-bar", type=float, default=1.0)
ap.add_argument("--padding-nm", type=float, default=1.0)
ap.add_argument("--ion-molar", type=float, default=0.15)
ap.add_argument("--dt-fs", type=float, default=4.0)
ap.add_argument("--ramp-ps", type=float, default=50.0)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--report-ps", type=float, default=100.0)
ap.add_argument("--chunk-ns", type=float, default=1.0)
ap.add_argument("--equil-scale", type=float, default=1.0, help="testing only: shrink equilibration")
args = ap.parse_args()

os.makedirs(args.out_dir, exist_ok=True)
P = lambda s: os.path.join(args.out_dir, args.name + s)
dt_ps = args.dt_fs / 1000.0
steps_per_ns = int(round(1000.0 / dt_ps))
total_steps = int(round(args.ns * steps_per_ns))
SOLVENT = {"HOH", "WAT", "NA", "CL", "Na+", "Cl-"}
ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")

# ---------------- build or reload the solvated system ----------------
if os.path.exists(P("_solvated.pdb")):
    solv = app.PDBFile(P("_solvated.pdb")); topology, positions = solv.topology, solv.positions
else:
    p0 = app.PDBFile(args.pdb)
    mod = app.Modeller(p0.topology, p0.positions)
    mod.addSolvent(ff, model="tip3p", padding=args.padding_nm * unit.nanometer,
                   ionicStrength=args.ion_molar * unit.molar, neutralize=True)
    topology, positions = mod.topology, mod.positions
    with open(P("_solvated.pdb"), "w") as f:
        app.PDBFile.writeFile(topology, positions, f)
    with open(P("_settings.txt"), "w") as f:
        f.write(" ".join(sys.argv) + f"\nopenmm={mm.version.version}\n")
prot_idx = [a.index for a in topology.atoms() if a.residue.name not in SOLVENT]
n_water = sum(1 for r in topology.residues() if r.name in ("HOH", "WAT"))

system = ff.createSystem(topology, nonbondedMethod=app.PME, nonbondedCutoff=1.0 * unit.nanometer,
                         constraints=app.HBonds, hydrogenMass=1.5 * unit.amu)
restraint = mm.CustomExternalForce("0.5*k*periodicdistance(x,y,z,x0,y0,z0)^2")
restraint.addGlobalParameter("k", 0.0)
for n in ("x0", "y0", "z0"):
    restraint.addPerParticleParameter(n)
xyz0 = np.array(positions.value_in_unit(unit.nanometer))
heavy = [a.index for a in topology.atoms() if a.residue.name not in SOLVENT and a.element is not None and a.element.symbol != "H"]
for i in heavy:
    restraint.addParticle(i, [float(v) for v in xyz0[i]])
system.addForce(restraint)
barostat = mm.MonteCarloBarostat(args.pressure_bar * unit.bar, args.ref_temp * unit.kelvin, 25)
system.addForce(barostat)

chk = P(".chk"); resuming = os.path.exists(chk)
barostat.setFrequency(25 if (resuming and args.ensemble == "npt") else 0)
integrator = mm.LangevinMiddleIntegrator(50 * unit.kelvin, 1.0 / unit.picosecond, dt_ps * unit.picosecond)
integrator.setRandomNumberSeed(args.seed)
names = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
pname = next(n for n in ("CUDA", "HIP", "OpenCL", "CPU") if n in names)
props = {"Precision": "mixed"} if pname in ("CUDA", "OpenCL") else {}
sim = app.Simulation(topology, system, integrator, mm.Platform.getPlatformByName(pname), props)
print(f"Platform: {pname} | OpenMM {mm.version.version} | {topology.getNumAtoms()} atoms ({len(prot_idx)} protein, {n_water} waters) | "
      f"{args.temp} K {args.ensemble.upper()} | dt {args.dt_fs} fs | target {args.ns} ns", flush=True)

def set_k(v): sim.context.setParameter("k", v)
def set_T(T):
    integrator.setTemperature(T * unit.kelvin)
    sim.context.setParameter(mm.MonteCarloBarostat.Temperature(), T)
def barostat_on(flag):
    barostat.setFrequency(25 if flag else 0); sim.context.reinitialize(preserveState=True)
def run_steps(n): sim.step(int(max(1, round(n * args.equil_scale))))
def protein_pdb(path):
    st = sim.context.getState(getPositions=True, enforcePeriodicBox=True)
    mod = app.Modeller(topology, st.getPositions())
    mod.delete([r for r in mod.topology.residues() if r.name in SOLVENT])
    with open(path, "w") as f:
        app.PDBFile.writeFile(mod.topology, mod.positions, f)

if resuming:
    sim.loadCheckpoint(chk)
    print(f"Resuming from checkpoint at {sim.context.getState().getTime().value_in_unit(unit.nanosecond):.3f} ns", flush=True)
else:
    sim.context.setPositions(positions)
    set_k(1000.0)
    sim.minimizeEnergy(maxIterations=2000)
    sim.context.setVelocitiesToTemperature(50 * unit.kelvin, args.seed)
    print("Heating to the reference temperature at constant volume (restrained)...", flush=True)
    for T in np.linspace(50, args.ref_temp, 8):
        set_T(float(T)); run_steps(2500)
    print("NPT equilibration at the reference temperature (restraints released step by step)...", flush=True)
    barostat_on(True)
    for k in (1000.0, 100.0, 10.0):
        set_k(k); run_steps(25000)
    set_k(0.0); run_steps(25000)
    if args.ensemble == "nvt":
        barostat_on(False)
    if abs(args.temp - args.ref_temp) > 0.5:
        ramp_steps = int(round(args.ramp_ps / dt_ps)); stages = 10
        print(f"Ramping to {args.temp} K over {args.ramp_ps} ps ({args.ensemble.upper()})...", flush=True)
        for T in np.linspace(args.ref_temp, args.temp, stages + 1)[1:]:
            set_T(float(T)); run_steps(ramp_steps / stages)
    set_T(args.temp)
    protein_pdb(P("_start.pdb"))
    sim.context.setTime(0.0)
    try: sim.context.setStepCount(0)
    except AttributeError: pass
    sim.saveCheckpoint(chk)
    print("Equilibration done; production starts.", flush=True)

set_T(args.temp)
report_steps = int(round(args.report_ps / dt_ps))
sim.reporters.append(app.DCDReporter(P("_traj.dcd"), report_steps, append=resuming, atomSubset=prot_idx))
sim.reporters.append(app.StateDataReporter(P("_log.csv"), report_steps, step=True, time=True, potentialEnergy=True,
                     temperature=True, volume=True, density=True, append=resuming))
done = int(round(sim.context.getState().getTime().value_in_unit(unit.picosecond) / dt_ps))
remaining = total_steps - done
if remaining <= 0:
    print(f"Already at {done / steps_per_ns:.3f} ns (target {args.ns} ns). Raise --ns to extend.", flush=True)
else:
    chunk = int(round(args.chunk_ns * steps_per_ns)); t0 = time.time(); ran = 0
    while remaining > 0:
        n = min(chunk, remaining)
        sim.step(n); remaining -= n; ran += n
        sim.saveCheckpoint(chk + ".tmp"); os.replace(chk + ".tmp", chk)
        speed = (ran / steps_per_ns) / ((time.time() - t0) / 86400.0)
        print(f"  {(total_steps - remaining) / steps_per_ns:8.3f} / {args.ns} ns   speed {speed:7.1f} ns/day", flush=True)
protein_pdb(P("_final.pdb"))
print("Finished. Files are in", args.out_dir, flush=True)
