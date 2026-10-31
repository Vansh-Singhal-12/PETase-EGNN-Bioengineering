
import argparse

import numpy as np

import openmm as mm

from openmm import app, unit



ap = argparse.ArgumentParser()

ap.add_argument("pdb")

ap.add_argument("--platform", default="CUDA")

ap.add_argument("--hmr", action="store_true")

ap.add_argument("--restraint", action="store_true")

ap.add_argument("--barostat", action="store_true")

ap.add_argument("--mixed", action="store_true")

ap.add_argument("--dt-fs", type=float, default=1.0)

ap.add_argument("--steps", type=int, default=3000)

a = ap.parse_args()



pdb = app.PDBFile(a.pdb)

ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")

kw = dict(hydrogenMass=1.5 * unit.amu) if a.hmr else {}

system = ff.createSystem(pdb.topology, nonbondedMethod=app.PME, nonbondedCutoff=1.0 * unit.nanometer,

                         constraints=app.HBonds, **kw)

SOLV = {"HOH", "WAT", "NA", "CL", "Na+", "Cl-"}

if a.restraint:

    f = mm.CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")

    f.addGlobalParameter("k", 0.0)

    for n in ("x0", "y0", "z0"):

        f.addPerParticleParameter(n)

    xyz = np.array(pdb.positions.value_in_unit(unit.nanometer))

    for at in pdb.topology.atoms():

        if at.residue.name not in SOLV and at.element is not None and at.element.symbol != "H":

            f.addParticle(at.index, [float(v) for v in xyz[at.index]])

    system.addForce(f)

if a.barostat:

    b = mm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25)

    system.addForce(b)

    b.setFrequency(0)



integ = mm.LangevinMiddleIntegrator(50 * unit.kelvin, 1.0 / unit.picosecond, a.dt_fs / 1000.0 * unit.picosecond)

integ.setRandomNumberSeed(1)

props = {"Precision": "mixed"} if (a.mixed and a.platform in ("CUDA", "OpenCL")) else {}

sim = app.Simulation(pdb.topology, system, integ, mm.Platform.getPlatformByName(a.platform), props)

sim.context.setPositions(pdb.positions)

if a.restraint:

    sim.context.setParameter("k", 1000.0)

print(f"platform {a.platform} | hmr {a.hmr} | restraint {a.restraint} | barostat {a.barostat} | mixed {a.mixed} | dt {a.dt_fs} fs", flush=True)

sim.minimizeEnergy(maxIterations=2000)

st = sim.context.getState(getEnergy=True)

print("after minimization: PE", round(st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)), "kJ/mol", flush=True)

sim.context.setVelocitiesToTemperature(50 * unit.kelvin, 1)

done = 0

try:

    while done < a.steps:

        sim.step(100)

        done += 100

        if done % 500 == 0:

            st = sim.context.getState(getEnergy=True)

            print(f"step {done}: PE {round(st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))} kJ/mol", flush=True)

    print("RESULT: no NaN", flush=True)

except Exception as e:

    print(f"RESULT: crashed between step {done} and {done + 100}: {e}", flush=True)

