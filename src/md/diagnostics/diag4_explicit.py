
import argparse

import numpy as np

import openmm as mm

from openmm import app, unit



ap = argparse.ArgumentParser()

ap.add_argument("pdb")

ap.add_argument("--dt-fs", type=float, default=4.0)

ap.add_argument("--steps", type=int, default=2500)

a = ap.parse_args()



pdb = app.PDBFile(a.pdb)

ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")

system = ff.createSystem(pdb.topology, nonbondedMethod=app.PME, nonbondedCutoff=1.0 * unit.nanometer,

                         constraints=app.HBonds, hydrogenMass=1.5 * unit.amu)

SOLV = {"HOH", "WAT", "NA", "CL", "Na+", "Cl-"}

f = mm.CustomExternalForce("0.5*k*periodicdistance(x,y,z,x0,y0,z0)^2")

f.addGlobalParameter("k", 0.0)

for n in ("x0", "y0", "z0"):

    f.addPerParticleParameter(n)

xyz = np.array(pdb.positions.value_in_unit(unit.nanometer))

for at in pdb.topology.atoms():

    if at.residue.name not in SOLV and at.element is not None and at.element.symbol != "H":

        f.addParticle(at.index, [float(v) for v in xyz[at.index]])

f.setForceGroup(1)

system.addForce(f)

b = mm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25)

system.addForce(b)

b.setFrequency(0)



integ = mm.LangevinMiddleIntegrator(50 * unit.kelvin, 1.0 / unit.picosecond, a.dt_fs / 1000.0 * unit.picosecond)

integ.setRandomNumberSeed(1)

sim = app.Simulation(pdb.topology, system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})

sim.context.setPositions(pdb.positions)

sim.context.setParameter("k", 1000.0)



def energies():

    tot = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    res = sim.context.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    return tot, res



print(f"periodicdistance restraint | dt {a.dt_fs} fs | restrained minimization like the real script", flush=True)

tot, res = energies()

print(f"before minimization: PE {tot:.0f}, restraint energy {res:.2f} kJ/mol (should be about 0)", flush=True)

sim.minimizeEnergy(maxIterations=2000)

tot, res = energies()

print(f"after minimization: PE {tot:.0f}, restraint energy {res:.1f} kJ/mol", flush=True)

sim.context.setVelocitiesToTemperature(50 * unit.kelvin, 1)

ok = True

for T in np.linspace(50, 300, 8):

    integ.setTemperature(float(T) * unit.kelvin)

    try:

        sim.step(a.steps)

    except Exception as e:

        print(f"RESULT: crashed at {T:.0f} K: {e}", flush=True)

        ok = False

        break

    tot, res = energies()

    print(f"{T:5.0f} K stage done: PE {tot:.0f}, restraint energy {res:.1f}", flush=True)

    if np.isnan(tot):

        print(f"RESULT: energy is NaN at {T:.0f} K", flush=True)

        ok = False

        break

if ok:

    print("RESULT: heating finished, no NaN", flush=True)

