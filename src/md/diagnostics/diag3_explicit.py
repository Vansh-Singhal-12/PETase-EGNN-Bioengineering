
import argparse

import numpy as np

import openmm as mm

from openmm import app, unit



ap = argparse.ArgumentParser()

ap.add_argument("pdb")

ap.add_argument("--dt-fs", type=float, default=1.0)

ap.add_argument("--steps", type=int, default=2500)

ap.add_argument("--min-iter", type=int, default=5000)

a = ap.parse_args()



pdb = app.PDBFile(a.pdb)

ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")

system = ff.createSystem(pdb.topology, nonbondedMethod=app.PME, nonbondedCutoff=1.0 * unit.nanometer,

                         constraints=app.HBonds, hydrogenMass=1.5 * unit.amu)

SOLV = {"HOH", "WAT", "NA", "CL", "Na+", "Cl-"}

f = mm.CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")

f.addGlobalParameter("k", 0.0)

for n in ("x0", "y0", "z0"):

    f.addPerParticleParameter(n)

xyz = np.array(pdb.positions.value_in_unit(unit.nanometer))

ridx = []

for at in pdb.topology.atoms():

    if at.residue.name not in SOLV and at.element is not None and at.element.symbol != "H":

        f.addParticle(at.index, [float(v) for v in xyz[at.index]])

        ridx.append(at.index)

f.setForceGroup(1)

system.addForce(f)

b = mm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25)

system.addForce(b)

b.setFrequency(0)



integ = mm.LangevinMiddleIntegrator(50 * unit.kelvin, 1.0 / unit.picosecond, a.dt_fs / 1000.0 * unit.picosecond)

integ.setRandomNumberSeed(1)

sim = app.Simulation(pdb.topology, system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})

sim.context.setPositions(pdb.positions)



def energies():

    tot = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    res = sim.context.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    return tot, res



print(f"dt {a.dt_fs} fs | minimise WITHOUT restraints first, then restrain to the minimised structure", flush=True)

sim.minimizeEnergy(maxIterations=a.min_iter)

tot, res = energies()

print(f"after unrestrained minimization: PE {tot:.0f} kJ/mol", flush=True)

pos = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)

for j, i in enumerate(ridx):

    f.setParticleParameters(j, i, [float(v) for v in pos[i]])

f.updateParametersInContext(sim.context)

sim.context.setParameter("k", 1000.0)

tot, res = energies()

print(f"restraints on (k=1000): PE {tot:.0f}, restraint energy {res:.2f} kJ/mol (should be about 0)", flush=True)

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

