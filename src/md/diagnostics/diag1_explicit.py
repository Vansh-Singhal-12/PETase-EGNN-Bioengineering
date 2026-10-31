
import sys

import numpy as np

import openmm as mm

from openmm import app, unit



pdb = app.PDBFile(sys.argv[1])

plat = sys.argv[2]

hmr = sys.argv[3] == "hmr"

kw = dict(hydrogenMass=1.5 * unit.amu) if hmr else {}

ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")

system = ff.createSystem(pdb.topology, nonbondedMethod=app.PME, nonbondedCutoff=1.0 * unit.nanometer,

                         constraints=app.HBonds, **kw)

integ = mm.LangevinMiddleIntegrator(50 * unit.kelvin, 1.0 / unit.picosecond, 0.001 * unit.picosecond)

sim = app.Simulation(pdb.topology, system, integ, mm.Platform.getPlatformByName(plat))

sim.context.setPositions(pdb.positions)

atoms = list(pdb.topology.atoms())



def report(label):

    st = sim.context.getState(getEnergy=True, getForces=True)

    f = st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)

    mag = np.linalg.norm(f, axis=1)

    i = int(np.nanargmax(mag))

    a = atoms[i]

    print(f"{label}: PE {st.getPotentialEnergy()}, max force {mag[i]:.0f} kJ/mol/nm on atom {i} ({a.residue.name} {a.residue.id} {a.name})", flush=True)



print(f"platform {plat}, HMR {hmr}, {len(atoms)} atoms", flush=True)

report("start")

sim.minimizeEnergy(maxIterations=5000)

report("after minimization")

sim.context.setVelocitiesToTemperature(50 * unit.kelvin, 1)

try:

    for k in range(5):

        sim.step(100)

        report(f"after {100 * (k + 1)} steps")

    print("RESULT: no NaN", flush=True)

except Exception as e:

    print("RESULT: crashed:", e, flush=True)

