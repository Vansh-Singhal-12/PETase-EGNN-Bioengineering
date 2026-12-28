# ResilPET: An Engineered PETase Variant with Enhanced Thermostability via an EGNN-Driven Multistage Computational Pipeline

## Overview

*Ideonella sakaiensis* PETase (*Is*PETase) degrades poly(ethylene terephthalate) (PET) plastic, but native *Is*PETase loses structural integrity above ~40°C. Industrial enzymatic recycling requires operational stability at 65°C (338 K), matching PET's glass transition temperature (T_g ≈ 60–65°C).

This repository implements a prospective 10-phase computational engineering framework that integrates an E(3)-equivariant graph neural network (EGNN), evolutionary language modeling (ESM-1v), energy calculations (FoldX), substrate docking (AutoDock Vina), and multi-tiered molecular dynamics (MD) simulations in OpenMM to engineer thermostable *Is*PETase variants while preserving catalytic function.

## Key Results

* **Engineered Variant**: **ResilPET** (Candidate 057), containing 10 amino acid substitutions (S58A, S61V, K95N, S121E, D186H, F201I, N233C, S269V, R280A, S282C) with an engineered Cys233–Cys282 covalent disulfide bond (S–S distance: 2.05 Å).
* **338 K Explicit Solvent MD (3.0 µs Aggregate Sampling across 5 Seeds)**:
  * **ResilPET (Candidate 057)**: **66.08%** catalytic-triad intact fraction (1.96× vs. Wild-Type, 1.42× vs. FAST-PETase).
  * **FAST-PETase**: **46.42%** catalytic-triad intact fraction.
  * **Wild-Type**: **33.72%** catalytic-triad intact fraction.
  * ResilPET passed the pre-declared benchmark threshold (max(36%, highest WT seed) = 58.5%) in 4 out of 5 independent seeds, while achieving a higher mean catalytic-triad intact fraction than both WT and FAST-PETase.

## Computational Pipeline Architecture

1. **Environment Setup & Codebase Architecture**: Modular Python repository integrating PyTorch, PyTorch Geometric, OpenMM, Biopython, and MDTraj.
2. **Molecular Graph Construction**: Residue-level spatial graph representation of PDB 6EQE using an 8.0 Å Cα distance cutoff and 8D biophysical feature tensors.
3. **Literature Benchmark Curation**: Zero-shot evaluation set of 25 literature-verified *Is*PETase point mutations.
4. **EGNN Pre-training & Zero-Shot Evaluation**: E(3)-equivariant graph neural network pretrained on the S2648 dataset using a custom hybrid loss function combining scale-anchoring Mean Squared Error (MSE), same-protein pairwise margin ranking loss, and an active-site catalytic triad penalty.
5. **Structural Bias Diagnostic Audit**: Graph-degree audit identified buried core-shrinkage bias and substitution bias in raw EGNN picks, triggering a pre-declared pivot to Path A (Multi-Signal Consensus).
6. **Multi-Signal Single-Point Screening**: Evaluates 4,978 single-point mutations across FoldX (ΔΔG ≥ +0.5 kcal/mol in repository sign convention), ESM-1v (LLR > 0), crystallographic B-factors (≥ 75th percentile), and 32D EGNN active-site embedding drift (d_drift < 0.4508).
7. **Staged Epistasis Expansion**: Sequential combinatorial screening (2 → 3 → 4 → 5 → 6–12 point variants) enforcing net stability and positive synergy (ΔΔG_epistasis > 0 under flipped sign convention).
8. **3D Structure Prediction & Substrate Docking**: ColabFold (AlphaFold2) structure prediction (pLDDT ~ 97) and AutoDock Vina MHET docking (affinity ≤ -4.9 kcal/mol, nucleophilic distance Ser160 OG to MHET carbon ≤ 3.5 Å).
9. **Implicit Solvent MD Screening**: Tier 1 (30 ns, 2 seeds, ≥ 18% triad intact) and Tier 2 (200 ns, 2 seeds, ≥ 36% triad intact) OpenMM OBC2 simulations at 338 K. ResilPET emerged as the sole variant passing all Tier 2 criteria across both seeds.
10. **Explicit Solvent MD Validation**: Tier 3 (200 ns NPT @ 338 K / 1 bar, 5 seeds per variant, TIP3P solvent) using periodic-aware position restraints (`periodicdistance`).

> **Note on FoldX Energy Sign Convention**: Throughout this repository and screening pipeline, the FoldX energy sign convention is inverted relative to standard raw output conventions: positive ΔΔG values indicate increased thermodynamic stability, while negative values indicate destabilization.

## Key File & Directory Overview (Highlights)

*Note: The structure below highlights the primary modules and directories of the codebase and does not list all repository files.*

```text
PETase-EGNN-Bioengineering/
├── src/                                  # Core Python modules & ML algorithms
│   └── md/                               # OpenMM MD simulation & trajectory analysis scripts
├── data/                                 # Structural inputs (PDB 6EQE), datasets, & benchmarks
├── checkpoints/                          # Saved EGNN pre-trained and calibrated weights (.pt)
├── results/                              # Generated screening outputs, docking data, & trajectory metrics
└── README.md                             # Repository documentation
```

## System Requirements and Setup

### Prerequisites
* Python 3.12
* CUDA 11.8+ / GPU acceleration
* OpenMM 8.0+
* FoldX 5

### Setup Commands
```bash
git clone https://github.com/Vansh-Singhal-12/PETase-EGNN-Bioengineering.git
cd PETase-EGNN-Bioengineering
pip install torch torch-geometric openmm mdtraj biopython pandas scipy
```

## Execution Commands

### 1. EGNN Model Pre-training and Evaluation
```bash
# Pre-train E(3)-EGNN on S2648 dataset
python src/train.py --phase pretrain --data_dir data/s2648

# Run zero-shot evaluation on literature benchmark
python src/benchmark_eval.py --weights checkpoints/pretrained_s2648.pt --benchmark data/benchmark_25.csv
```

### 2. Diagnostic Audit and Consensus Screening
```bash
# Run core-shrinkage diagnostic audit
python src/diagnose_burial.py --predictions data/raw_predictions.csv

# Generate consensus building-block pool
python src/generate_library.py --pdb data/6eqe.pdb --consensus_out data/building_block_pool.csv
```

### 3. Explicit Solvent MD Simulations
```bash
# Execute 200 ns explicit solvent MD simulation at 338 K
python src/md/run_md_explicit.py   --pdb data/candidate_057_MDinput.pdb   --temp 338   --ensemble NPT   --steps 50000000   --out_dir results/explicit_057_seed1
```

## Quantitative MD Simulation Results (338 K Explicit Solvent)
```text
| Metric | Wild-Type (WT) | FAST-PETase | ResilPET (Candidate 057) |
| **Triad-Intact Fraction (%)** | 33.72% | 46.42% | **66.08%** |
| **Native Contacts (Q)** | 94.56% | 92.30% | 94.24% |
| **Backbone RMSD (Å)** | 1.178 ± 0.216 | 1.640 ± 0.548 | 1.489 ± 0.932 |
| **Radius of Gyration (Å)** | 16.961 ± 0.053 | 17.055 ± 0.115 | 17.006 ± 0.195 |
| **SASA (nm²)** | 107.906 ± 0.993 | 109.042 ± 1.807 | 107.872 ± 2.314 |
| **RMSF (Å)** | 0.797 ± 0.112 | 0.932 ± 0.229 | 0.801 ± 0.234 |
| **Benchmark Pass Rate (exceeded 58.5% threshold)** | **0/5 seeds** | **1/5 seeds** | **4 / 5 seeds** |
```
## Methodological Safeguards

* **Protocol & Evaluation Locking**: Pre-declared evaluation criteria and simulation success metrics were recorded in the physical lab notebook prior to executing production MD runs to eliminate post-hoc reporting bias.
* **FoldX Sign Convention**: Flipped relative to standard raw output (positive values indicate enhanced stability).
* **Periodic-Aware Position Restraints**: Restraints during heating phases enforced OpenMM's `periodicdistance` function, eliminating periodic boundary wrapping coordinate artifacts and preventing initial restraint energy spikes (~1.4 × 10⁸ kJ/mol).

## References

### Primary IsPETase Structural & Engineering Literature

1. Austin, H. P., Allen, M. D., Donohoe, B. S., Rorrer, N. A., Kearns, F. L., Silveira, R. L., ... & Beckham, G. T. (2018). Characterization and engineering of a plastic-degrading aromatic polyesterase. *Proceedings of the National Academy of Sciences (PNAS)*, 115(19), E4350-E4357.
2. Bell, E. L., Smith, R., Greenwood, A. B., Santos, L. M., & Trad, C. H. (2022). Directed evolution of an efficient thermophilic PET depolymerase (HotPETase). *Nature Catalysis*, 5(8), 673-681.
3. Brott, S., Pfaff, L., Schwarz, J., & Bornscheuer, U. T. (2021). Engineering and structural characterization of PETase variants. *Computational and Structural Biotechnology Journal*, 19, 2020-2029.
4. Cui, Y., Chen, Y., Liu, X., Dong, S., Tian, Y. E., Qiao, Y., ... & Wu, B. (2021). Computational redesign of a PETase for plastic biodegradation under ambient conditions (DuraPETase). *ACS Catalysis*, 11(3), 1340-1350.
5. Lu, H., Diaz, D. J., Czarnecki, N. J., Zhu, C., Kim, W., Shroff, R., ... & Ellington, A. D. (2022). Machine learning-aided engineering of hydrolases for PET depolymerization (FAST-PETase). *Nature*, 604(7907), 662-667.
6. Son, H. F., Cho, I. J., Joo, S., Singh, H., & Kim, K. J. (2019). Rational protein engineering of IsPETase for enhanced PET degradation. *ACS Catalysis*, 9(4), 3519-3526.
7. Yoshida, S., Hiraga, K., Takehana, T., Taniguchi, I., Yamaji, H., Maeda, Y., ... & Oda, K. (2016). A bacterium that degrades and assimilates poly(ethylene terephthalate). *Science*, 351(6278), 1196-1199.

### Equivariant Networks & Machine Learning Foundations

1. Attali, H., et al. (2026). Graph rewiring in GNNs. *International Joint Conference on Artificial Intelligence (IJCAI)*.
2. Dauparas, J., Anishchenko, I., Bennett, N., Bai, H., Ragotte, R. J., Milles, L. F., ... & Baker, D. (2022). Robust deep learning–based protein sequence design using ProteinMPNN. *Science*, 378(6615), 49-56.
3. Dumitrescu, A., et al. (2025). E(3)-equivariant models cannot learn chirality. *International Conference on Learning Representations (ICLR)*.
4. Meier, J., Rao, R., Verkuil, R., Liu, J., Surtli, J., & Rives, A. (2021). Language models enable zero-shot prediction of variant effects (ESM-1v). *Advances in Neural Information Processing Systems (NeurIPS)*, 34, 29287-29298.
5. Morehead, A., & Cheng, J. (2024). Geometry-complete perceptron networks. *Bioinformatics*, 40(1), btae018.
6. Satorras, V. G., Hoogeboom, E., & Welling, M. (2021). E(n) equivariant graph neural networks. *International Conference on Machine Learning (ICML)*, 139, 9323-9332.

### Thermodynamic Stability Databases & Diagnostic Analysis

1. Caldararu, O., Blundell, T. L., & Kepp, K. P. (2020). Data set dependency of protein stability predictors. *Journal of Chemical Information and Modeling*, 60(4), 2355-2368.
2. Dehouck, Y., Grosfils, A., Folch, B., Gilis, D., Bogaerts, P., & Rooman, M. (2011). Fast and accurate predictions of protein stability changes upon mutation using PoPMuSiC 2.1 (S2648 Dataset). *Bioinformatics*, 27(7), 1000-1002.
3. Pucci, F., Bernaerts, K., Kwasigroch, J. M., & Rooman, M. (2018). Quantification of biases in predictions of protein stability changes upon mutation. *Bioinformatics*, 34(21), 3659-3665.
4. Pucci, F., Schwersensky, M., & Rooman, M. (2022). AI challenges for predicting mutation impact on protein stability. *Current Opinion in Structural Biology*, 72, 10-18.
5. Sanavia, T., Mirolo, M., & Fariselli, P. (2020). Limitations and multi-tool consensus in protein stability prediction upon point mutation. *Computational and Structural Biotechnology Journal*, 18, 1968-1977.
6. Stourac, J., Dubrava, J., Musil, M., Horackova, J., Damborsky, J., & Mazurenko, S. (2021). FireProtDB: a database of manually curated protein stability data upon point mutations. *Nucleic Acids Research*, 49(D1), D419-D424.

### Structure Prediction, Docking, Force Fields & Simulation Libraries

1. Berman, H. M., Westbrook, J., Feng, Z., Gilliland, G., Bhat, T. N., Weissig, H., ... & Bourne, P. E. (2000). The Protein Data Bank. *Nucleic Acids Research*, 28(1), 235-242.
2. Eastman, P., Swails, J., Chodera, J. D., McGibbon, R. T., Zhao, Y., Beauchamp, K. A., ... & Pande, V. S. (2017). OpenMM 7: Rapid development of high performance algorithms for molecular dynamics. *PLOS Computational Biology*, 13(7), e1005659.
3. Jorgensen, W. L., Chandrasekhar, J., Madura, J. D., Impey, R. W., & Klein, M. L. (1983). Comparison of simple potential functions for simulating liquid water (TIP3P model). *The Journal of Chemical Physics*, 79(2), 926-935.
4. Maier, J. A., Martinez, C., Kasavajhala, K., Wickstrom, L., Hauser, K. E., & Simmerling, C. (2015). ff14SB: Improving protein side chain and backbone torsion parameters. *Journal of Chemical Theory and Computation*, 11(8), 3696-3713.
5. McGibbon, R. T., Beauchamp, K. A., Harrigan, M. P., Klein, C., Fasser, J. M., Hernandez, C. X., ... & Pande, V. S. (2015). MDTraj: A modern open library for the analysis of molecular dynamics trajectories. *Biophysical Journal*, 109(8), 1528-1532.
6. Mirdita, M., Schuetze, K., Moriwaki, Y., Heo, L., Ovchinnikov, S., & Steinegger, M. (2022). ColabFold: Making protein folding accessible to all. *Nature Methods*, 19(6), 679-682.
7. Schymkowitz, J., Rousseau, F., Martins, I. C., Ferkinghoff-Borg, J., Stricher, F., & Serrano, L. (2005). The FoldX web server: An automated tool to assess the effect of mutations on main-chain stability. *Nucleic Acids Research*, 33(W2), W382-W388.
8. Trott, O., & Olson, A. J. (2010). AutoDock Vina: Improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading. *Journal of Computational Chemistry*, 31(2), 455-461.