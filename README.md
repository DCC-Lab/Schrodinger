# Schrodinger
This Python code is in support of the GPH-3004 Quantum Mechanics class for Engineers.

Daniel Côté dccote@cervo.ulaval.ca

## Getting started

 A set of classes to solve the Schrödinger equation for various potentials.

 Use `pip install -r requirements.txt` to install the required packages.



## What is this?

### Start here: the simple scripts

Linear scripts, read from top to bottom: no classes, no functions, only numpy, scipy and matplotlib. Each one writes the Hamiltonian as an explicit matrix (second derivative with 1, -2, 1 on three diagonals, potential on the diagonal) and takes its eigenvectors. Comments are in French, for the students of GPH-3004.

1. `infinite_well_simple.py`: the infinite well. The walls are imposed by keeping only the interior points.
2. `harmonic_well_simple.py`: the same script with a harmonic potential added on the diagonal.
3. `hydrogen_simple.py`: the radial equation of hydrogen for u = rR, one matrix per value of l.
4. `hydrogen_angles_simple.py`: phi and theta are also solved with matrices (periodic second derivative for phi, generalized eigenvalue problem for theta), then chained with the radial equation.
5. `hydrogen_orbitals_simple.py`: all the orbitals up to n = 4, with their names (2p x, 3d xy, ...). A reflection matrix phi -> -phi separates cos(m phi) from sin(m phi). Prints energies, l(l+1) and <r> next to the exact values, and draws each level as a cloud of simulated position measurements.

They are tested in `testsimple.py`, which runs each script and compares its results with the analytical ones.

### The classes


1. `schrodinger.py`: classes to solve the schrodinger equation in various potentials. Several potentials are already programmed:

   1. Infinite well
   2. Finite well
   3. Harmonic potential
   4. Half-harmonic potential

2. `bells_inequalities.py` : Following Chapter 4 in McIntyre, an implementation of what the results would be in a Bell's experiment with entangled particles.  The code will produce the results as would be expected if Einstein-Podolsky-Rosen were correct and hidden variables exist, or if the current mathematical formalism with the Copenhagen interation is sufficient to explain the results.

   1. The code will produce two sets of correlations which are different : never better than 44.4% with EPR, and 50% with QM.  Only an experiment can decide.
   2. Experiments were performed and showed that QM is correct.

3. `deriveintegrate.py `: Differential operators can be represented by matrices.  In suggests that integral operators can alos be represented as the inverse of differential operators.  What may come as a surprise is that the definition of an operator does not set its representation unambiguously: we must also consider the domain of application, which includes the boundary conditions of the vectors.

   Simple cases are described to demonstrate this.

4. `testschrodinger.py` because we always test our code.

5. `schrodinger_nd.py`: the same matrix strategy in 2D and 3D. The wavefunction on a grid is flattened into one long vector, and the Laplacian is built from the 1D second derivative with Kronecker products: `D2x ⊗ Iy + Ix ⊗ D2y` in 2D, three such terms in 3D. Potentials: infinite and finite box, disk or sphere, harmonic, Coulomb and soft Coulomb (hydrogen atom). Tested in `testschrodinger_nd.py` against the analytical energies.

   ```python
   from schrodinger_nd import *

   grid = Grid.cube(half_width=6, n=241, ndim=2)   # ndim=3 for a cube: keep n near 61
   h = HamiltonianND(PotentialND.infinite_well(grid, widths=10))
   energies, states = h.eigenstates(k=6)
   h.show_eigenstates(k=6)
   ```

6. `schrodinger_gpu.py`: the same Hamiltonian without storing the matrix, with PyTorch, on the CPU or the GPU (`mps` on a Mac, `cuda`). It is the fast solver for large 3D grids and the Coulomb potential: the hydrogen atom on 128^3 points in 14 s on the CPU, 6 s on the GPU. Needs `pip install torch`.

   ```python
   grid = Grid.cube(half_width=10, n=128, ndim=3)   # even n: no grid point on the nucleus
   h = HamiltonianND(PotentialND.coulomb(grid))
   energies, states = h.eigenstates(k=5, method="torch")   # device="mps" for the GPU
   ```

7. `visualize_nd.py`: writes a web page with the 2D states as surfaces and the 3D states as isosurfaces, to rotate in a browser. Needs `pip install plotly scikit-image`.





