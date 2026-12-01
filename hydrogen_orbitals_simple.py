# Toutes les orbitales de l'atome d'hydrogène jusqu'à n = 4, avec leur nom
# habituel (2p x, 3d xy, 4f xyz...) et leur forme en 3D.
#
# Ce sont les trois matrices de hydrogen_angles_simple.py (phi, theta, r). Il
# manquait une chose pour distinguer 2p x de 2p y : choisir entre cos(m phi) et
# sin(m phi), qui ont le même m^2. On le fait avec une matrice de plus.
#
# Unités : énergies en eV, distances en Angström.

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from scipy.constants import hbar, m_e, elementary_charge, epsilon_0

K = hbar**2 / (2 * m_e) / elementary_charge / 1e-20  # hbar^2/2m, eV * Angström^2
C = elementary_charge / (4 * np.pi * epsilon_0) / 1e-10  # e^2/4 pi eps0, eV * Angström
rydberg = C**2 / (4 * K)  # 13.6 eV
bohr = 2 * K / C  # 0.529 Angström

n_max = 4

# Le nom des orbitales, selon l, |m| et cos ou sin
names = {
    (0, 0, "cos"): "",
    (1, 0, "cos"): "z",
    (1, 1, "cos"): "x",
    (1, 1, "sin"): "y",
    (2, 0, "cos"): "z²",
    (2, 1, "cos"): "xz",
    (2, 1, "sin"): "yz",
    (2, 2, "cos"): "x²−y²",
    (2, 2, "sin"): "xy",
    (3, 0, "cos"): "z³",
    (3, 1, "cos"): "xz²",
    (3, 1, "sin"): "yz²",
    (3, 2, "cos"): "z(x²−y²)",
    (3, 2, "sin"): "xyz",
    (3, 3, "cos"): "x(x²−3y²)",
    (3, 3, "sin"): "y(3x²−y²)",
}

# ---------- 1. phi : m^2, et cos ou sin ----------

Nphi = 400
phi = np.arange(Nphi) * 2 * np.pi / Nphi
dphi = phi[1] - phi[0]

# Dérivée seconde périodique : un 1 dans deux coins
D2phi = (
    np.diag(-2 * np.ones(Nphi))
    + np.diag(np.ones(Nphi - 1), k=1)
    + np.diag(np.ones(Nphi - 1), k=-1)
) / dphi**2
D2phi[0, -1] = 1 / dphi**2
D2phi[-1, 0] = 1 / dphi**2

# La matrice de réflexion P remplace phi par -phi. cos(m phi) ne change pas
# (valeur propre +1), sin(m phi) change de signe (valeur propre -1).
# P commute avec D2phi : les deux matrices ont des vecteurs propres communs. En
# ajoutant un peu de P à -D2phi on ne change donc pas les vecteurs propres, mais
# on sépare cos et sin, qui avaient la même valeur propre.
P = np.eye(Nphi)[-np.arange(Nphi)]
epsilon = 0.1
values, Phi = eigh(-D2phi - epsilon * P)
Phi = Phi / np.sqrt(dphi)  # l'intégrale de Phi^2 dphi = 1

# ---------- 2. theta : l(l+1) ----------

Ntheta = 400
dtheta = np.pi / Ntheta
theta = (np.arange(Ntheta) + 0.5) * dtheta  # milieux : on évite les pôles
sin = np.sin(theta)
sin_half = np.sin(np.arange(Ntheta + 1) * dtheta)

Dtheta = (
    np.diag(-(sin_half[:-1] + sin_half[1:]))
    + np.diag(sin_half[1:-1], k=1)
    + np.diag(sin_half[1:-1], k=-1)
) / dtheta**2

# ---------- 3. r : l'énergie ----------

# La boîte doit contenir la plus grande orbitale : le rayon croît comme n^2
L = 50.0
N = 2500
r = np.linspace(0, L, N + 2)[1:-1]
dr = r[1] - r[0]

D2r = (
    np.diag(-2 * np.ones(N))
    + np.diag(np.ones(N - 1), k=1)
    + np.diag(np.ones(N - 1), k=-1)
) / dr**2

# ---------- On enchaîne les trois ----------

orbitals = []  # (n, l, i, nom, énergie, l(l+1), Phi, Theta, u)

# Dans l'ordre : |m| = 0, puis 1 (cos), 1 (sin), 2 (cos), 2 (sin)...
for i in range(2 * n_max - 1):
    m = (i + 1) // 2
    kind = "cos" if (i == 0 or i % 2 == 1) else "sin"
    parity = 1 if kind == "cos" else -1
    m2 = values[i] + epsilon * parity  # on enlève ce que P avait ajouté

    # Le signe d'un vecteur propre est arbitraire : on veut Phi > 0 au début,
    # comme cos(m phi) et sin(m phi)
    f_phi = Phi[:, i] * np.sign(Phi[1, i])

    # eigh(A, S) résout A Theta = l(l+1) S Theta
    A = -Dtheta + np.diag(m2 / sin)
    S = np.diag(sin)
    l2_values, Theta = eigh(A, S, subset_by_index=[0, n_max - 1])
    Theta = Theta / np.sqrt(dtheta)  # l'intégrale de Theta^2 sin dtheta = 1

    for l in range(m, n_max):
        l2 = l2_values[l - m]
        f_theta = Theta[:, l - m] * np.sign(Theta[0, l - m])

        H = -K * D2r + np.diag(-C / r + K * l2 / r**2)
        energies, states = eigh(H, subset_by_index=[0, n_max - 1])
        states = states / np.sqrt(dr)  # l'intégrale de u^2 dr = 1

        for n in range(l + 1, n_max + 1):
            u = states[:, n - l - 1] * np.sign(states[0, n - l - 1])
            name = f"{n}{'spdf'[l]} {names[l, m, kind]}".strip()
            orbitals.append((n, l, i, name, energies[n - l - 1], l2, f_phi, f_theta, u))

# On trie comme dans les livres : par n, puis l, puis m
orbitals.sort(key=lambda orbital: orbital[:3])

# ---------- Le tableau ----------

print("orbitale           E [eV]     exact    l(l+1)  exact   <r> [A]     exact")
for n, l, i, name, energy, l2, f_phi, f_theta, u in orbitals:
    mean_r = np.sum(u**2 * r) * dr
    exact_r = bohr * (3 * n**2 - l * (l + 1)) / 2
    print("{0:<14} {1:10.4f} {2:9.4f} {3:9.4f} {4:6d} {5:9.3f} {6:9.3f}".format(
        name, energy, -rydberg / n**2, l2, l * (l + 1), mean_r, exact_r))

# ---------- Les orbitales en 3D ----------

# On simule 3000 mesures de la position de l'électron. Comme psi = R Theta Phi,
# r, theta et phi sont indépendants : on tire chacun selon sa propre probabilité.
# La couleur est le signe de psi au point mesuré.
rng = np.random.default_rng(0)
points = 3000

for level in range(1, n_max + 1):
    chosen = [orbital for orbital in orbitals if orbital[0] == level]
    size = 2 * bohr * level**2 + 1  # la moitié de la largeur du dessin, en Angström
    fig = plt.figure(figsize=(2.6 * level + 1.5, 2.6 * level + 1.5))
    fig.suptitle(f"n = {level} : {points} mesures, boîte de ±{size:.0f} Å\nbleu : ψ > 0, rouge : ψ < 0")

    for k, (n, l, i, name, energy, l2, f_phi, f_theta, u) in enumerate(chosen):
        a = rng.choice(N, size=points, p=u**2 * dr)
        b = rng.choice(Ntheta, size=points, p=f_theta**2 * sin * dtheta)
        c = rng.choice(Nphi, size=points, p=f_phi**2 * dphi)

        x = r[a] * np.sin(theta[b]) * np.cos(phi[c])
        y = r[a] * np.sin(theta[b]) * np.sin(phi[c])
        z = r[a] * np.cos(theta[b])
        sign = np.sign(u[a] * f_theta[b] * f_phi[c])

        ax = fig.add_subplot(level, level, k + 1, projection="3d")
        near = (np.abs(x) < size) & (np.abs(y) < size) & (np.abs(z) < size)
        ax.scatter(x[near], y[near], z[near], c=sign[near], cmap="bwr_r", vmin=-1.3, vmax=1.3, s=1)
        ax.set_xlim(-size, size)
        ax.set_ylim(-size, size)
        ax.set_zlim(-size, size)
        ax.set_title(name)
        ax.set_xlabel("x", labelpad=-12)
        ax.set_ylabel("y", labelpad=-12)
        ax.set_zlabel("z", labelpad=-12)
        ax.set(xticks=[], yticks=[], zticks=[])

plt.show()
