# L'atome d'hydrogène en trois dimensions, avec une matrice pour chaque
# variable : phi, puis theta, puis r.
#
# C'est la suite de hydrogen_simple.py, où l(l+1) était connu d'avance. Ici on
# ne suppose rien : m^2 et l(l+1) sont des valeurs propres qu'on calcule.
#
# On sépare les variables, psi(r, theta, phi) = R(r) Theta(theta) Phi(phi), ce
# qui donne trois équations aux valeurs propres, une par variable :
#
#   1. phi   :  -Phi''                                          =  m^2    Phi
#   2. theta :  -(sin Theta')' / sin  +  m^2 / sin^2 Theta      =  l(l+1) Theta
#   3. r     :  -K u''  +  [ -C/r + K l(l+1)/r^2 ] u            =  E      u
#
# avec u = r R. La valeur propre de chaque équation entre dans la suivante.
# La séparation remplace une énorme matrice 3D par trois petites matrices.
#
# Unités : énergies en eV, distances en Angström.

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from scipy.constants import hbar, m_e, elementary_charge, epsilon_0

K = hbar**2 / (2 * m_e) / elementary_charge / 1e-20  # hbar^2/2m, eV * Angström^2
C = elementary_charge / (4 * np.pi * epsilon_0) / 1e-10  # e^2/4 pi eps0, eV * Angström
rydberg = C**2 / (4 * K)  # 13.6 eV

# ---------- 1. La matrice en phi : elle donne m^2 ----------

# Il n'y a pas de murs : après un tour complet on revient au point de départ.
# Le dernier point est donc voisin du premier, ce qui ajoute un 1 dans deux
# coins de la matrice de la dérivée seconde.
Nphi = 200
phi = np.arange(Nphi) * 2 * np.pi / Nphi
dphi = phi[1] - phi[0]

D2phi = (
    np.diag(-2 * np.ones(Nphi))
    + np.diag(np.ones(Nphi - 1), k=1)
    + np.diag(np.ones(Nphi - 1), k=-1)
) / dphi**2
D2phi[0, -1] = 1 / dphi**2
D2phi[-1, 0] = 1 / dphi**2

# Valeurs propres : 0, 1, 1, 4, 4, ... Chaque m^2 non nul apparaît deux fois
# (cos m phi et sin m phi, ou n'importe quelle rotation de ces deux-là).
m2_values, Phi = eigh(-D2phi)
Phi = Phi / np.sqrt(dphi)  # l'intégrale de Phi^2 dphi = 1

# ---------- 2. La matrice en theta : elle donne l(l+1) ----------

# Les points sont au milieu des intervalles : on ne tombe jamais sur les pôles
# theta = 0 et pi, où 1/sin(theta) est infini.
Ntheta = 400
dtheta = np.pi / Ntheta
theta = (np.arange(Ntheta) + 0.5) * dtheta
sin = np.sin(theta)

# On multiplie l'équation 2 par sin(theta), pour que la matrice soit symétrique.
# La dérivée (sin Theta')' est une « pente de pentes », où chaque pente est
# multipliée par le sinus pris au demi-pas. Aux pôles ce sinus vaut zéro : c'est
# lui qui donne la condition aux limites, sans rien ajouter.
sin_half = np.sin(np.arange(Ntheta + 1) * dtheta)
Dtheta = (
    np.diag(-(sin_half[:-1] + sin_half[1:]))
    + np.diag(sin_half[1:-1], k=1)
    + np.diag(sin_half[1:-1], k=-1)
) / dtheta**2

# ---------- 3. La matrice en r : elle donne l'énergie ----------

# Exactement comme dans hydrogen_simple.py
L = 40.0
N = 2000
r = np.linspace(0, L, N + 2)[1:-1]
dr = r[1] - r[0]

D2r = (
    np.diag(-2 * np.ones(N))
    + np.diag(np.ones(N - 1), k=1)
    + np.diag(np.ones(N - 1), k=-1)
) / dr**2

# ---------- On enchaîne les trois ----------

n_max = 3
orbitals = []  # pour le graphique : (nom, Phi, Theta, u)

print(" n  l  |m|        m^2     l(l+1)   E numérique [eV]   E analytique [eV]")

# Les 5 premières solutions en phi : |m| = 0, 1, 1, 2, 2
for i in range(2 * n_max - 1):
    m2 = m2_values[i]
    m = (i + 1) // 2

    # Comme on a multiplié par sin(theta), il reste sin(theta) du côté droit :
    # A Theta = l(l+1) S Theta. eigh(A, S) résout directement cette équation.
    A = -Dtheta + np.diag(m2 / sin)
    S = np.diag(sin)
    l2_values, Theta = eigh(A, S)
    Theta = Theta / np.sqrt(dtheta)  # l'intégrale de Theta^2 sin dtheta = 1

    # Pour un m donné, la première solution est l = |m|
    for l in range(m, n_max):
        l2 = l2_values[l - m]

        H = -K * D2r + np.diag(-C / r + K * l2 / r**2)
        energies, u = eigh(H, subset_by_index=[0, n_max - 1])  # les 3 premiers états
        u = u / np.sqrt(dr)  # l'intégrale de u^2 dr = 1

        # Pour un l donné, la première solution est n = l + 1
        for n in range(l + 1, n_max + 1):
            energy = energies[n - l - 1]
            print("{0:2d} {1:2d} {2:4d} {3:10.5f} {4:10.5f}   {5:16.5f}   {6:17.5f}".format(
                n, l, m, m2, l2, energy, -rydberg / n**2))

            # On ne dessine qu'un des deux états de même |m|
            if i == 0 or i % 2 == 1:
                name = f"{n}{'spd'[l]}, |m| = {m}"
                orbitals.append((name, Phi[:, i], Theta[:, l - m], u[:, n - l - 1]))

# ---------- Les orbitales, dans un plan vertical qui contient l'axe z ----------

fig, axes = plt.subplots(2, 5, figsize=(15, 6))
for ax, (name, f_phi, f_theta, u) in zip(axes.flat, orbitals):
    # psi = R Theta Phi, avec R = u / r : un tableau (r, theta). Un point sur 5 en
    # r et un sur 3 en theta suffisent pour le dessin.
    psi = np.outer(u / r, f_theta)[::5, ::3]

    # Le plan passe par le phi où Phi est maximal ; l'autre moitié du plan est
    # un demi-tour plus loin.
    best = np.argmax(np.abs(f_phi))
    opposite = (best + Nphi // 2) % Nphi

    # L'amplitude est exagérée (racine carrée) pour voir les lobes lointains
    right = np.sign(psi * f_phi[best]) * np.sqrt(np.abs(psi * f_phi[best]))
    left = np.sign(psi * f_phi[opposite]) * np.sqrt(np.abs(psi * f_phi[opposite]))
    top = np.max(np.abs(right))

    x = np.outer(r, np.sin(theta))[::5, ::3]
    z = np.outer(r, np.cos(theta))[::5, ::3]
    ax.pcolormesh(x, z, right, cmap="RdBu", vmin=-top, vmax=top, shading="gouraud")
    ax.pcolormesh(-x, z, left, cmap="RdBu", vmin=-top, vmax=top, shading="gouraud")

    ax.set_title(name)
    ax.set_aspect("equal")
    ax.set_xlim(-15, 15)
    ax.set_ylim(-15, 15)

fig.suptitle("Orbitales de l'hydrogène (rouge : négatif, bleu : positif), en Angström")
fig.tight_layout()
plt.show()
