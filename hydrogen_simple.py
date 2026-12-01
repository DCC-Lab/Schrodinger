# L'atome d'hydrogène, résolu numériquement de la façon la plus simple possible.
#
# C'est le même script que harmonic_well_simple.py : une matrice H = -K D2 + V,
# dont les valeurs propres sont les énergies. La seule différence est le
# potentiel, et le fait que la variable est r (la distance au noyau).
#
# Le potentiel ne dépend que de r. On sépare donc les variables :
#     psi(r, theta, phi) = R(r) Y_lm(theta, phi)
# et on pose u(r) = r R(r). L'équation pour u est une équation de Schrödinger
# à une dimension :
#     -hbar^2/2m u''(r)  +  [ -e^2 / (4 pi eps0 r) + K l(l+1) / r^2 ] u(r)  =  E u(r)
# Les angles ont disparu : il n'en reste que le terme en l(l+1), qui repousse
# l'électron loin du noyau (la « barrière centrifuge »).
#
# Unités : énergies en eV, distances en Angström.

import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import hbar, m_e, elementary_charge, epsilon_0

# hbar^2 / 2m pour un électron, converti en eV * Angström^2 (environ 3.81)
K = hbar**2 / (2 * m_e) / elementary_charge / 1e-20

# e^2 / (4 pi eps0), converti en eV * Angström (environ 14.4)
C = elementary_charge / (4 * np.pi * epsilon_0) / 1e-10

# Énergie de Rydberg, pour comparer avec la solution analytique (13.6 eV)
rydberg = C**2 / (4 * K)

# On garde seulement les points intérieurs, de r = dr à r = L - dr : u est nulle
# aux deux bouts. En r = 0 parce que u = r R et que R est finie, en r = L parce
# que la fonction d'onde y est déjà négligeable. Comme r = 0 n'est pas dans la
# grille, on ne divise jamais par zéro dans le potentiel.
L = 40.0
N = 2000
r = np.linspace(0, L, N + 2)[1:-1]
dr = r[1] - r[0]

# La dérivée seconde sous forme de matrice, exactement comme avant
D2 = (
    np.diag(-2 * np.ones(N))
    + np.diag(np.ones(N - 1), k=1)
    + np.diag(np.ones(N - 1), k=-1)
) / dr**2

print("état   E numérique [eV]   E analytique [eV]")

# Une matrice H par valeur de l : l = 0 (s), l = 1 (p), l = 2 (d)
for l in range(3):
    # Le potentiel est une matrice diagonale
    V = -C / r + K * l * (l + 1) / r**2
    H = -K * D2 + np.diag(V)

    # Valeurs propres (énergies) et vecteurs propres (fonctions u), triés
    energies, states = np.linalg.eigh(H)

    # Normalisation : l'intégrale de |u|^2 dr = 1
    states = states / np.sqrt(dr)

    # Pour un l donné, le premier état est n = l + 1 (1s, 2p, 3d)
    for n in range(l + 1, 4):
        energy = energies[n - l - 1]
        u = states[:, n - l - 1]
        name = str(n) + "spd"[l]
        print("{0:>4}   {1:16.5f}   {2:17.5f}".format(name, energy, -rydberg / n**2))

        # |u|^2 est la probabilité de trouver l'électron à la distance r
        plt.plot(r, u**2, label=f"{name}, E = {energy:.3f} eV")

plt.xlim(0, 15)
plt.xlabel(r"Distance au noyau r [$\AA$]")
plt.ylabel(r"Probabilité radiale $|u(r)|^2$ [$\AA^{-1}$]")
plt.title("Atome d'hydrogène")
plt.legend()
plt.grid()
plt.show()
