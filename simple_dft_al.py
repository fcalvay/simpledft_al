#!/usr/bin/env python3
import numpy as np
import scipy.linalg as la
import scipy.special as sp
import matplotlib.pyplot as plt

# ============================================================
# Mini DFT ondes planes pour Al fcc
# Pseudo Ashcroft + Hartree + échange LDA + Ewald ion-ion
# ============================================================

Z = 3.0
rc = 1.15

ecut = 8.0
ngrid = 24
gmax = 5
nk = 3

mix = 0.25
maxiter = 60
tol = 1e-6

alpha_ewald = 0.9
rmax_ewald = 6
gmax_ewald = 6


def fcc_cell(a):
    return 0.5 * a * np.array([
        [0.0, 1.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0]
    ])


def reciprocal(A):
    return 2*np.pi*np.linalg.inv(A).T


def volume(A):
    return abs(np.linalg.det(A))


def make_integer_G(gmax):
    ns = []
    for i in range(-gmax, gmax+1):
        for j in range(-gmax, gmax+1):
            for k in range(-gmax, gmax+1):
                ns.append([i, j, k])
    return np.array(ns, dtype=int)


def fft_index(n):
    return tuple((n % ngrid).astype(int))


def real_to_G(f):
    return np.fft.fftn(f) / f.size


def coeffs_to_psi(C, ns, Omega):
    grid = np.zeros((ngrid, ngrid, ngrid), complex)
    for c, n in zip(C, ns):
        grid[fft_index(n)] = c
    return np.fft.ifftn(grid) * grid.size / np.sqrt(Omega)


def lda_exchange(n):
    n = np.maximum(n, 1e-14)
    ex = -0.75 * (3/np.pi)**(1/3) * n**(4/3)
    vx = -(3/np.pi)**(1/3) * n**(1/3)
    return ex, vx


def kmesh(B, nk):
    ks = []
    for i in range(nk):
        for j in range(nk):
            for k in range(nk):
                q = np.array([
                    (i + 0.5)/nk - 0.5,
                    (j + 0.5)/nk - 0.5,
                    (k + 0.5)/nk - 0.5
                ])
                ks.append(q @ B)
    return np.array(ks)


# ============================================================
# Pseudo Ashcroft
# Vps(G) = -4 pi Z cos(G rc) / (Omega G^2), G != 0
# Le terme G=0 manquant donne une correction d'énergie :
# Ecore0 = 2 pi Z^2 rc^2 / Omega
# ============================================================

def vion_G(G, Omega):
    G2 = np.dot(G, G)
    if G2 < 1e-12:
        return 0.0
    g = np.sqrt(G2)
    return -4*np.pi*Z*np.cos(g*rc)/(Omega*G2)


def empty_core_G0_correction(A):
    Omega = volume(A)
    return 2*np.pi * Z**2 * rc**2 / Omega


# ============================================================
# Ewald ion-ion avec fond compensateur
# ============================================================

def ewald_ion_ion(A, B):
    Omega = volume(A)

    Ereal = 0.0
    for i in range(-rmax_ewald, rmax_ewald+1):
        for j in range(-rmax_ewald, rmax_ewald+1):
            for k in range(-rmax_ewald, rmax_ewald+1):
                if i == 0 and j == 0 and k == 0:
                    continue
                R = i*A[0] + j*A[1] + k*A[2]
                r = np.linalg.norm(R)
                Ereal += Z**2 * sp.erfc(alpha_ewald*r) / r

    Erec = 0.0
    for i in range(-gmax_ewald, gmax_ewald+1):
        for j in range(-gmax_ewald, gmax_ewald+1):
            for k in range(-gmax_ewald, gmax_ewald+1):
                if i == 0 and j == 0 and k == 0:
                    continue
                G = i*B[0] + j*B[1] + k*B[2]
                G2 = np.dot(G, G)
                Erec += (4*np.pi/Omega) * Z**2 * np.exp(-G2/(4*alpha_ewald**2)) / G2

    Eself = -2*alpha_ewald*Z**2/np.sqrt(np.pi)

    # fond uniforme compensateur
    Eback = -np.pi * Z**2 / (2 * alpha_ewald**2 * Omega)

    return 0.5*(Ereal + Erec) + Eself + Eback


def select_basis(k, B, ns_all):
    ns = []
    Gs = []
    for n in ns_all:
        G = n @ B
        ek = 0.5*np.dot(k+G, k+G)
        if ek < ecut:
            ns.append(n)
            Gs.append(G)
    return np.array(ns, dtype=int), np.array(Gs)


def build_potential_and_energies(nr, A, B, ns_all):
    Omega = volume(A)
    dV = Omega / nr.size
    nG = real_to_G(nr)

    VH_G = np.zeros((ngrid, ngrid, ngrid), complex)
    Vion_grid = np.zeros_like(VH_G)

    EH = 0.0
    Eext = 0.0

    for n in ns_all:
        G = n @ B
        G2 = np.dot(G, G)

        if G2 < 1e-12:
            continue

        ind = fft_index(n)

        VH_G[ind] = 4*np.pi*nG[ind]/G2
        EH += abs(nG[ind])**2/G2

        vps = vion_G(G, Omega)
        Vion_grid[ind] = vps
        Eext += np.conj(nG[ind]) * vps

    EH *= 2*np.pi*Omega
    Eext = (Omega * Eext).real

    ex_r, vx_r = lda_exchange(nr)
    Vx_G = real_to_G(vx_r)
    Exc = np.sum(ex_r) * dV

    Veff_G = VH_G + Vion_grid + Vx_G

    return Veff_G, EH.real, Eext, Exc


def make_H(k, ns, Gs, Veff_G):
    m = len(ns)
    H = np.zeros((m, m), complex)

    for i in range(m):
        H[i, i] = 0.5*np.dot(k+Gs[i], k+Gs[i])

    for i in range(m):
        for j in range(m):
            dn = ns[i] - ns[j]
            H[i, j] += Veff_G[fft_index(dn)]

    return H


def run_scf(a, verbose=True):
    A = fcc_cell(a)
    B = reciprocal(A)
    Omega = volume(A)

    ns_all = make_integer_G(gmax)
    ks = kmesh(B, nk)
    wk = 1.0 / len(ks)

    Eewald = ewald_ion_ion(A, B)
    Ecore0 = empty_core_G0_correction(A)

    nr = np.ones((ngrid, ngrid, ngrid)) * Z/Omega
    Etot_old = None

    for it in range(maxiter):
        Veff_G, EH, Eext, Exc = build_potential_and_energies(nr, A, B, ns_all)

        states = []

        for k in ks:
            ns, Gs = select_basis(k, B, ns_all)
            H = make_H(k, ns, Gs, Veff_G)
            eps, vecs = la.eigh(H)

            for ib in range(len(eps)):
                states.append((eps[ib], vecs[:, ib], ns, Gs, k))

        states.sort(key=lambda x: x[0])

        nr_new = np.zeros_like(nr)
        Tkin = 0.0
        remaining = Z

        for eps, C, ns, Gs, k in states:
            occ = min(2*wk, remaining)
            if occ <= 1e-14:
                break

            psi = coeffs_to_psi(C, ns, Omega)
            nr_new += occ * abs(psi)**2

            kin = 0.0
            for c, G in zip(C, Gs):
                kin += abs(c)**2 * 0.5*np.dot(k+G, k+G)

            Tkin += occ * kin
            remaining -= occ

        nr = (1-mix)*nr + mix*nr_new

        Veff_G, EH, Eext, Exc = build_potential_and_energies(nr, A, B, ns_all)

        Etot = Tkin + EH + Eext + Exc + Eewald + Ecore0

        if verbose:
            print(
                f"it {it:3d}  "
                f"E={Etot: .10f}  "
                f"T={Tkin: .6f}  "
                f"EH={EH: .6f}  "
                f"Eext={Eext: .6f}  "
                f"Exc={Exc: .6f}  "
                f"Ewald={Eewald: .6f}  "
                f"Ecore0={Ecore0: .6f}"
            )

        if Etot_old is not None and abs(Etot - Etot_old) < tol:
            break

        Etot_old = Etot

    return Etot, nr, A, B, Veff_G


def band_structure(A, B, Veff_G, npts=25):
    points = {
        "Γ": np.array([0.0, 0.0, 0.0]),
        "X": np.array([0.0, 0.5, 0.5]),
        "W": np.array([0.25, 0.5, 0.75]),
        "L": np.array([0.5, 0.5, 0.5]),
        "K": np.array([0.375, 0.375, 0.75]),
    }

    path = ["Γ", "X", "W", "L", "Γ", "K"]
    ns_all = make_integer_G(gmax)

    xs = []
    bands = []
    xticks = []
    labels = []

    x = 0.0
    kprev = None

    for p0, p1 in zip(path[:-1], path[1:]):
        k0 = points[p0] @ B
        k1 = points[p1] @ B

        if kprev is None:
            xticks.append(x)
            labels.append(p0)

        for i in range(npts):
            t = i/(npts-1)
            k = (1-t)*k0 + t*k1

            if kprev is not None:
                x += np.linalg.norm(k-kprev)

            ns, Gs = select_basis(k, B, ns_all)
            H = make_H(k, ns, Gs, Veff_G)
            eps = la.eigvalsh(H)

            xs.append(x)
            bands.append(eps[:8])
            kprev = k

        xticks.append(x)
        labels.append(p1)

    return np.array(xs), np.array(bands), xticks, labels


if __name__ == "__main__":

    alats = np.linspace(6.5, 9.5, 7)

    energies = []
    volumes = []

    print("\nBalayage énergie-volume\n")

    for a in alats:
        print(f"\n=== a = {a:.4f} bohr ===")
        E, nr, A, B, Veff_G = run_scf(a, verbose=True)

        V = volume(A)
        energies.append(E)
        volumes.append(V)

        print(f"Résultat : a={a:.4f}  V={V:.6f}  E={E:.10f}")

    energies = np.array(energies)
    volumes = np.array(volumes)

    imin = np.argmin(energies)

    print("\nMinimum numérique")
    print(f"a_min = {alats[imin]:.6f} bohr")
    print(f"V_min = {volumes[imin]:.6f} bohr^3")
    print(f"E_min = {energies[imin]:.10f} Ha")

    plt.figure()
    plt.plot(volumes, energies, "o-")
    plt.xlabel("Volume primitif, bohr$^3$")
    plt.ylabel("Énergie totale, Ha")
    plt.title("Al fcc : énergie-volume, Ashcroft + Ewald corrigé")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("al_energy_vs_volume.png", dpi=200)

    print("\nCalcul des bandes au volume minimal\n")

    E, nr, A, B, Veff_G = run_scf(alats[imin], verbose=True)
    xs, bands, xticks, labels = band_structure(A, B, Veff_G)

    plt.figure()
    for ib in range(bands.shape[1]):
        plt.plot(xs, bands[:, ib])

    for x in xticks:
        plt.axvline(x, lw=0.5)

    plt.xticks(xticks, labels)
    plt.ylabel("Énergie KS, Ha")
    plt.title("Al fcc : structure de bandes")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("al_bands.png", dpi=200)

    plt.show()
