"""Electric transition dipoles and oscillator strengths from one-particle
transition densities, whatever method supplied them.

    mu^n = sum_pq <p|r|q> gamma^0n_pq,    f_n = (2/3) omega_n |mu^n|^2

gamma^0n_pq = <Psi_0|a^dag_p a_q|n> is the CHARGE transition density (alpha
plus beta) in the molecular orbitals C; the electron's charge is left out, so
mu is the moment of the density, as `BSE.solve.oscillator_strengths` returns
it for Casida vectors (whose density is sqrt 2 (X + Y) on the
occupied-virtual block). Length gauge; the origin is fixed at zero only for
definiteness, a transition moment being origin-independent.
"""
import numpy as np

from src.Base.numerics.constants import BIORTHOGONAL_SIGN_TOL
from src.properties import spin_orbit


def dipole_mo(mol, C):
    """(3, nmo, nmo) <p|r|q> of the orbitals C, origin at zero."""
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        ao = mol.intor_symmetric('int1e_r', comp=3)
    C = np.asarray(C, float)
    return np.einsum('xmn,mp,nq->xpq', ao, C, C, optimize=True)


def transition_dipoles(mol, C, gammas):
    """(n, 3) mu^n of the charge transition densities `gammas` (each
    (nmo, nmo) in the orbitals C)."""
    r = dipole_mo(mol, C)
    return np.array([np.einsum('xpq,pq->x', r, np.asarray(g, float))
                     for g in gammas]).reshape(-1, 3)


def oscillator_strengths(omega, dipoles):
    """(n,) f_n = (2/3) omega_n |mu^n|^2, omega in Hartree."""
    dipoles = np.asarray(dipoles, float).reshape(-1, 3)
    return (2.0 / 3.0) * np.asarray(omega, float) * np.einsum('nx,nx->n', dipoles,
                                                              dipoles)


def spectrum_properties(spectrum, n_states, *, numerics, soc_table=True):
    """The rate layer's ingredients of one geometry from a spectrum that
    supplies transition densities -- any object with `mol`, `mf`, `omega`
    ({'singlet', 'triplet'}: (n,) Hartree), `flags` (its named numerical
    flags, a list) and `transition_densities(pairs)` -> {(bra, ket):
    (charge, spin)} in the MO basis of mf (bra ('ground', 0) or
    ('singlet', i), ket (spin, k)), as `gradients.adc.ee_spectrum`'s, all
    pairs asked in one call:

        socme   (n_states + 1, n_states) |<S_I|H_SO|T_J>|, row 0 the ground
                state (`spin_orbit.socme_table_from_densities`)
        dipole  (n_states, 3) <0|r|S_I>; f_osc (n_states,) their oscillator
                strengths
        h_mo    the spin-orbit operator in the MO basis, the one `numerics`
                declares; soc_term its declaration
                (`spin_orbit.declared_operator`)
        flags   the spectrum's flags, for the record (empty when clean)

    A biorthogonal spectrum (`biorthogonal = True`: CC2, `gradients.cc2.cc2_spectrum`) has <m|X|n> != <n|X|m>^*;
    it supplies both elements and every |V|^2 is the symmetrized product V_mn V_nm (`symmetrized_elements`).

    soc_table=False: the dipoles and oscillator strengths alone, from the ground-state transition densities;
    socme, h_mo and soc_term None (a geometry whose spin-orbit table no rate reads, R0's). A biorthogonal
    spectrum takes the full pass either way.
    """
    if not soc_table and not getattr(spectrum, 'biorthogonal', False):
        ground, singlets = ('ground', 0), [('singlet', i) for i in range(n_states)]
        gam = spectrum.transition_densities([(ground, s) for s in singlets])
        dipole = transition_dipoles(spectrum.mol, spectrum.mf.mo_coeff,
                                    [gam[ground, s][0] for s in singlets])
        return {'socme': None, 'dipole': dipole,
                'f_osc': oscillator_strengths(spectrum.omega['singlet'][:n_states], dipole),
                'h_mo': None, 'soc_term': None, 'flags': list(spectrum.flags)}
    term = spin_orbit.declared_operator(numerics)
    h_mo = spin_orbit.soc_operator_mo(spectrum.mf, spectrum.mol, **term)
    if getattr(spectrum, 'biorthogonal', False):
        return _biorthogonal_properties(spectrum, n_states, term, h_mo)
    ground, singlets = ('ground', 0), [('singlet', i) for i in range(n_states)]
    triplets = [('triplet', j) for j in range(n_states)]
    pairs = ([(ground, t) for t in triplets] + [(s, t) for s in singlets for t in triplets]
             + [(ground, s) for s in singlets])
    gam = spectrum.transition_densities(pairs)
    table = spin_orbit.socme_table_from_densities(
        h_mo, [gam[ground, t][1] for t in triplets],
        [[gam[s, t][1] for t in triplets] for s in singlets])
    dipole = transition_dipoles(spectrum.mol, spectrum.mf.mo_coeff,
                                [gam[ground, s][0] for s in singlets])
    return {'socme': table,
            'dipole': dipole,
            'f_osc': oscillator_strengths(spectrum.omega['singlet'][:n_states], dipole),
            'h_mo': h_mo, 'soc_term': term,
            'flags': list(spectrum.flags)}


def symmetrized_elements(ops, gamma_mn, gamma_nm):
    """(n_ops,) signed |V| of a biorthogonal method's pair of elements of the Hermitian operators ops (n_ops, nmo,
    nmo), each real and symmetric (O = ops[x]) or antisymmetric (O = i ops[x]): V_mn = sum ops gamma_mn, V_nm likewise,
    and |<m|O|n>|^2 = s V_mn V_nm (s = +1 symmetric, -1 antisymmetric, so that the exact states' pair gives |V|^2).
    The value is sign(V_mn) sqrt(|s V_mn V_nm|), with the sign of the element on the asked (bra, ket) side; and
    the count of components whose s V_mn V_nm is negative (a non-Hermitian artefact) beyond BIORTHOGONAL_SIGN_TOL of
    its scale."""
    ops = np.asarray(ops, float)
    a = np.einsum('xpq,pq->x', ops, np.asarray(gamma_mn, float), optimize=True)
    b = np.einsum('xpq,pq->x', ops, np.asarray(gamma_nm, float), optimize=True)
    s = np.array([1.0 if np.allclose(o, o.T, atol=BIORTHOGONAL_SIGN_TOL * max(1.0, np.abs(o).max())) else
                  -1.0 if np.allclose(o, -o.T, atol=BIORTHOGONAL_SIGN_TOL * max(1.0, np.abs(o).max())) else np.nan
                  for o in ops])
    if np.isnan(s).any():
        raise ValueError('a biorthogonal element needs operators that are symmetric or antisymmetric')
    prod = s * a * b
    negative = int(np.sum(prod < -BIORTHOGONAL_SIGN_TOL * max(1e-300, np.abs(a * b).max())))
    return np.sign(a) * np.sqrt(np.abs(prod)), negative


def _biorthogonal_properties(spectrum, n_states, term, h_mo):
    """spectrum_properties of a biorthogonal spectrum (its docstring): both elements of every pair, the
    symmetrized products; a negative product is flagged 'biorthogonal_negative_strength'."""
    ground, singlets = ('ground', 0), [('singlet', i) for i in range(n_states)]
    triplets = [('triplet', j) for j in range(n_states)]
    pairs = ([(ground, t) for t in triplets] + [(s, t) for s in singlets for t in triplets]
             + [(ground, s) for s in singlets])
    gam = spectrum.transition_densities(pairs + [(k, b) for b, k in pairs])
    flags, negative = list(spectrum.flags), 0
    table = np.zeros((n_states + 1, n_states))
    for i, bra in enumerate([ground] + singlets):
        for j, t in enumerate(triplets):
            v, neg = symmetrized_elements(h_mo, gam[bra, t][1], gam[t, bra][1])
            table[i, j] = np.linalg.norm(v)
            negative += neg
    r = dipole_mo(spectrum.mol, spectrum.mf.mo_coeff)
    dipole = np.zeros((n_states, 3))
    for i, s in enumerate(singlets):
        dipole[i], neg = symmetrized_elements(r, gam[ground, s][0], gam[s, ground][0])
        negative += neg
    if negative:
        flags.append({'flag': 'biorthogonal_negative_strength',
                      'message': f'{negative} transition-moment components of the biorthogonal spectrum have a '
                                 'negative product V_mn V_nm; their |V| is taken as sqrt|V_mn V_nm|'})
    return {'socme': table, 'dipole': dipole,
            'f_osc': oscillator_strengths(spectrum.omega['singlet'][:n_states], dipole),
            'h_mo': h_mo, 'soc_term': term, 'flags': flags}
