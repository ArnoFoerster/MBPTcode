"""The rate layer's `StateMinimum` of a CC2 geometry, method label 'cc2'.

E_0 is E_CC2 there (the CC2 ground state, or its solvated G): never E_MP2 or E_KS, so that every total energy E_0 +
omega is a CC2 energy and a table never mixes methods (rate_models refuses two labels in one table). The spin-orbit
table, the transition dipoles and the oscillator strengths come from the CC2 transition densities
(`gradients.cc2.cc2_spectrum`: linear-response ground-state moments, EOM-CC-type excited-state moments) through
`properties.transition_moments.spectrum_properties`, every |V|^2 the symmetrized product V_mn V_nm of the two
biorthogonal elements. The triplet sublevels follow from the Ms = 0 element by the Wigner-Eckart theorem (the CC2
Jacobian conserves S^2 on a closed-shell reference, so the Ms = +-1 elements are the Ms = 0 one times the
Clebsch-Gordan factors, as for ADC(2)). With derivatives, the derivative of <emitter|H_SO|reservoir> by the
second-order spin-vibronic sum (`properties.cc2_spin_vibronic`: CC2 derivative couplings through the next root of
each spin plus the remainder D). With derivatives and a singlet emitter, both directed S0-S1 couplings for k_IC.
"""
import numpy as np

from src.photophysics.minimum import StateMinimum
from src.properties.transition_moments import spectrum_properties

CC2 = 'cc2'


def from_cc2(where, coords_bohr, e0, omega_singlet, omega_triplet, socme=None, dipole=None, f_osc=None,
             d_ground=None, soc_dv_cart=None, soc_dv_paths=None, solvation='gas', emitter='S1', reservoir='T1',
             provenance=None, d_ground_reverse=None):
    """The `StateMinimum` of a CC2 evaluation at one geometry: E_0 = E_CC2 (or its solvated G) and the CC2
    excitation energies of the singlets and triplets (Hartree, lowest first). d_ground = F_0n = <S0|d/dR|emitter>,
    d_ground_reverse = F_n0 = <emitter|d/dR|S0> (CC2 is not Hermitian: both, |d|^2 = -F_0n F_n0 in the rate layer)."""
    if (d_ground is None) != (d_ground_reverse is None):
        raise ValueError('a CC2 minimum carries both directed S0-emitter couplings or neither')
    energy, omega = {}, {}
    for spin, values in (('S', omega_singlet), ('T', omega_triplet)):
        for i, w in enumerate(np.asarray(values, float)):
            omega[f'{spin}{i + 1}'] = float(w)
            energy[f'{spin}{i + 1}'] = float(e0) + float(w)
    return StateMinimum(
        method=CC2, where=where, coords_bohr=np.asarray(coords_bohr, float), e0=float(e0),
        energy=energy, omega=omega, emitter=emitter, reservoir=reservoir,
        socme=None if socme is None else np.asarray(socme, float),
        soc_dv_cart=None if soc_dv_cart is None else np.asarray(soc_dv_cart),
        soc_dv_paths=None if soc_dv_paths is None else dict(soc_dv_paths),
        dipole=None if dipole is None else np.asarray(dipole, float),
        f_osc=None if f_osc is None else np.asarray(f_osc, float),
        d_ground=None if d_ground is None else np.asarray(d_ground, float),
        solvation=solvation, provenance=dict(provenance or {}),
        d_ground_reverse=None if d_ground_reverse is None else np.asarray(d_ground_reverse, float))


def from_cc2_spectrum(spectrum, where, n_states, solvation='gas', emitter='S1', reservoir='T1', derivatives=False, *,
                      numerics):
    """The `StateMinimum` of a `CC2Spectrum` at one geometry (module docstring); derivatives=True adds soc_dv_cart
    and soc_dv_paths (n_states of at least two) and, for a singlet emitter, both directed S0-emitter couplings
    (`gradients.cc2.cc2_ground_coupling`)."""
    if getattr(spectrum, 'method', None) != CC2:
        raise ValueError(f'from_cc2_spectrum takes a CC2 spectrum, not {getattr(spectrum, "method", None)!r}')
    props = spectrum_properties(spectrum, n_states, numerics=numerics)
    provenance = {'socme': 'CC2 transition densities (EOM-CC-type excited, linear-response ground), '
                           '|V|^2 = V_mn V_nm',
                  'soc_term': props['soc_term'],
                  'soc_sublevels': 'Ms = 0 element, Wigner-Eckart',
                  'dipole': f'CC2 ground-state transition densities ({spectrum.left_method}), '
                            'symmetrized product',
                  'flags': props['flags'],
                  'e0': 'E_CC2',
                  'soc_dv': 'not asked (derivatives=False)',
                  'd_ground': 'not provided'}
    dv = paths = d0n = dn0 = None
    if derivatives:
        from src.photophysics.minimum import key_of
        from src.properties.cc2_spin_vibronic import cc2_spin_vibronic
        s_key, t_key = key_of(emitter), key_of(reservoir)
        s_up, t_up = (s_key[0], s_key[1] + 1), (t_key[0], t_key[1] + 1)
        if max(s_up[1], t_up[1]) >= n_states:
            raise ValueError(f'the second-order paths run through {s_up!r} and {t_up!r}: n_states={n_states} '
                             'does not hold them')
        sv = cc2_spin_vibronic(spectrum, s_key, t_key, (s_up,), (t_up,), numerics=numerics, below_gap='undefined')
        dv, paths = sv['dv_cart'], sv['paths']
        if s_key[0] == 'singlet':
            from src.gradients.cc2.cc2_ground_coupling import cc2_ground_coupling
            d0n, dn0, gi = cc2_ground_coupling(spectrum, s_key)
            provenance.update(d_ground='analytic CC2 F_0n and F_n0 (directed; |d|^2 = -F_0n F_n0)',
                              d_ground_flags=gi['flags'])
        provenance.update(soc_dv='CC2 derivative couplings (left-right averaged, symmetric gauge), paths through '
                                 'the next root of each spin, plus D', soc_dv_flags=sv['flags'])
    return from_cc2(where, spectrum.mol.atom_coords(), spectrum.e0, spectrum.omega['singlet'][:n_states],
                    spectrum.omega['triplet'][:n_states], socme=props['socme'], dipole=props['dipole'],
                    f_osc=props['f_osc'], solvation=solvation, emitter=emitter, reservoir=reservoir,
                    soc_dv_cart=dv, soc_dv_paths=paths, provenance=provenance, d_ground=d0n,
                    d_ground_reverse=dn0)
