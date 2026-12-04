"""The method plug-ins of the stage driver (`method_stages`): ADC(2) here;
another method adds its own class beside it, nothing else.

ADC2Plugin: the folded DF-ADC(2) of `gradients.adc` on a density-fitted RHF,
E_0 = E_HF + E_MP2. The walks run on `MP2State` (S0) and `ADC2State` (S1, T1:
the lowest root of its spin, followed by index or by overlap), their forces
the dense reference (`ee_gradient`); every evaluation is
`minimum.from_adc2_spectrum` (the spin-orbit table of the ISR transition
densities on the run's declared operator, the transition dipoles, the
second-order spin-vibronic derivative of <S1|H_SO|T1> and d(S0,S1)).
SCS-ADC(2) is refused: it has no spin-orbit couplings (`SCS_SOC_REFUSAL`),
so no rate table; its energies and geometries run through `solvated`.
"""
import numpy as np
from pyscf import scf

from src.Base.numerics.numerics import Numerics
from src.gradients.adc.ee_spectrum import adc2_spectrum
from src.gradients.adc.ee_state_model import ADC2State
from src.gradients.state_models import HFState, MP2State
from src.photophysics.method_stages import MethodPlugin
from src.photophysics.minimum import (SCS_SOC_REFUSAL, adc2_soc_derivatives,
                                      from_adc2_spectrum)
from src.properties.transition_moments import spectrum_properties

#: How an ADC(2) walk follows its root (`ADC2State` follow).
TRACKS = ('index', 'overlap')
#: How an ADC(2) singlet meets a continuum (`solvated.SOLVENT_ARMS`): the
#: state-specific loop alone, or with the linear-response term at eps_inf.
SOLVENT_ARMS = ('ss', 'ss+lr')


class ADC2Plugin(MethodPlugin):
    """ADC(2) (module docstring). basis, auxbasis (the correlation fit),
    jk_auxbasis (the SCF's), frozen (core orbitals), track ('index': the lowest root of each spin at
    every geometry, the adiabatic state; 'overlap': one root's character),
    numerics: the run's `Numerics` (its scf section converges every mean
    field, its adc section every root, its walk section every walk, its
    properties section names the spin-orbit operator), required. A walk's
    state model solves the run's n_states roots of its spin."""
    name = 'adc2'
    #: G_neq walks: MP2State's loop response by lambda differences
    noneq_walks = True

    def __init__(self, *, basis, auxbasis, jk_auxbasis, frozen, numerics,
                 track='index', spin_scaling=None, solvent_arm='ss'):
        if spin_scaling is not None:
            raise ValueError(f'spin_scaling={spin_scaling!r}: {SCS_SOC_REFUSAL}')
        if track not in TRACKS:
            raise ValueError(f'track={track!r}: one of {TRACKS}')
        if solvent_arm not in SOLVENT_ARMS:
            raise ValueError(f'solvent_arm={solvent_arm!r}: one of {SOLVENT_ARMS}')
        if not isinstance(numerics, Numerics):
            raise TypeError('ADC2Plugin needs the run\'s Numerics')
        self.basis, self.auxbasis, self.jk_auxbasis = basis, auxbasis, jk_auxbasis
        self.frozen, self.track = int(frozen), track
        self.numerics = numerics
        self.solvent_arm = solvent_arm

    def settings(self):
        return {'basis': self.basis, 'auxbasis': self.auxbasis,
                'jk_auxbasis': self.jk_auxbasis, 'frozen': self.frozen,
                'track': self.track, 'solvent_arm': self.solvent_arm,
                'numerics': self.numerics.identity()}

    def make_scf(self, mol):
        mf = scf.RHF(mol).density_fit(auxbasis=self.jk_auxbasis)
        s = self.numerics.scf
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle, mf.verbose = (
            s.conv_tol, s.conv_tol_grad, s.max_cycle, 0)
        return mf

    def mp2(self, mol):
        return MP2State(HFState(mol, self.make_scf), self.frozen, self.auxbasis,
                        numerics=self.numerics)

    def make_state(self, kind, n_states, root=0):
        def build(mol, field):
            mp2 = self.mp2(mol)
            if kind == 'S0':
                return mp2
            return ADC2State(mp2, kind, root, n_states, self.lr(kind, field),
                             follow=self.track)
        return build

    def vib_point(self, mol, n_states):
        """The vib stage's evaluation at mol (`MethodPlugin`): the ISR
        spin-orbit table of the n_states lowest roots of each spin and their
        unit singles."""
        spec = adc2_spectrum(self.mp2(mol), n_states)
        props = spectrum_properties(spec, n_states, numerics=self.numerics)
        singles = {}
        for spin in ('singlet', 'triplet'):
            ys = [np.asarray(spec.root((spin, k))[1], float) for k in range(n_states)]
            singles[spin] = np.array([y / np.linalg.norm(y) for y in ys])
        return {'socme': np.asarray(props['socme'])[1:], 'singles': singles,
                'mol': spec.mol, 'mo': np.asarray(spec.mf.mo_coeff, float),
                'frozen': spec.frozen, 'nocc': spec.mol.nelectron // 2}

    def lr(self, kind, field):
        """The singlets' transition environment under the 'ss+lr' arm in a
        continuum, else None (a triplet has none; 'ss' takes the loop
        alone)."""
        if kind != 'singlet' or self.solvent_arm != 'ss+lr' or not getattr(field, 'nsites', 0):
            return None
        return field.transition_environment()

    def minimum(self, mol, where, n_states, field=None, charges=None, solvation='gas',
                derivatives=True):
        mp2 = self.mp2(mol)
        if field is None:
            spec = adc2_spectrum(mp2, n_states)
        else:
            h, e = field.operator(charges)
            spec = adc2_spectrum(mp2, n_states, h, e,
                                 lr_environment=self.lr('singlet', field))
        return from_adc2_spectrum(spec, where, n_states, solvation=solvation,
                                  derivatives=derivatives, numerics=self.numerics)

    def soc_derivatives(self, mol, n_states, emitter='S1', reservoir='T1'):
        """({field: value} of `minimum.SOC_DERIVATIVE_FIELDS`, provenance,
        {label: omega} of the rebuilt spectrum's roots, Hartree) at mol in
        the gas phase: the spin-orbit derivatives `minimum` records, alone
        (`minimum.adc2_soc_derivatives`)."""
        spec = adc2_spectrum(self.mp2(mol), n_states)
        fields, provenance = adc2_soc_derivatives(spec, n_states, emitter, reservoir,
                                                  numerics=self.numerics)
        omega = {f'{s[0].upper()}{i + 1}': float(w)
                 for s in ('singlet', 'triplet')
                 for i, w in enumerate(spec.omega[s][:n_states])}
        return fields, provenance, omega
