"""The method plug-ins of the stage driver (`method_stages`): ADC(2) and CC2.

ADC2Plugin: the folded DF-ADC(2) of `gradients.adc` on a density-fitted RHF,
E_0 = E_HF + E_MP2. The walks run on `MP2State` (S0) and `ADC2State` (S1, T1:
the lowest root of its spin, followed by index or by overlap), their forces
the dense reference (`ee_gradient`); every evaluation is
`minimum.from_adc2_spectrum` (the spin-orbit table of the ISR transition
densities on the run's declared operator, the transition dipoles, the
second-order spin-vibronic derivative of <S1|H_SO|T1> and d(S0,S1)).
SCS-ADC(2) is refused: it has no spin-orbit couplings (`SCS_SOC_REFUSAL`),
so no rate table; its energies and geometries run through `solvated`.

CC2Plugin: RI-CC2 (`gradients.cc2`) on a density-fitted RHF, E_0 = E_CC2 (never E_MP2). The walks run on
`CC2State` (S0) and `CC2ExcitedState` (S1, T1), every evaluation is `cc2_minimum.from_cc2_spectrum` with derivatives
(the CC2 spin-orbit table, dipoles, the HT derivative and both directed d(S0,S1)). No spin scaling.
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


class CC2Plugin(ADC2Plugin):
    """RI-CC2 (module docstring); the options and the mean field are ADC2Plugin's, spin_scaling refused."""
    name = 'cc2'
    #: CC2State answers no loop response: the noneq walks are ADC(2)'s (MP2State) only
    noneq_walks = False

    def __init__(self, **options):
        super().__init__(**options)
        if self.solvent_arm != 'ss':
            raise ValueError(f"CC2 solvent_arm={self.solvent_arm!r}: CC2 has the ss arm only (no LR term of its "
                             "transition densities in the loop yet)")
        # {n_states: the plug-in's numerics with that cc2_nroots}, each derived once
        self._root_numerics = {}

    def root_numerics(self, n_states=None):
        """The Numerics of the CC2 models that solve n_states roots of a spin (Numerics.cc3.cc2_nroots): the
        plug-in's own where it already says so (or n_states is None), else derived from it once per count and
        reused at every geometry."""
        if n_states is None or self.numerics.cc3.cc2_nroots == n_states:
            return self.numerics
        if n_states not in self._root_numerics:
            self._root_numerics[n_states] = self.numerics.derive('the stage driver asks for this many CC2 roots',
                                                                 cc3={'cc2_nroots': n_states})
        return self._root_numerics[n_states]

    def loop_numerics(self, n_states):
        """The solvent loop's Numerics (`MethodPlugin.loop_numerics`): the root count's, which the S0 and
        excited models of `make_state(kind, n_states)` both hold."""
        return self.root_numerics(n_states)

    def cc2(self, mol, n_states=None):
        """The CC2State at mol; n_states: the CC2 roots its excited state models solve (`root_numerics`)."""
        from src.gradients.cc2.cc2_state_model import CC2State
        return CC2State(HFState(mol, self.make_scf), self.frozen, self.auxbasis, force_route='dense',
                        numerics=self.root_numerics(n_states))

    def make_state(self, kind, n_states, root=0):
        """build(mol, field) of the CC2 state model: S0, or root `root` (zero-based) of the spin `kind`."""
        from src.gradients.cc2.cc2_state_model import CC2ExcitedState

        def build(mol, field):
            if kind == 'S0':
                # the run's root count, so S0 holds the one Numerics its solvent loop is handed (loop_numerics)
                return self.cc2(mol, n_states)
            return CC2ExcitedState(self.cc2(mol, n_states), kind, root, None, follow=self.track)
        return build

    def minimum(self, mol, where, n_states, field=None, charges=None, solvation='gas',
                derivatives=True):
        """The CC2 StateMinimum at mol; with a field (a ContinuumField) and its charges, evaluated in the frozen
        reaction field (h, e) = field.operator(charges) (the ss arm: CC2 has no LR term yet, so a solvent arm
        'ss+lr' is refused)."""
        from src.gradients.cc2.cc2_spectrum import cc2_spectrum
        from src.photophysics.cc2_minimum import from_cc2_spectrum
        if getattr(self, 'solvent_arm', 'ss') != 'ss':
            raise ValueError(f"CC2 solvent_arm={self.solvent_arm!r}: CC2 has the ss arm only (no LR term of its "
                             "transition densities in the loop yet)")
        h = e = None
        if field is not None:
            h, e = field.operator(charges)
        spec = cc2_spectrum(self.cc2(mol), n_states, h=h, e=0.0 if e is None else e)
        return from_cc2_spectrum(spec, where, n_states, solvation=solvation, derivatives=derivatives,
                                 numerics=self.numerics)

    def soc_derivatives(self, mol, n_states, emitter='S1', reservoir='T1'):
        raise ValueError('the CC2 plug-in records its spin-orbit derivatives in the minimum (derivatives=True) '
                         'and has no separate redo of them: the ADC(2) redo is not a CC2 quantity')

    def vib_point(self, mol, n_states):
        raise ValueError('the UISC vib stage has no CC2 route: its singles and spin-orbit inputs are ADC(2)\'s '
                         '(ADC2Plugin.vib_point); CC2 would need its own, not built')
