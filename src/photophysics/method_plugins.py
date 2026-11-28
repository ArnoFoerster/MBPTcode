"""The method plug-ins of the stage driver (`method_stages`): ADC(2) here;
CC2 (B123b) adds its own class beside it, nothing else.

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
from pyscf import scf

from src.Base.numerics.numerics import Numerics
from src.gradients.adc.ee_spectrum import adc2_spectrum
from src.gradients.adc.ee_state_model import ADC2State
from src.gradients.state_models import HFState, MP2State
from src.photophysics.method_stages import MethodPlugin
from src.photophysics.minimum import SCS_SOC_REFUSAL, from_adc2_spectrum

#: How an ADC(2) walk follows its root (`ADC2State` follow).
TRACKS = ('index', 'overlap')


class ADC2Plugin(MethodPlugin):
    """ADC(2) (module docstring). basis, auxbasis (the correlation fit),
    jk_auxbasis (the SCF's), frozen (core orbitals), track ('index': the lowest root of each spin at
    every geometry, the adiabatic state; 'overlap': one root's character),
    numerics: the run's `Numerics` (its scf section converges every mean
    field, its adc section every root, its walk section every walk, its
    properties section names the spin-orbit operator), required. A walk's
    state model solves the run's n_states roots of its spin."""
    name = 'adc2'

    def __init__(self, *, basis, auxbasis, jk_auxbasis, frozen, numerics,
                 track='index', spin_scaling=None):
        if spin_scaling is not None:
            raise ValueError(f'spin_scaling={spin_scaling!r}: {SCS_SOC_REFUSAL}')
        if track not in TRACKS:
            raise ValueError(f'track={track!r}: one of {TRACKS}')
        if not isinstance(numerics, Numerics):
            raise TypeError('ADC2Plugin needs the run\'s Numerics')
        self.basis, self.auxbasis, self.jk_auxbasis = basis, auxbasis, jk_auxbasis
        self.frozen, self.track = int(frozen), track
        self.numerics = numerics

    def settings(self):
        return {'basis': self.basis, 'auxbasis': self.auxbasis,
                'jk_auxbasis': self.jk_auxbasis, 'frozen': self.frozen,
                'track': self.track,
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

    def make_state(self, kind, n_states):
        def build(mol, field):
            mp2 = self.mp2(mol)
            if kind == 'S0':
                return mp2
            return ADC2State(mp2, kind, 0, n_states, None, follow=self.track)
        return build

    def minimum(self, mol, where, n_states):
        spec = adc2_spectrum(self.mp2(mol), n_states)
        return from_adc2_spectrum(spec, where, n_states, numerics=self.numerics)
