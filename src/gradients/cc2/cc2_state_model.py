"""CC2 ground and excited states as state models (src.gradients.state_models): the energy and its orbital-relaxed
density in an external field (h, e), and the force, for src.environments.solvation_loop (the ss arm) and the walks.

    s0 = CC2State(HFState(mol, make_scf), frozen, auxbasis, numerics=numerics)
    s1 = CC2ExcitedState(s0, 'singlet', root=0)
    G = solvation_loop.equilibrate(s1, field).energy

CC2State: E_CC2 = E_HF + E_c (method 'cc2'). CC2ExcitedState: E_CC2 + omega of one CC2 root (spin 'singlet' or
'triplet', the Ms = 0 component), on the same reference. D_eff = D_HF + gamma_AO, gamma the relaxed density of the
CC2 Lagrangian (cc2_gradient.lagrangian_pieces, its Z-vector solved by the engine): d E / d h. The force is
cc2_gradient's, on the dense or the tiled force engine as force_route decides (state_models.tiled_force_route).

follow='index' takes root number `root` in energy order (the adiabatic state); 'overlap' the root whose singles, as
AO transition amplitudes C_o r1^T C_v^T normalized in the AO metric, overlap the followed root's most (the diabatic
state along one character): ADC(2)'s rule (eeADC.ee_follow: y_follow a FollowedRoot, pick_followed, flagged
'root_following_lost' / 'root_following_mixed'). The followed root is the model's `y_follow`, which a walk's surface
(gradients.solvated_surface) carries from one geometry's model to the next and writes into its record, as it does
an ADC(2) model's. A force is checked against the last call: at the same field its root's omega must be the call's
to the cc3 section's cc2_omega_match, else 'cc2_force_omega_mismatch'. Roots flagged near-complex by the polish
(folded_roots.polish) carry that flag, once, into info['flags'].

The LR term of a transition environment (the ss+lr arm) needs the CC2 transition densities: not yet here,
so lr_environment is refused.
"""
import numpy as np

from src.Base.numerical_flags import collecting, flag
from src.Base.numerics.constants import CC2_STATE_NROOTS
from src.SingleReference.ADC.eeADC.ee_follow import FollowedRoot, pick_followed, transition_amplitudes
from src.gradients import df_correlation_force as dcf
from src.gradients import df_correlation_force_tiled as tcf
from src.gradients.cc2.cc2_gradient import cc2_force, cc2_force_tiled, lagrangian_pieces
from src.gradients.cc2.reference import CC2Reference, METHOD
from src.gradients.state_models import StateResult, tiled_force_route


class CC2FollowWarning(RuntimeWarning):
    """A CC2 force whose root is not the last call's at the same field."""


class CC2State:
    """E_CC2 on an HFState (module docstring). numerics: the calculation's one Numerics, required."""

    def __init__(self, hf, frozen=0, auxbasis=None, force_route='auto', numerics=None):
        if numerics is None:
            raise ValueError('CC2State needs its Numerics (the Z-vector\'s tolerances, the cc3 kernels\' settings)')
        dcf.jk_fit(hf.mf)
        if auxbasis is None:
            raise ValueError('CC2State needs the correlation fit by name (auxbasis)')
        tiled_force_route(force_route, hf.mol)
        self.hf, self.frozen, self.auxbasis = hf, int(frozen), auxbasis
        self.mol, self.numerics, self.force_route = hf.mol, numerics, force_route
        self.ref = None

    @property
    def mf(self):
        return self.hf.mf

    def reference(self, h, e):
        """The CC2Reference of the mean field converged in (h, e): (ref, the mean field's flags)."""
        r = self.hf(h, e)
        self.ref = CC2Reference(self.mol, self.hf.mf, self.frozen, self.auxbasis, self.numerics)
        return self.ref, list(r.info['flags']), r

    def relaxed(self, ref, states=(), flags=None):
        """gamma_AO (the relaxed CC2 density less D_HF) of E_c + sum c <L|A|R> on ref: the Z-vector of the tiled
        engine on the reference's own factors, no Gamma formed."""
        C = np.asarray(ref.mf.mo_coeff)
        _, _, _, d = lagrangian_pieces(ref, states, flags=flags, factored=True)
        factors = ref.factor_provider()
        Bc = factors.core_factors(ref.mol, ref.mf, ref.nf, self.auxbasis) if ref.nf else None
        gamma = tcf.relaxed_gamma(ref.mf, ref.mol, factors, d, ref.nf, Bc, None, self.numerics, flags).gamma
        return C @ gamma @ C.T

    def __call__(self, h, e):
        ref, flags, r = self.reference(h, e)
        with collecting(flags):
            ec = ref.ground()
            D = self.relaxed(ref, flags=flags)
        return StateResult(r.energy + ec, r.dm_eff + D,
                           dict(r.info, e_cc2=r.energy + ec, e_c=ec, method=METHOD, flags=flags))

    def reference_force(self, ref, spin=None, picked=None, flags=None):
        """(force, info) of the CC2 energy (spin None) or of the picked root of `spin` on the solved reference ref,
        on the dense or the tiled force engine as force_route decides."""
        fn = cc2_force_tiled if tiled_force_route(self.force_route, self.mol) else cc2_force
        return fn(self.mol, ref.mf, self.frozen, self.auxbasis, spin=spin, numerics=self.numerics, flags=flags,
                  ref=ref, picked=picked)

    def force(self, h, e):
        ref, flags, _ = self.reference(h, e)
        with collecting(flags):
            F, info = self.reference_force(ref, flags=flags)
        C = np.asarray(ref.mf.mo_coeff)
        return F, dict(dm_eff=ref.mf.make_rdm1() + C @ info['gamma'] @ C.T, lr=[], flags=flags)

    def identity(self):
        return dict(self.hf.identity(), model='CC2', method=METHOD, frozen=self.frozen, auxbasis=str(self.auxbasis))

    def checkpoint(self):
        return self.hf.checkpoint()

    def restore(self, saved):
        self.hf.restore(saved)


class CC2ExcitedState:
    """One CC2 root of one spin on a CC2State (module docstring)."""

    def __init__(self, ground, spin, root=0, lr_environment=None, follow='index'):
        if lr_environment is not None:
            raise ValueError('the LR term of a CC2 state needs the CC2 transition densities, which are '
                             'not built yet: run the ss arm (lr_environment=None)')
        if follow not in ('overlap', 'index'):
            raise ValueError(f"follow must be 'overlap' or 'index', not {follow!r}")
        if spin not in ('singlet', 'triplet'):
            raise ValueError(f"spin must be 'singlet' or 'triplet', not {spin!r}")
        nroots = ground.numerics.cc3.cc2_nroots
        nroots = max(CC2_STATE_NROOTS, int(root) + 1) if nroots is None else nroots
        if not 0 <= int(root) < nroots:
            raise ValueError(f'root {root} of cc2_nroots={nroots}: the solve never returns it')
        self.ground, self.mol = ground, ground.mol
        self.spin, self.root, self.nroots, self.follow = spin, int(root), nroots, follow
        self.lr_environment = None
        # the followed root (eeADC.ee_follow.FollowedRoot), handed on between geometries by a walk's surface
        self.y_follow = None
        # (h, e, omega) of the last call's root: the force's is checked against it
        self.called = None

    @property
    def numerics(self):
        return self.ground.numerics

    def pick(self, ref, flags):
        """(index, root dict, roots) of the root this model follows on ref (module docstring); the followed root
        becomes the one taken."""
        roots = ref.roots(self.spin, self.nroots)
        Y = np.stack([np.asarray(r['r1']).T.ravel() for r in roots], axis=1)
        T = transition_amplitudes(ref.mf, ref.nf, Y)
        k = self.root
        if self.follow == 'overlap' and self.y_follow is not None:
            k = pick_followed(self.y_follow.weights(self.mol, T), f'CC2 {self.spin} (overlap following)', flags)
        self.y_follow = FollowedRoot(self.mol, T[k])
        return k, roots[k], roots

    def __call__(self, h, e):
        ref, flags, res = self.ground.reference(h, e)
        with collecting(flags):
            ec = ref.ground()
            k, r, _ = self.pick(ref, flags)
            D = self.ground.relaxed(ref, [(1.0, r, r)], flags)
        self.called = (np.array(h, float), float(e), float(r['omega']))
        return StateResult(res.energy + ec + r['omega'], res.dm_eff + D,
                           dict(res.info, e_cc2=res.energy + ec, e_c=ec, omega=r['omega'], index=k,
                                method=METHOD, spin=self.spin, flags=flags))

    def force(self, h, e):
        ref, flags, _ = self.ground.reference(h, e)
        with collecting(flags):
            ref.ground()
            k, r, _ = self.pick(ref, flags)
            F, info = self.ground.reference_force(ref, self.spin, r, flags)
        self._same_root(h, e, r, flags)
        C = np.asarray(ref.mf.mo_coeff)
        return F, dict(dm_eff=ref.mf.make_rdm1() + C @ info['gamma'] @ C.T, lr=[], flags=flags, omega=r['omega'],
                       index=k)

    def _same_root(self, h, e, r, flags):
        """Flag a force whose root, at the last call's field, has another omega than the call's."""
        if self.called is None:
            return
        h0, e0, omega0 = self.called
        if np.array_equal(np.asarray(h, float), h0) and float(e) == e0 \
                and abs(float(r['omega']) - omega0) > self.ground.numerics.cc3.cc2_omega_match:
            flag('cc2_force_omega_mismatch', f"CC2 {self.spin} force: omega {r['omega']:.10f} Ha against the "
                 f"call's {omega0:.10f} Ha at the same field: possibly another state's force", CC2FollowWarning,
                 into=flags)

    def identity(self):
        return dict(self.ground.identity(), spin=self.spin, root=self.root, nroots=self.nroots, follow=self.follow)

    def checkpoint(self):
        """The reference's warm start and the followed root's amplitude (state_models docstring)."""
        out = self.ground.checkpoint()
        if self.y_follow is not None:
            out['y_follow'] = self.y_follow.T
        return out

    @staticmethod
    def followed_root(mol, T):
        """The followed root on `mol` with the amplitude `T` a model or a surface record kept."""
        return FollowedRoot.kept(mol, T)

    def restore(self, saved):
        self.ground.restore(saved)
        if saved.get('y_follow') is not None:
            self.y_follow = self.followed_root(self.mol, saved['y_follow'])
