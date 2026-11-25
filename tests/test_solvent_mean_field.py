"""The ground state a continuum accepts must be the one it relaxed.

Non-equilibrium solvation is TWO dielectric constants. The ground state relaxes
inside PCM(eps_static), because the solvent nuclei have had time to reorient
around a state that is already there; only the response to a fast excitation is
optical, and that is the vtilde `SolventScreening` hands out everywhere else.
Duchemin, Guido, Jacquemin and Blase, Chem. Sci. 9, 4430 (2018) split a
solvatochromic shift into those two halves, and for a local excitation the
ground-state half is the larger one.

`mean_field` applies it. It hands back a factory's own PCM mean field rather
than re-converging it, which is what lets a caller pass a solvated reference
straight through. A PCM at some OTHER dielectric constant is a different ground
state, though: keeping it would put the optical response at eps on top of a
reaction field built at the wrong constant, and nothing downstream can see that
it happened. So is a PCM at the right constant on ANOTHER cavity (method,
Lebedev order, sphere scale, radii): the optical response must sit on the
solute boundary the ground state relaxed in.

The cavity is PCM_LEBEDEV_ORDER = 11 (50 points per sphere) where pyscf's
default is 29 (302): the re-converged water in water moved from -76.03784008
to -76.03767760 Ha, a solvation energy of -9.94 -> -9.78 mHa, and no check
here pins that number -- they gate which ground state is built, not its value.

Run: python tests/test_solvent_mean_field.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pyscf import gto, scf
from pyscf import solvent as pyscf_solvent

from src.environments.solvent_screening import SolventScreening
from src.Base.numerics.numerics import Numerics
from tests.molecules import WATER_ROUNDED


def check(ok, label, detail=''):
    print(f"  [{'ok' if ok else 'FAIL'}] {label}" + (f'   ({detail})' if detail else ''))
    return bool(ok)


def pcm_at(mf, eps, env=None):
    """`mf` carrying a PCM at `eps`, unconverged: the check runs before the SCF.

    On `env`'s cavity when one is given -- the ground state and the optical
    response must share one solute boundary -- else on pyscf's defaults.
    """
    wrapped = pyscf_solvent.PCM(mf)
    wrapped.with_solvent.eps = eps
    if env is not None:
        wrapped.with_solvent.method = env.method
        for name, value in env._cavity.items():
            setattr(wrapped.with_solvent, name, value)
    return wrapped


def check_a_pcm_at_another_constant_is_refused(mol, base_mf, water):
    """The wrong ground state must be named, not adopted."""
    try:
        water.mean_field(mol, lambda _mol: pcm_at(base_mf, 20.0, water), Numerics())
        return check(False, 'a PCM at another constant is refused')
    except ValueError as exc:
        return check('20.0' in str(exc) and '78.39' in str(exc),
                     'a PCM at another constant is refused, and both named',
                     str(exc)[:90] + '...')


def check_a_pcm_at_eps_static_is_returned_untouched(mol, base_mf, water):
    """One reaction field, applied once."""
    solvated = pcm_at(base_mf, water.eps_static, water)
    return check(water.mean_field(mol, lambda _mol: solvated, Numerics()) is solvated,
                 'a PCM already at eps_static is passed straight through')


def check_a_pcm_on_another_cavity_is_refused(mol, base_mf, water):
    """The right constant on the wrong cavity is still another ground state:
    pyscf's default Lebedev order (29) against this environment's."""
    try:
        water.mean_field(mol, lambda _mol: pcm_at(base_mf, water.eps_static), Numerics())
        return check(False, 'a PCM on another cavity is refused')
    except ValueError as exc:
        return check('lebedev_order' in str(exc) or 'method' in str(exc),
                     'a PCM at eps_static on another cavity is refused, and the '
                     'setting named', str(exc)[:90] + '...')


def check_a_bare_factory_is_wrapped_at_eps_static(mol, base_mf, water):
    """Nothing attached yet: the SCF is put inside PCM(eps_static) here."""
    wrapped = water.mean_field(mol, lambda _mol: base_mf, Numerics())
    return check(wrapped is not base_mf and wrapped.converged
                 and wrapped.with_solvent.eps == water.eps_static,
                 'a bare factory is wrapped and re-converged at eps_static',
                 f'E = {wrapped.e_tot:.8f} Ha against gas phase '
                 f'{base_mf.e_tot:.8f} Ha')


def check_a_solvent_name_carries_both_constants(mol):
    """A caller cannot take one without the other: the name supplies the
    optical constant the response uses and the static one the ground state
    relaxes in."""
    named = SolventScreening(mol, solvent='water')
    ok = check(abs(named.eps - 1.7764) < 1e-3 and abs(named.eps_static - 78.355) < 1e-2,
               'a named solvent carries eps_inf and eps_static together',
               f'{named.eps:.4f} / {named.eps_static:.3f}')
    bare = SolventScreening(mol, eps=1.78)
    ok &= check(bare.eps_static is None,
                'an explicit optical eps leaves the ground state bare unless told')
    try:
        SolventScreening(mol, eps=1.78, eps_static=1.2)
        ok &= check(False, 'a static constant below the optical one is refused')
    except ValueError as exc:
        ok &= check('cannot be the smaller' in str(exc),
                    'a static constant below the optical one is refused')
    return ok


def run():
    warnings.simplefilter('ignore')
    mol = gto.M(atom=WATER_ROUNDED,
                basis='cc-pvdz', verbose=0)
    base_mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri')
    base_mf.kernel()
    water = SolventScreening(mol, eps=1.78, eps_static=78.39)

    all_ok = True
    print('\n-- the two constants travel together')
    all_ok &= check_a_solvent_name_carries_both_constants(mol)
    print('\n-- and the ground state is relaxed in the static one, exactly once')
    all_ok &= check_a_bare_factory_is_wrapped_at_eps_static(mol, base_mf, water)
    all_ok &= check_a_pcm_at_eps_static_is_returned_untouched(mol, base_mf, water)
    all_ok &= check_a_pcm_at_another_constant_is_refused(mol, base_mf, water)
    all_ok &= check_a_pcm_on_another_cavity_is_refused(mol, base_mf, water)
    print('\nALL PASSED' if all_ok else '\nFAILURES DETECTED')
    return all_ok


def test_solvent_mean_field_checks():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
