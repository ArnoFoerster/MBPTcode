"""A Kohn-Sham near-degenerate pair whose mean root sits on a pole of its
self-energy (`qp_ks_block.pole_gate`): C3H2 (propadienylidene) at its
triplet-minimum geometry, BSE(TDA)@G0W0@BHandHLYP, aug-cc-pVDZ, density
fitting, gas phase, the walk recipe's A_sw scheme in mode B. Virtuals 17 and
18 lie 1.8 mHa apart in the mean field; the mean of their roots lies 0.19 mHa
from a pole of orbital 18's model, where 1 - Sigma' of the pair is
indefinite. The pair falls back to its mode B elements (flagged), the lowest
singlet is evaluated, and its force matches central differences."""
import warnings

import numpy as np
import pytest
from pyscf import gto

from src.gradients.surface import driven_chain

C3H2 = """C 0.00003645429795 0.02267579137858 1.45534832380716
C 0.00017573766592 -0.02335189822688 0.22331487512826
C 0.00001090333454 -0.00414221214982 -1.12862535993648
H -0.00294228556478 0.93405429668194 -1.66817245267058
H 0.00271919001435 -0.92923597866257 -1.69048238736557"""

ARGV = ('--system c3h2 --basis aug-cc-pvdz --environment gas --ground dft '
        '--reference bhandhlyp --recipe walk --r0 input --temperature 300 '
        '--lambda-env 0.05 --nudge 0.02 --refreeze 1 --saddle-check 0 '
        '--df-check 0 --relaxed-solvation equilibrium --manifold-gaps stacked '
        '--span full --qp-states admitted --scf-conv-tol 1e-10 '
        '--scf-grad-tol 1e-9 --xc-grid 4 --nroots 10 --stages s0,vert,t1 '
        '--no-far-start --hessian analytic-df --scf df --realization df_tau --tda '
        '--singlet 1 --threads 2 --max-memory 4000').split()

#: bohr: central differences at H and H / 2, Richardson-extrapolated
H = 1e-3 / 4
TOL = 1e-7


def surface(tmp_path):
    from src.Base.declaration import Excitation
    from src.gradients.gwbse.surface_factory import reference_mean_field
    from src.photophysics import chain, cli
    from src.photophysics.vertical_arms import (arm_mean_field_factory,
                                                energy_numerics)
    from src.properties.excitations import surface_of
    xyz = tmp_path / 'c3h2.xyz'
    xyz.write_text(f'5\nc3h2\n{C3H2}\n')
    argv = ARGV + ['--xyz', str(xyz), '--out', str(tmp_path / 'out')]
    d = cli.declaration_of(cli.parser().parse_args(argv))
    mol = gto.M(atom=d.system.atom, basis=d.system.basis, max_memory=4000,
                verbose=0)
    env = chain.continuum(d, mol)
    span = chain.span_choice(d, mol)
    factory = arm_mean_field_factory(d, 4000, [], (span['n_kept'],
                                                   span['cut']))
    mf = reference_mean_field(mol, factory, env, energy_numerics(d.numerics))
    surf = surface_of(chain.chain_spec(d, env),
                      Excitation('singlet', root=1, kernel=d.kernel), mol,
                      factory, mf=mf)
    return mol, surf


def test_a_pair_on_a_pole_falls_back_and_its_force_holds(tmp_path):
    from src.gradients.surface import evaluate
    from tests import directional_difference as dd
    mol, surf = surface(tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        grad, _, _ = evaluate(surf, mol)
    assert any('a pole of its self-energy' in str(w.message) for w in caught)
    pairs = {tuple(r['pair']): r
             for r in driven_chain(surf).qp_ks_block_pairs}
    near = pairs[(17, 18)]
    assert near['pole_gate'] == 0.0 and min(near['m_eigenvalues']) < 0.0
    assert near['levels_eV'] is None
    # the pairs away from a pole keep their one-energy block at full weight
    assert all(r['pole_gate'] == 1.0 for k, r in pairs.items()
               if k != (17, 18))
    u = dd.direction(mol, 11)
    fd = [(surf.total_energy(dd.displaced(mol, u, h))
           - surf.total_energy(dd.displaced(mol, u, -h))) / (2 * h)
          for h in (H, H / 2)]
    rich = (4 * fd[1] - fd[0]) / 3
    ana = dd.along(np.asarray(grad), u)
    assert abs(ana - rich) < TOL, (ana, fd, rich)
