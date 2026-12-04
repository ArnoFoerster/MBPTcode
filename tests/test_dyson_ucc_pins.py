"""Dyson-UCC pins on Ne/aug-cc-pVDZ (1s frozen, exact integrals, restricted): a few ulp on the recording BLAS, the class
bar of tests/pins.py on another, and the SupInf Dyson benchmark records to RECORD_BAR_EV.

Variants: UCCSD with 2h1p + 2p1h satellites at two, three and four nested commutators. Pinned: the 2p and 2s principal
IPs and the 3s electron affinity, Hartree (their pole strengths are stored beside them, not pinned: a Davidson
eigenvector carries its residual, 1e-7). The records are the SupInf aug-cc-pVDZ Dyson-UCC runs, whose roots stop at
Davidson residual 1e-5 (eigenvalue error about 1e-10 Ha), hence their bar. Four commutators have no external record:
their pin is this code's own (OWN_PINS), checked against the generated-vs-oracle test of test_dyson_ucc.py only.

The pin file tests/data/dyson_ucc_pins.json is written by `record()` and names its BLAS.
"""
import json
import pathlib

import pytest
from pyscf import gto, scf

from src.Base.numerics.constants import HARTREE_TO_EV
from src.CodeGeneration.ucc.generate import GenerateUCC
from src.SingleReference.CC.ucc.cache import UCCSpec
from src.SingleReference.CC.ucc.dyson import DysonUCC
from tests.pins import assert_pin, blas_identity, recorded_blas

PIN_FILE = pathlib.Path(__file__).resolve().parent / 'data' / 'dyson_ucc_pins.json'
#: the SupInf records against the pins here (eV)
RECORD_BAR_EV = 1e-6
#: bch of the variants (satellites 2h1p + 2p1h)
VARIANTS = {'dyson_m2_k2': 2, 'dyson_m3_k2': 3, 'dyson_m4_k2': 4}
#: variants pinned without an external record (own pin, no SupInf run)
OWN_PINS = ('dyson_m4_k2',)
#: SupInf aug-cc-pVDZ Dyson-UCC records (eV): 2p IP, 2s IP, 3s EA
RECORDS_EV = {'dyson_m2_k2': (21.67852465305835, 49.08225149622597, -7.364035692067156),
              'dyson_m3_k2': (21.696837573556856, 49.111322327449955, -7.35790395659938)}


def neon():
    mf = scf.RHF(gto.M(atom='Ne', basis='aug-cc-pvdz', verbose=0))
    mf.conv_tol = 1e-12
    return mf.run()


def compute():
    """{variant: {'roots': [2p IP, 2s IP, 3s EA] (Ha), 'z': their pole strengths}}."""
    GenerateUCC(*[UCCSpec(rank=2, bch=m, kmax=2, spin='restricted', dyson=d) for m in VARIANTS.values()
                  for d in (False, True)], log=None)
    mf = neon()
    out = {}
    for name, bch in VARIANTS.items():
        dy = DysonUCC(mf, rank=2, bch=bch, kmax=2, frozen_core=1)
        dy.solve_ground()
        roots = [dy.ip(dy.homo()), dy.ip(0), dy.ea(dy.lumo())]
        out[name] = dict(roots=[r for r, _ in roots], z=[z for _, z in roots])
    return out


def record(path=PIN_FILE):
    """Write the pin file from this machine."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(dict(system='Ne', basis='aug-cc-pvdz', frozen_core=1, blas=blas_identity(), pins=compute(),
                       own_pins=list(OWN_PINS)), fh, indent=1)
        fh.write('\n')


@pytest.fixture(scope='module')
def computed():
    return compute()


@pytest.fixture(scope='module')
def pins():
    with open(PIN_FILE) as fh:
        return json.load(fh)['pins']


@pytest.mark.parametrize('name', list(VARIANTS))
def test_pins_hold(computed, pins, name):
    blas = recorded_blas(PIN_FILE)
    assert_pin(computed[name]['roots'], pins[name]['roots'], blas, quantity='root', label=f'{name} roots')


@pytest.mark.parametrize('name', list(RECORDS_EV))
def test_supinf_records_reproduced(computed, name):
    for got, want in zip(computed[name]['roots'], RECORDS_EV[name]):
        assert abs(got * HARTREE_TO_EV - want) < RECORD_BAR_EV, (name, got * HARTREE_TO_EV - want)


def test_every_variant_has_a_record_or_is_an_own_pin():
    assert sorted(VARIANTS) == sorted(set(RECORDS_EV) | set(OWN_PINS)) and not set(RECORDS_EV) & set(OWN_PINS)
