"""IP-UCC pins on Ne/aug-cc-pVDZ (1s frozen, exact integrals, restricted): a few ulp on the recording BLAS, the class
bar of tests/pins.py on another, and the SupInf benchmark records to RECORD_BAR_EV.

Variants: UCCSD with two nested commutators ('qucc') on 1h + 2h1p and on + 3h2p, with three and with four commutators on
1h + 2h1p, IP-UCC3 (its own orbital rotation, 1h + 2h1p + 3h2p), and IP-UCC2 with and without its orbital rotation (the
latter is the non-Dyson IP-ADC(2) matrix). Pinned: the total ground-state energy (UCCSD; IP-UCC3 through fourth order)
and the 2p and 2s principal IPs, Hartree. The records are the SupInf aug-cc-pVDZ IP-UCC runs, solved to looser
tolerances (Davidson residual and singles residual 1e-7), hence their bar.

The pin file tests/data/ip_ucc_pins.json is written by `record()` and names its BLAS.
"""
import json
import pathlib

import pytest
from pyscf import gto, scf

from src.Base.numerics.constants import HARTREE_TO_EV
from src.CodeGeneration.ucc.generate import GenerateUCC
from src.SingleReference.CC.ucc.cache import UCCSpec
from src.SingleReference.CC.ucc.presets import ip_ucc_preset
from src.SingleReference.CC.ucc.ucc import IPUCC
from src.SingleReference.CC.ucc.ucc2 import IPUCC2
from tests.pins import assert_pin, blas_identity, recorded_blas

PIN_FILE = pathlib.Path(__file__).resolve().parent / 'data' / 'ip_ucc_pins.json'
#: the SupInf records against the pins here (eV): both converge the roots to residual 1e-7 or below
RECORD_BAR_EV = 1e-6
#: (bch, kmax) of the UCCSD variants
UCCSD_VARIANTS = {'qucc_k2': (2, 2), 'qucc_k3': (2, 3), 'uccsd_m3_k2': (3, 2), 'uccsd_m4_k2': (4, 2)}
#: SupInf aug-cc-pVDZ records (eV): 2p, 2s where recorded
RECORDS_EV = {'qucc_k2': (21.75538664225118, None), 'qucc_k3': (21.364610208014216, None),
              'uccsd_m3_k2': (21.760323503704974, 49.14309578751297),
              'uccsd_m4_k2': (21.76739972741558, 49.14375268812952), 'ucc3': (21.08834136204657, 47.87206690866855),
              'ucc2': (20.412991700029163, None),
              'adc2': (19.823103294482422, None)}


def neon():
    mf = scf.RHF(gto.M(atom='Ne', basis='aug-cc-pvdz', verbose=0))
    mf.conv_tol = 1e-12
    return mf.run()


def compute():
    """{variant: {'e0': total energy or None, 'ip': [2p, 2s] (Ha)}}."""
    GenerateUCC(*[UCCSpec(rank=2, bch=m, kmax=k, spin='restricted') for m, k in UCCSD_VARIANTS.values()],
                UCCSpec(rank=3, bch=4, kmax=3, spin='restricted', truncation='ucc3'), log=None)
    mf = neon()
    out = {}
    for name, (bch, kmax) in UCCSD_VARIANTS.items():
        ucc = (ip_ucc_preset(mf, 'qucc', kmax=kmax, frozen_core=1) if bch == 2
               else IPUCC(mf, rank=2, bch=bch, kmax=kmax, spin='restricted', frozen_core=1))
        e0 = ucc.solve_ground()
        out[name] = dict(e0=e0, ip=[ucc.principal_ip(h)[0] for h in (ucc.homo(), 0)])
    ucc3 = ip_ucc_preset(mf, 'ucc3', frozen_core=1)
    e0 = ucc3.solve_ground()
    out['ucc3'] = dict(e0=e0, ip=[ucc3.principal_ip(h)[0] for h in (ucc3.homo(), 0)])
    for name, rotate in (('ucc2', True), ('adc2', False)):
        ucc2 = IPUCC2(mf, frozen_core=1, rotate=rotate)
        ucc2.solve_ground()
        out[name] = dict(e0=None, ip=[ucc2.principal_ip(h)[0] for h in (ucc2.homo(), 0)])
    return out


def record(path=PIN_FILE):
    """Write the pin file from this machine."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(dict(system='Ne', basis='aug-cc-pvdz', frozen_core=1, blas=blas_identity(), pins=compute()), fh,
                  indent=1)
        fh.write('\n')


@pytest.fixture(scope='module')
def computed():
    return compute()


@pytest.fixture(scope='module')
def pins():
    with open(PIN_FILE) as fh:
        return json.load(fh)['pins']


@pytest.mark.parametrize('name', list(RECORDS_EV))
def test_pins_hold(computed, pins, name):
    blas = recorded_blas(PIN_FILE)
    got, pin = computed[name], pins[name]
    if pin['e0'] is not None:
        assert_pin(got['e0'], pin['e0'], blas, quantity='energy', label=f'{name} E_0')
    assert_pin(got['ip'], pin['ip'], blas, quantity='root', label=f'{name} IPs')


@pytest.mark.parametrize('name', list(RECORDS_EV))
def test_supinf_records_reproduced(computed, name):
    for got, want in zip(computed[name]['ip'], RECORDS_EV[name]):
        if want is not None:
            assert abs(got * HARTREE_TO_EV - want) < RECORD_BAR_EV, (name, got * HARTREE_TO_EV - want)


def test_rotation_moves_the_ucc2_ip_up(computed):
    """The singles rotation raises the Ne 2p IP from IP-ADC(2) towards UCCSD (about 0.6 eV here)."""
    ucc2, adc2 = computed['ucc2']['ip'][0], computed['adc2']['ip'][0]
    assert adc2 < ucc2 < computed['qucc_k2']['ip'][0]
