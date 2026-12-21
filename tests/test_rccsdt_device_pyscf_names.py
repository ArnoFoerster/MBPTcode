"""The device RCCSDT module imports on a pyscf without some of the rccsdt routines it calls, and its route refuses
by name when called.

pyscf 2.14 removed unpack_t3_tri2single_pair_ and accumulate_t3_single2tri_ from pyscf.cc.rccsdt (inlined into a
rewritten compute_r3_tri); the route follows pyscf 2.13's. A fresh interpreter deletes the two names from pyscf's
module before anything imports src.SingleReference.CC.ccsdt.ground.device, then checks:

  1. the module imports, and so does the IP/EA driver that imports it, with MISSING_ROUTINES the two names;
  2. DeviceRCCSDTGroundState.from_mf and a missing routine's own host path refuse (PyscfRoutinesMissing) naming
     them; a routine pyscf still has stays callable.

On the installed pyscf the module's MISSING_ROUTINES lists exactly the routines pyscf.cc.rccsdt lacks.
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pyscf.cc import rccsdt  # noqa: E402

from src.SingleReference.CC.ccsdt.ground import device as rd  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REMOVED = ('unpack_t3_tri2single_pair_', 'accumulate_t3_single2tri_')

PROBE = r'''
import numpy as np
from pyscf.cc import rccsdt
for name in REMOVED:
    if hasattr(rccsdt, name):
        delattr(rccsdt, name)
from src.SingleReference.CC.ccsdt.ground import device as rd
import src.SingleReference.CC.drivers.ip_ea  # noqa: F401 -- imports the device module
assert rd.MISSING_ROUTINES == REMOVED, rd.MISSING_ROUTINES
refused = []
for call in (lambda: rd.DeviceRCCSDTGroundState.from_mf(None),
             lambda: rd.unpack_t3_tri2single_pair_(np.zeros((1, 1, 1, 1)), np.zeros((1, 1, 1)), None, None,
                                                   0, 0, 0, 1, 1)):
    try:
        call()
    except rd.PyscfRoutinesMissing as exc:
        refused.append(str(exc))
assert len(refused) == 2, refused
assert all(REMOVED[0] in text for text in refused), refused
assert REMOVED[1] in refused[0] and 'pyscf 2.13' in refused[0], refused[0]
assert rd._orig('unpack_t3_tri2block_') is rccsdt.unpack_t3_tri2block_
print('ok')
'''


def test_the_module_imports_and_the_route_refuses_without_the_routines():
    code = f'REMOVED = {REMOVED!r}\n' + PROBE
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT, os.environ.get('PYTHONPATH', '')]),
               MPI4PY_RC_INITIALIZE='0')
    out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=env, capture_output=True, text=True,
                         timeout=600)
    assert out.returncode == 0 and out.stdout.strip().endswith('ok'), out.stdout + out.stderr


def test_missing_routines_are_the_ones_this_pyscf_lacks():
    assert rd.MISSING_ROUTINES == tuple(k for k in rd.PYSCF_ROUTINES if not hasattr(rccsdt, k))
    assert set(rd.ORIG) == set(rd.PYSCF_ROUTINES) - set(rd.MISSING_ROUTINES)
