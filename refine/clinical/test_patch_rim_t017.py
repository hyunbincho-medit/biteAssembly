"""E056 reuse the full E055 controls without changing old files."""
from unittest.mock import patch
from . import test_rim_t017 as control
from .patch_rim_t017 import classify
from .test_rim_t017 import guard, read, seal

SOURCE = control.OUT
OUT = SOURCE.parent.parent/'E056'/'patch1'


def run():
    guard()
    assert seal(SOURCE)==read(SOURCE/'done.json')==dict(n=18,sha256='050d6d3de46aa44315cc0553ac3c9d40c5cac6b802422a0baa48f88801f47fac')
    with patch.object(control,'classify',classify),patch.object(control,'OUT',OUT):
        control.run()


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
