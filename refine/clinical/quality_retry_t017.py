"""Use the E001 reader and isolated output for the D-027 evaluation retry."""
import fcntl
from pathlib import Path
import pandas as pd
from . import quality_t017 as audit

OUT = audit.ROOT/'E014/quality2'
ORIGINAL = audit.freeze


def freeze():
    cfg = ORIGINAL()
    assert cfg['code']=='bc749e94e1fac020581768da93c0f252ef3a3da63ef88cf90e7a1f1a1b9216c9'
    assert pd.__version__=='2.2.3'
    return dict(cfg,reader=audit.digest(Path(__file__)),pandas=pd.__version__)


def parameters(path):
    assert Path(path)==audit.PARAMS
    return pd.read_csv(path,encoding='utf-8-sig').set_index('set',verify_integrity=True).to_dict('index')


if __name__=='__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Only the imported evaluation module in this interpreter sees these overrides.
        audit.OUT = OUT
        audit.table = parameters
        audit.freeze = freeze
        audit.run()
