"""Keep a verified pidfd open across exec into the isolated experiment runtime."""
import importlib
import os
from pathlib import Path
import sys

if __name__=='__main__':
    name,pid,meta=sys.argv[1:]
    if not __debug__ or name not in ('normal_rank','mutual','replicate','rescore','region','reverse','bounded'):
        raise SystemExit(77)
    assert Path.cwd()==Path('/data1/hbcho/biteAssembly/refine/runs/T-017/work')
    pid=int(pid)
    assert pid>1
    runtime=Path('refine/runs/T-017/E001/env/bin/python')
    if Path(sys.executable)==Path('/usr/bin/python3'):
        fd=-1
        try:
            fd=os.pidfd_open(pid)
            os.set_inheritable(fd,True)
        except ProcessLookupError:
            pass
        os.environ['T017_PIDFD']=str(fd)
        os.execv(runtime,[str(runtime),'-Bu','-m','refine.clinical.handoff160_t017',*sys.argv[1:]])
    assert Path(sys.executable)==Path.cwd()/runtime
    fd=int(os.environ.pop('T017_PIDFD'))
    if fd>=0:
        os.set_inheritable(fd,False)
    def inherited(target):
        if target!=pid or fd<0:
            raise ProcessLookupError(target)
        return os.dup(fd)
    if not hasattr(os,'pidfd_open'):
        os.pidfd_open=inherited
    q=importlib.import_module('.queue_'+name+'_t017',package=__package__)
    if name=='normal_rank':
        assert (q.QUEUE/'exit').read_text().strip()=='1'
        assert not Path('/proc',(q.QUEUE/'supervisor.pid').read_text().strip()).exists()
        q.QUEUE=q.OUT.parent/'queue2'
    q.main(pid,meta)
