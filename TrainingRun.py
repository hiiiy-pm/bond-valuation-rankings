"""Offline workflow for Appendix U. Each stage can also run separately."""
from pathlib import Path
import subprocess,sys,argparse
from Run_FRL import compare
ROOT=Path(__file__).resolve().parent
def run(out,paired,cases,jobs):
    for step in ['Fit','Stats','Blocks','Mix','Extra']:
        cmd=[sys.executable,'-B',str(ROOT/('Training'+step+'.py')),'--out',str(out),'--paired',str(paired)]
        if step in ['Fit','Blocks']:cmd+=['--jobs',str(jobs)]
        if step in ['Stats','Extra']:cmd+=['--cases',str(cases)]
        subprocess.run(cmd,check=True)
    refs=sorted((ROOT/'Reported'/'Training').glob('*.csv'))
    assert len(refs)==6
    for f in refs:
        compare(out/f.name,f)
        print('Verified',f.name,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['out','paired','cases']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--jobs',type=int,default=3)
    a=p.parse_args()
    run(a.out,a.paired,a.cases,a.jobs)
