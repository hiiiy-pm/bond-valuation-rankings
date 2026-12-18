"""Compare all seven source-rebuilt summary files with the timing inputs."""
from pathlib import Path
from DataFiles import Folder
import argparse,io
from price_model import read
import pandas as pd

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dir',type=Path,required=True)
    arg=p.parse_args()
    with Folder(Path(__file__).parent/'Timing/Summaries') as z:
        assert len(z.namelist())==7
        for name in z.namelist():
            a=read(arg.dir/name)
            b=read(io.BytesIO(z.read(name)))
            pd.testing.assert_frame_equal(a,b,check_exact=False,rtol=1.e-8,atol=1.e-5,check_dtype=False)
            print(name,len(a),'equal bytes',z.read(name)==(arg.dir/name).read_bytes())
