# Read the expanded files and verify their contents against the inventory.
from pathlib import Path
import json, hashlib
ROOT=Path(__file__).resolve().parent
def check_folder(folder):
    folder=Path(folder).resolve()
    key=folder.relative_to(ROOT).as_posix()
    h=json.loads((ROOT/'DataFiles.json').read_text('utf8'))[key]
    if key!='History':
        assert {p.name for p in folder.iterdir() if p.is_file() and not p.name.startswith('.')}==set(h), key
    for name, expected in h.items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('File content does not match inventory: '+key+'/'+name)
class Folder:
    def __init__(self,folder):
        self.path=Path(folder)
    def __enter__(self):return self
    def __exit__(self,*args):return False
    def namelist(self):
        return sorted(p.name for p in self.path.iterdir() if p.is_file() and not p.name.startswith('.'))
    def read(self,name):
        if Path(name).name!=name:raise ValueError(name)
        return (self.path/name).read_bytes()
def check_all():
    for d in json.loads((ROOT/'DataFiles.json').read_text('utf8')):
        check_folder(ROOT/d)
if __name__=='__main__':
    check_all()
    print('All expanded data files match the inventory.')
