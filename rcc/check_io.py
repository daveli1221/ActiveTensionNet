"""Small create/write/fsync/read/rename/delete check, not a storage stress test."""
import argparse,os,tempfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args()
a.directory.mkdir(parents=True,exist_ok=True)
with tempfile.TemporaryDirectory(prefix='atn_io_check_',dir=a.directory) as d:
 f=Path(d)/'test.bin';payload=b'ATN IO CHECK\n'*8192
 with f.open('wb') as out:out.write(payload);out.flush();os.fsync(out.fileno())
 assert f.read_bytes()==payload
 renamed=f.with_name('renamed.bin');f.rename(renamed);assert renamed.read_bytes()==payload
print('I/O check passed:',a.directory.resolve())
