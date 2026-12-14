"""Optional two-process CPU check with file rendezvous (avoids Windows libuv)."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    with tempfile.TemporaryDirectory(prefix='eh_ddp_') as tmp:
        # PyTorch FileStore does not decode percent-escaped path components.
        rendezvous = 'file:///' + (Path(tmp)/'rendezvous').as_posix().lstrip('/')
        processes = []
        handles = []
        for rank in (0, 1):
            env = dict(os.environ, RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE='2',
                       DIST_INIT_METHOD=rendezvous, OMP_NUM_THREADS='1', PYTHONUTF8='1')
            handle = (Path(tmp)/f'rank{rank}.log').open('w', encoding='utf-8')
            handles.append(handle)
            processes.append(subprocess.Popen([sys.executable, '-m', 'forecasting.run', 'train',
                '--smoke', '--cpu', '--output', str(Path(tmp)/'run')], env=env, stdout=handle, stderr=handle))
        codes = []
        try:
            codes = [p.wait(timeout=90) for p in processes]
        except subprocess.TimeoutExpired:
            print('DDP timed out; process logs follow')
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill(); process.wait()
            for handle in handles:
                handle.close()
        for rank in (0, 1):
            print((Path(tmp)/f'rank{rank}.log').read_text(encoding='utf-8', errors='replace'))
        if codes != [0, 0]:
            raise RuntimeError(f'DDP failed: {codes}')
        print('Two-process CPU DDP training/validation/checkpoint passed')


if __name__ == '__main__':
    main()
