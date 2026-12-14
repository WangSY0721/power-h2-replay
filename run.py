"""Submit the complete PowerH2Replay experiment from a Slurm login node."""

from pathlib import Path
import shutil
import subprocess


def main():
    root = Path(__file__).resolve().parent
    if shutil.which("sbatch") is None:
        raise SystemExit("请在能使用 sbatch 的超算登录节点运行。")
    (root / "results").mkdir(exist_ok=True)
    result = subprocess.run(["sbatch", "run.sh"], cwd=root)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
