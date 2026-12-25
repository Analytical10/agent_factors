"""Additional protection against accidental file mutations in the project Python."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = Path(r"D:\Users\vm200\miniforge3\envs\quant_agent_env")
if Path(sys.prefix).resolve() != ENV:
    raise RuntimeError("Wrong Python prefix")
os.environ["PATH"] = os.pathsep.join([str(ENV), str(ENV / "Library/bin"),
    str(ENV / "Scripts"), os.environ.get("PATH", "")])
os.environ["PYTHONNOUSERSITE"] = "1"
os.environ["CONDA_PREFIX"] = str(ENV)
os.environ["CONDA_DEFAULT_ENV"] = ENV.name
sys.dont_write_bytecode = True
for name in ("TMP", "TEMP", "TMPDIR"):
    os.environ[name] = str(ROOT / ".agent_runtime/tmp")
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache/mpl")
os.environ["INDUSTRY_FILE"] = str(ROOT / ".agent_runtime/zx_ind1.h5")
blocked = [ROOT / ".codex", ROOT / ".git", ROOT / ".agent_runtime/zx_ind1.h5"]

def check_write(target):
    if isinstance(target, int):
        return
    path = Path(os.fsdecode(target)).resolve()
    if not path.is_relative_to(ROOT) or any(path.is_relative_to(d) for d in blocked):
        raise PermissionError(f"Agent read-only path: {path}")

def guard(event, args):
    if event == "open":
        if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_CREAT | os.O_APPEND):
            check_write(args[0])
    elif event in ("os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.utime",
                   "os.truncate", "shutil.rmtree", "os.startfile"):
        check_write(args[0])
    elif event in ("os.rename", "os.link", "os.symlink"):
        check_write(args[0])
        check_write(args[1])

sys.addaudithook(guard)
sys._agent_write_guard = check_write
