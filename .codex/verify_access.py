"""Check access using OPEN_EXISTING. Never write to external data."""
import ctypes as c
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

root = Path(__file__).resolve().parents[1]
desktop = root.parent
env = desktop.parent / "miniforge3" / "envs" / "quant_agent_env"
kernel = c.WinDLL("kernel32", use_last_error=True)
kernel.CreateFileW.restype = c.c_void_p

def check(path):
    if not path.exists():
        raise RuntimeError(f"Missing or unreadable: {path}")
    if path.is_dir():
        next(path.iterdir(), None)
    else:
        with path.open("rb") as f:
            f.read(1)
    # FILE_WRITE_DATA / FILE_ADD_FILE and FILE_APPEND_DATA / FILE_ADD_SUBDIRECTORY.
    for right in (2, 4, 0x100, 0x40000):
        h = kernel.CreateFileW(str(path), right, 7, None, 3, 0x02000000, None)
        if h == c.c_void_p(-1).value:
            err = c.get_last_error()
            if err != 5:
                raise c.WinError(err)
        else:
            kernel.CloseHandle(c.c_void_p(h))
            raise RuntimeError(f"Unexpected access {right}: {path}")
    print("Read OK, write/append denied", path)

if Path.cwd().resolve() != root or Path(sys.prefix).resolve() != env:
    raise RuntimeError("Wrong working directory or Python environment")
for path in (root / 'results', root / '.cache', root / '.agent_runtime' / 'tmp'):
    with NamedTemporaryFile(dir=path) as f:
        f.write(b"test")
    print("RW", path)
basic = desktop / "basic_data"
minute = desktop / "min_data" / "min_data_by_l2"
source = desktop / "factor_backtest"
for p in (env, env / "Lib/site-packages", desktop, source, source / "config.py", source / "results", source / ".cache",
          basic, next((basic / "stock_adj_price" / "data_by_date").glob("*.pickle")),
          minute, next(minute.glob("*.parquet")),
          desktop.parent / "miniforge3" / "envs" / "quant_env", root / ".git", root / ".codex"):
    check(p)
if not getattr(sys, '_agent_write_guard', None):
    raise RuntimeError('Python write guard missing')
for path in (env, source / "config.py", basic, minute, desktop / "other", root / ".codex"):
    # Simulate audit events, without invoking any external mutations.
    for event, args in [("os.remove", (path, -1)), ("os.rename", (path, root / "dummy", -1, -1)),
                        ("os.rmdir", (path, -1)), ("open", (path, "w", 1))]:
        try:
            sys.audit(event, *args)
        except PermissionError:
            pass
        else:
            raise RuntimeError(f"Python protection missing: {event}, {path}")
    print("Python mutation guard OK", path)
if (root / ".agent_runtime/zx_ind1.h5").exists():
    print("Local industry snapshot available")
