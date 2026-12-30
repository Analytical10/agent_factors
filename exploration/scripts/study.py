"""前台逐项运行已登记实验，只在内存中复用同一份探索期输入，不写行情。

用 -s -B -m exploration.scripts.study e001_02 启动，后续每次手动输入一个
已登记的脚本名，空行结束。每个模块仍有独立的 -m 入口。不接受任意代码。
"""
import importlib
from pathlib import Path
import re
import sys
import traceback

from exploration.data import load


def run():
    assert sys._agent_write_guard and sys.flags.no_user_site and sys.dont_write_bytecode
    folder = Path(__file__).resolve().parent
    assert folder.parent.parent == Path.cwd()
    data = load(raw=True, extra=("float_mv", "total_mv"), industry=True)
    name = sys.argv[1]
    while name:
        try:
            assert re.fullmatch(r"e[0-9]{3,}_[0-9]{2}", name)
            log = (folder.parent/"research_log.md").read_text(encoding="utf8")
            assert f"scripts/{name}.py" in log.rsplit("**检查点**", 1)[-1]
            src = folder/(name+".py")
            assert src.resolve()==src and src.is_file()
            importlib.invalidate_caches()
            mod = importlib.import_module("."+name, __package__)
            print("start", name, flush=True)
            mod.run(data)
            print("done", name, flush=True)
        except Exception:
            traceback.print_exc()
        try:
            name = input("study> ").strip()
        except EOFError:
            break


if __name__ == "__main__":
    run()
