# ============================================================================
# 服务器入口，转入 benchmark 主脚本。
# ============================================================================


from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PYTHON_DIR = SCRIPT_DIR.parent
REPO_ROOT = PYTHON_DIR.parent                                                               # 定位仓库根目录，方便服务端脚本找到 release benchmark。

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(1, str(PYTHON_DIR))

default_backend = PYTHON_DIR / "libbptac_pgfast_release.so"                                 # 指定服务端默认加载的 release 版 CUDA 后端库。
os.environ.setdefault("BPTAC_DLL_PATH", str(default_backend))

os.chdir(REPO_ROOT)
runpy.run_path(str(SCRIPT_DIR / "run_bbcode_benchmark_pgfast_release.py"), run_name="__main__") # 把 release benchmark 脚本作为主程序启动。
