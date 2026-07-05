"""
main.py — container/VM entrypoint shim.

Deployment images default to `python /app/main.py`; this project's real
entrypoint is python-service/daemon.py. This shim:

  • adds python-service/ to sys.path and chdirs into it (so the daemon's bare
    imports like `import config` resolve, and logs/ + trades.db land in the
    same place as a direct `python daemon.py` run),
  • runs daemon.py via runpy as __main__, so its full argument parsing,
    flag→config wiring and asyncio.run(main_loop(...)) execute unchanged,
  • defaults to `--live --bankroll 100` when no args are passed, and passes
    through any args you do provide:

        python main.py                                   # live, $100 bankroll
        python main.py --dry-run                         # simulate instead
        python main.py --live --bankroll 1000 --take-profit-enabled --resting-tp-enabled
"""

import os
import runpy
import sys
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parent / "python-service"

if len(sys.argv) <= 1:
    sys.argv[1:] = ["--live", "--bankroll", "100"]

os.chdir(SERVICE_DIR)
sys.path.insert(0, str(SERVICE_DIR))
runpy.run_path(str(SERVICE_DIR / "daemon.py"), run_name="__main__")
