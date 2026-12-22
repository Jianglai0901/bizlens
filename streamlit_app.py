"""Streamlit Community Cloud entrypoint.

Deploy at https://share.streamlit.io with main file ``streamlit_app.py``.
The real UI lives in ``src/bizlens/ui/app.py``; this shim puts ``src`` on
the path and runs it.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
runpy.run_path(str(Path(__file__).parent / "src" / "bizlens" / "ui" / "app.py"), run_name="__main__")
