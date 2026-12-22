"""CiMFlow Studio, online demo (Streamlit Community Cloud starts this file).

The same app as studio_app/app.py with the demo limits switched on. On your own computer use
    streamlit run studio_app/app.py
"""
import os
import runpy
import sys

os.environ["CIMFLOW_DEMO"] = "1"
# cloud servers report all cores of the host, but the app may only use 2
os.environ.setdefault("NUMBA_NUM_THREADS", str(min(2, os.cpu_count() or 1)))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "studio_app")
if APP not in sys.path:
    sys.path.insert(0, APP)
runpy.run_path(os.path.join(APP, "app.py"), run_name="__main__")
