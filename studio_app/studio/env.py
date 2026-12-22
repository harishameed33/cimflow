"""Find the CiMFlow package: installed (pip install -e), CIMFLOW_PATH, the repository root, or a sibling 'cimflow' folder."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(HERE)


def ensure_cimflow():
    try:
        import cimflow  # noqa: F401
        return cimflow
    except ImportError:
        pass
    candidates = [os.environ.get("CIMFLOW_PATH", ""),
                  os.path.join(APP_DIR, ".."),
                  os.path.join(APP_DIR, "..", "cimflow"),
                  os.path.join(APP_DIR, "cimflow")]
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "cimflow", "__init__.py")):
            sys.path.insert(0, os.path.abspath(c))
            import cimflow
            return cimflow
    raise ImportError("CiMFlow not found. Install it (pip install -e <cimflow folder>) "
                      "or set CIMFLOW_PATH to the folder that contains the 'cimflow' package.")
