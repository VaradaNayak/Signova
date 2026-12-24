"""Run the SIGNOVA API on an interface reachable from Android emulators.

From the repository root, run: python -m backend.run
"""

import uvicorn


if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="0.0.0.0", port=5000)
