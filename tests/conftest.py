import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.pop("GROQ_API_KEY", None)  # tests must not use the network or anyone's quota
os.environ.pop("PADDY_MODEL", None)
