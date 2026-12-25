import os
import sys

# On macOS, PyTorch and FAISS each load their own OpenMP runtime, and running
# both with several threads crashes the process. These values only work when set
# before either library is imported.
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
