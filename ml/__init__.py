import os

# transformers otherwise fetches GPU kernels from the Hub at run time and executes them; the model has
# to run the code of the pinned library only.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
