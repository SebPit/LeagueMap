"""LeagueMap — live League of Legends minimap perception."""

import os

# .pt files are pickles and can run code when loaded. This makes Ultralytics accept only
# model data. It is read when ultralytics is imported, so it has to be set first.
os.environ.setdefault("ULTRALYTICS_SAFE_LOAD", "True")
