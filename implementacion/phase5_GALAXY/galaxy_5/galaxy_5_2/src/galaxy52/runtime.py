from pathlib import Path
from galaxy50.runtime import restore as _restore

def restore(path, device='cpu'):
    """JSON paths are strings; the historical loader requires pathlib.Path."""
    return _restore(Path(path), device=device)
