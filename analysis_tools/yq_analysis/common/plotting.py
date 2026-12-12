"""Shared figure output handling."""
from pathlib import Path


def save_figure(fig, output, **kwargs):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, **kwargs)
    return path
