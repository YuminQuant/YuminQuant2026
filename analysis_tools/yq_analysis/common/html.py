"""Safe JSON embedding and local report publishing."""
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

PAYLOAD = re.compile(r'<script type="application/json" id="report-data">([\s\S]*?)</script>')


def embed_json(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def publish(output, html):
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                prefix=".report-", suffix=".tmp", delete=False) as f:
            pending = Path(f.name)
            f.write(html)
        os.replace(pending, output)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def plot_link(plot, report):
    try:
        return Path(os.path.relpath(plot, report.parent)).as_posix()
    except ValueError:
        return plot.as_uri()
