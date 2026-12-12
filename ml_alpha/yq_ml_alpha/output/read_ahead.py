"""Remote IO with completion-driven scheduling and optional ordered delivery."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from contextvars import copy_context
from queue import SimpleQueue
from threading import Lock, local

SUPPORTS_FIXED_IO_POLICY = True

_lock = Lock()
_pools = {}
_worker = local()


def options(root):
    from . import artifact_io as io
    store = io.backend(root)
    if store is None:
        return {"workers": 1}
    configure = getattr(store, "io_options", None)
    values = configure() if configure else {}
    workers = int(values.get("workers", 50))
    if workers < 1:
        raise ValueError("remote IO workers must be positive")
    return {"workers": workers, "fixed": values.get("fixed", False)}


def _dispatch(function, items, width, write):
    """Refill slots on completion. Only the caller advances the input iterator."""
    with _lock:
        key = (write, width)
        pool = _pools.get(key)
        if pool is None:
            prefix = "remote-write" if write else "remote-read"
            pool = ThreadPoolExecutor(max_workers=width, thread_name_prefix=prefix)
            _pools[key] = pool

    def run(item):
        _worker.active = True
        try:
            return function(item)
        finally:
            _worker.active = False

    finished = SimpleQueue()
    iterator = enumerate(items)
    pending = {}

    def submit_next():
        entry = next(iterator, None)
        if entry is None:
            return False
        index, item = entry
        future = pool.submit(copy_context().run, run, item)
        pending[index] = future
        future.add_done_callback(lambda _, i=index: finished.put(i))
        return True

    try:
        for _ in range(width):
            if not submit_next():
                break
        failed = False
        while pending:
            index = finished.get()
            future = pending.pop(index)
            failed = failed or future.exception() is not None
            if not failed:
                submit_next()
            yield index, future
    finally:
        for future in pending.values():
            future.cancel()
        for future in pending.values():
            if not future.cancelled():
                future.exception()  # Wait for running IO before releasing its context.
        pending.clear()


def completed_map(function, items, *, root, write=False, ordered=False):
    """Yield indexed results. Nested calls stay serial to avoid pool deadlock."""
    width = options(root)["workers"]
    if width == 1 or getattr(_worker, "active", False):
        for index, item in enumerate(items):
            yield index, function(item)
        return
    ready = {}
    cursor = 0
    with closing(_dispatch(function, items, width, write)) as results:
        for index, future in results:
            if not ordered:
                yield index, future.result()
                continue
            # Keep exceptions in input order too, even when later reads fail first.
            ready[index] = future
            while cursor in ready:
                yield cursor, ready.pop(cursor).result()
                cursor += 1


def ordered_map(function, items, *, root, workers=None, write=False):
    """Preserve caller order without counting completed results as active IO."""
    with closing(completed_map(function, items, root=root, write=write, ordered=True)) as results:
        for _, result in results:
            yield result
