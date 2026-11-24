"""Report which long-video segment is currently being generated.

The finite sampler expands one plan into an ordinary acyclic graph, so every
segment becomes a numbered copy of the same node classes. While the queue runs,
all of those copies share one display name and the progress bar gives no hint
about which segment it is working on.

The sampler registers each expanded node id before the graph runs. The nodes
themselves look their id up when they execute and publish one event, so the
frontend can render "segment 3 / 5 - low-resolution sampling" instead of a bare
sampling bar. Anything that is not part of an expanded finite plan is never
registered and therefore never reports.
"""

from __future__ import annotations

PROGRESS_EVENT = "minimax_h3_segment_progress"

# Expanded graphs get a fresh prefix per queued prompt, so entries from earlier
# runs would otherwise pile up. The table is only a lookup for the nodes that are
# about to execute; dropping it wholesale is cheaper than tracking prefixes.
_MAX_ENTRIES = 4096

_positions: dict[str, tuple[int, int]] = {}


def register(node_id, index, total) -> None:
    """Remember that ``node_id`` belongs to segment ``index`` of ``total``."""

    try:
        position = (int(index), int(total))
    except (TypeError, ValueError):
        return
    if position[0] < 1 or position[1] < 1:
        return
    if len(_positions) >= _MAX_ENTRIES:
        _positions.clear()
    _positions[str(node_id)] = position


def position(node_id):
    """Return ``(index, total)`` for a node in a finite plan, else ``None``."""

    return _positions.get(str(node_id))


def forget(node_id=None) -> None:
    """Drop one node, or the whole table when called without an id."""

    if node_id is None:
        _positions.clear()
    else:
        _positions.pop(str(node_id), None)


def node_id(node_cls, value=None):
    """Resolve the id ComfyUI is currently executing for this node.

    ComfyUI hands ``Hidden.unique_id`` to a V3 node as ``cls.hidden.unique_id``
    on a per-execution clone of the class, not as a keyword argument, so a node
    that also declares an optional ``unique_id`` parameter only ever sees its
    default when it is executed by ComfyUI.
    """

    if value is not None:
        return value
    hidden = getattr(node_cls, "hidden", None)
    return getattr(hidden, "unique_id", None)


def report(node_id, stage) -> None:
    """Log and publish the current stage of this node's segment."""

    spot = position(node_id)
    if spot is None:
        return
    index, total = spot
    print(f"[MiniMax H3] Segment {index}/{total}: {stage}", flush=True)
    try:
        from server import PromptServer
    except Exception:
        return
    server = getattr(PromptServer, "instance", None)
    sender = getattr(server, "send_sync", None)
    if not callable(sender):
        return
    payload = {
        "node_id": str(node_id),
        "index": index,
        "total": total,
        "stage": str(stage),
    }
    try:
        sender(PROGRESS_EVENT, payload, getattr(server, "client_id", None))
    except Exception:
        # A dropped progress event must never fail a render that is otherwise
        # healthy, and the console line above already recorded the stage.
        pass


def report_node(node_cls, stage, value=None) -> None:
    """``report`` for a node class that resolves its own execution id."""

    report(node_id(node_cls, value), stage)
