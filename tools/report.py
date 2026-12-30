"""Plain-text tables for benchmark output."""

from collections.abc import Iterable, Sequence
from dataclasses import fields
from statistics import median

from smol_infer.telemetry import ForwardRecord, HostTimes, KernelRecord


def _format_cell(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:,.2f}"
    return str(value)


def format_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    """Align rows under headers: first column left, the rest right."""
    cells = [list(headers), *([_format_cell(value) for value in row] for row in rows)]
    widths = [max(map(len, column)) for column in zip(*cells)]
    lines = [
        "  ".join(
            cell.rjust(width) if index else cell.ljust(width)
            for index, (cell, width) in enumerate(zip(row, widths))
        )
        for row in cells
    ]
    lines.insert(1, "  ".join("-" * width for width in widths))
    return "\n".join(lines)


def format_forwards(records: Sequence[ForwardRecord]) -> str:
    """Median host milliseconds per phase for each kind of forward."""
    phases = [phase.name for phase in fields(HostTimes)]
    by_kind: dict[str, list[ForwardRecord]] = {}
    for record in records:
        by_kind.setdefault(record.kind.value, []).append(record)
    return format_table(
        ("forward", "count", "tokens", *(f"{phase} ms" for phase in phases)),
        (
            (
                kind,
                len(group),
                median(r.token_count for r in group),
                *(median(getattr(r.host, p) for r in group) * 1000 for p in phases),
            )
            for kind, group in by_kind.items()
        ),
    )


def format_kernels(records: Iterable[KernelRecord]) -> str:
    """Table of kernel time; rows overlap when one kernel calls another."""
    return format_table(
        ("kernel", "calls", "host ms", "device ms"),
        (
            (r.name, r.calls, r.host_time * 1000, r.device_time * 1000 or None)
            for r in records
        ),
    )
