# -*- coding: utf-8 -*-
"""Load TDI Format 2.0 measurement files.

TDI Format 2.0 is being developed for the ``stoner_measurement`` Python
measurement software. It differs from the earlier format because metadata
dictionaries and lists are flattened into key-value pairs in the first column,
and it uses Python type names rather than LabVIEW type descriptors.
"""

import ast
import re
import warnings
from typing import Any, Union
from pathlib import Path

import numpy as np

from ..decorators import register_loader, register_saver
from ...core.data import Data
from ...core.exceptions import StonerLoadError
from ...tools.file import FileManager, get_filename
from ...tools.typing import Args, Kwargs

_PATH_TOKEN_RE = re.compile(
    r"""
    ([^. \[\]]+)     # dict key
    |                # OR
    \[(\d+)\]        # list index
""",
    re.VERBOSE,
)


_ENTRY_RE = re.compile(
    r"""
    ^(.*?)           # path (non-greedy)
    \{([^}]+)\}      # {typename}
    =(.+)$           # =value
""",
    re.VERBOSE,
)


class _NonFiniteLiterals(ast.NodeTransformer):
    """Recognise the names emitted by repr() for non-finite floats."""

    def visit_Name(self, node):  # pylint: disable=invalid-name
        """Replace supported names with numeric constants."""
        if node.id in {"inf", "nan"}:
            return ast.copy_location(ast.Constant(float(node.id)), node)
        return node


def _parse_entry(entry: str):
    match = _ENTRY_RE.match(entry)
    if not match:
        raise ValueError(f"Invalid entry format: {entry}")
    path, typename, value_str = match.groups()
    try:
        literal = ast.parse(value_str.lstrip(" \t"), mode="eval")
        value = ast.literal_eval(_NonFiniteLiterals().visit(literal))
    except (SyntaxError, ValueError, TypeError):
        warnings.warn(
            f"Unrecognised TDI 2.0 metadata value at {path!r} ({typename}). Preserving its representation as text.",
            stacklevel=2,
        )
        value = value_str
    return path, value


def _parse_path(path: str):
    tokens = []
    for key, index in _PATH_TOKEN_RE.findall(path):
        if key:
            tokens.append(key)
        elif index:
            tokens.append(int(index))
    return tokens


def _ensure_list_size(lst, index):
    while len(lst) <= index:
        lst.append(None)


def _flatten_to_metadata(obj: Any, prefix: str = "") -> list[str]:
    """Recursively flatten a nested dict or list into TDI metadata cell strings.

    Each leaf value is formatted as ``{prefix}{typename}={repr(value)}``.
    Nested dict keys are joined to the prefix with a ``.`` separator; list
    indices use ``[{index}]`` notation.  Any object with an ``.item()`` method
    (e.g. a numpy scalar) is converted to its Python native equivalent before
    formatting so that type names and ``repr`` output are clean.

    Args:
        obj (Any):
            The value to flatten.  Typically the ``dict`` returned by a
            plugin's :meth:`~stoner_measurement.plugins.base_plugin.BasePlugin.to_json`
            method, or a scalar produced by evaluating a ``_values`` expression.

    Keyword Arguments:
        prefix (str):
            Dot-separated key path accumulated by recursive calls.  Pass an
            empty string (the default) to start from the root.

    Returns:
        (list[str]):
            Ordered list of ``"{key}{typename}={repr(value)}"`` strings, one
            per leaf value in *obj*.

    Example:
        >>> _flatten_to_metadata({"a": {"b": 1}, "c": [{"A": 2.0}, {"B": 4}]})
        ['a.b{int}=1', 'c[0].A{float}=2.0', 'c[1].B{int}=4']
        >>> _flatten_to_metadata(42, "x")
        ['x{int}=42']
        >>> _flatten_to_metadata("hello", "s")
        ["s{str}='hello'"]
    """
    entries: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            child = f"{prefix}.{k}" if prefix else str(k)
            entries.extend(_flatten_to_metadata(v, child))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            entries.extend(_flatten_to_metadata(v, f"{prefix}[{i}]"))
    else:
        # Convert numpy scalars (or any object with .item()) to Python natives.
        if hasattr(obj, "item"):
            obj = obj.item()
        typename = type(obj).__name__
        entries.append(f"{prefix}{{{typename}}}={repr(obj)}")
    return entries


def _build_rows(
    metadata: list[str],
    columns: list[tuple[str, np.ndarray]],
) -> list[list[str]]:
    """Build row-wise TDI table data from metadata and numeric columns."""
    header_row = ["TDI Format 2.0"] + [col[0] for col in columns]
    max_data_len = max((len(col[1]) for col in columns), default=0)
    n_rows = max(len(metadata), max_data_len)
    yield header_row
    for i in range(n_rows):
        meta_cell = metadata[i] if i < len(metadata) else ""
        data_cells = [str(col[1][i]) if i < len(col[1]) else "" for col in columns]
        yield [meta_cell] + data_cells


def _inverse_flatten_metadata(entries: list[str]) -> Any:
    root: Union[dict, list, None] = {}

    for entry in entries:
        if not isinstance(entry, str):
            continue
        path, value = _parse_entry(entry)
        tokens = _parse_path(path)

        current = root
        # Parent is a built-in container; each write below is guarded by isinstance.
        parent = None
        parent_key = None

        for i, token in enumerate(tokens):
            is_last = i == len(tokens) - 1

            if isinstance(token, str):
                # Ensure dict
                if not isinstance(current, dict):
                    new_dict = {}
                    if isinstance(parent, list):
                        parent[parent_key] = new_dict  # pylint: disable=unsupported-assignment-operation
                    elif isinstance(parent, dict):
                        parent[parent_key] = new_dict  # pylint: disable=unsupported-assignment-operation
                    else:
                        root = new_dict
                    current = new_dict

                if is_last:
                    current[token] = value
                else:
                    if token not in current or current[token] is None:
                        # Decide next container type
                        next_token = tokens[i + 1]
                        current[token] = [] if isinstance(next_token, int) else {}
                    parent = current
                    parent_key = token
                    current = current[token]

            else:  # list index
                if not isinstance(current, list):
                    new_list = []
                    if isinstance(parent, dict):
                        parent[parent_key] = new_list  # pylint: disable=unsupported-assignment-operation
                    elif isinstance(parent, list):
                        parent[parent_key] = new_list  # pylint: disable=unsupported-assignment-operation
                    else:
                        root = new_list
                    current = new_list

                _ensure_list_size(current, token)

                if is_last:
                    current[token] = value
                else:
                    if current[token] is None:
                        next_token = tokens[i + 1]
                        current[token] = [] if isinstance(next_token, int) else {}
                    parent = current
                    parent_key = token
                    current = current[token]

    return root


def _read_tdi2(data, reader, headers):
    """Read Python-writer TDI 2.0 rows, retaining typed metadata and missing cells."""
    entries = []
    rows = []
    masks = []
    for line in reader:
        cells = line.rstrip("\r\n").split("\t")
        if cells[0].strip():
            entries.append(cells[0])
        values = cells[1:]
        if not any(value.strip() for value in values):
            continue
        if len(values) > len(headers):
            raise ValueError("TDI 2.0 row has more values than column headers")
        values += [""] * (len(headers) - len(values))
        masks.append([not value.strip() for value in values])
        rows.append([float(value) if value.strip() else np.nan for value in values])
    shape = (len(rows), len(headers))
    data.data = np.ma.array(np.asarray(rows).reshape(shape), mask=np.asarray(masks, dtype=bool).reshape(shape))
    data.column_headers = headers
    data["TDI Format"] = 2.0
    for name, value in _inverse_flatten_metadata(entries).items():
        if isinstance(value, str):
            data.metadata[f"{name}{{String}}"] = value
        else:
            data.metadata[name] = value


@register_loader(
    patterns=[(".dat", 8), (".txt", 8), ("*", 8)],
    mime_types=[("application/tsv", 8), ("text/plain", 8), ("text/tab-separated-values", 8)],
    name="TDI_2_0",
    what="Data",
)
def load_tdi2_format(new_data: Data, *args: Args, **kwargs: Kwargs) -> Data:
    """Load TDI 2.0 data and reconstruct nested Python metadata.

    Args:
        new_data (Data):
            A newly instantiated Data object into which the instance will be loaded.
        *args:
            Other arguments are used if filename is not specified.

    Keyword Arguments:
        **kwargs:
            Other keyword arguments are passed to get_filename.

    Returns:
        Data:
            The supplied object containing the loaded data and metadata.

    Raises:
        StonerLoadError:
            Raised if the header is not TDI 2.0 or its rows are malformed.

    Notes:
        Metadata and numerical columns may have different lengths. Missing numeric
        cells are masked. Metadata-only rows do not add data rows. Dotted paths
        and list indices are reconstructed as dictionaries and lists. An
        unrecognised metadata value is kept as text and emits a ``UserWarning``
        identifying its path. The Data left-shift operator shares this parser.
    """
    filename, args, kwargs = get_filename(args, kwargs)
    if filename is None or not filename:
        new_data.get_filename("r")
    else:
        new_data.filename = filename
    with FileManager(new_data.filename, "r", encoding="utf-8", errors="ignore") as datafile:
        line = datafile.readline()
        if line.split("\t", 1)[0].strip() != "TDI Format 2.0":
            raise StonerLoadError("Not a TDI 2.0 File")
        try:
            _read_tdi2(new_data, datafile, [value.strip() for value in line.split("\t")[1:]])
        except (ValueError, SyntaxError) as error:
            raise StonerLoadError(f"Invalid TDI 2.0 file: {error}") from error
    return new_data


@register_saver(
    patterns=[(".dat", 12), (".txt", 12), ("*", 12)],
    name="TDI_2_0",
    what="Data",
)
def save_tdi2_format(save_data: Data, *args: Args, **kwargs: Kwargs) -> Data:
    """Write out a DataFile to a tab delimited tdi text file.

    Args:
        save_data (Data):
            A newly instantiated Data object into which the instance will be loaded.
        *args:
            Other arguments are used if filename is not specified.

    Keyword Arguments:
        **kwargs:
            Other keyword arguments are passed to get_filename.
    """
    filename, args, kwargs = get_filename(args, kwargs)
    metadata = _flatten_to_metadata(save_data.metadata)
    values = save_data.to_numpy()
    columns = [(col, values[:, ix]) for ix, col in enumerate(save_data.column_headers)]

    dest = Path(filename)
    content = "\n".join("\t".join(row) for row in _build_rows(metadata, columns)) + "\n"
    dest.write_text(content, encoding="utf-8")
    save_data.filename = filename
    return save_data
