"""Check filename and stream loading of rectangular and ragged TDI exports."""

import re
from io import StringIO
from pathlib import Path

import numpy as np
import pytest

from Stoner import Data
from Stoner.core.exceptions import StonerLoadError
from Stoner.formats.data.tdi2 import load_tdi2_format


@pytest.mark.parametrize("metadata_count", [0, 1, 3, 6])
@pytest.mark.parametrize("lengths", [(3, 3), (3, 1), (0, 3), (3, 0), (0, 0), (1, 1)])
def test_tdi2_independent_lengths(tmp_path, metadata_count, lengths):
    """Follow the writer's empty-cell layout with independently sized metadata and columns."""
    columns = [np.arange(size) + 10 * index for index, size in enumerate(lengths)]
    rows = ["TDI Format 2.0\tx\ty"]
    for i in range(max(metadata_count, *lengths)):
        metadata = f"entry{i}{{str}}='00{i}'" if i < metadata_count else ""
        values = [str(column[i]) if i < len(column) else "" for column in columns]
        rows.append("\t".join([metadata, *values]))
    source = tmp_path / "lengths.txt"
    source.write_text("\n".join(rows) + "\n", encoding="utf-8")
    loaded = Data(source)
    streamed = Data() << source.read_text()
    for result in (loaded, streamed):
        assert result.shape == (max(lengths), 2)
        assert result.column_headers == ["x", "y"]
        assert result["TDI Format"] == 2.0
        for i in range(metadata_count):
            assert result[f"entry{i}"] == f"00{i}"
        for index, column in enumerate(columns):
            np.testing.assert_equal(result.to_numpy()[:len(column), index], column)
            np.testing.assert_array_equal(np.ma.getmaskarray(result.to_numpy())[:, index],
                                          np.arange(max(lengths)) >= len(column))


@pytest.mark.parametrize("fixture", ["sample-data/TDI_2.0_Format.txt", "tests/Stoner/tdi2-stream.txt"])
def test_tdi2_real_and_writer_fixtures(fixture):
    source = Path(__file__).resolve().parents[3] / fixture
    loaded = Data(source)
    streamed = Data() << source.read_text(encoding="utf-8")
    assert loaded["Loaded as"] == "TDI_2_0"
    assert Path(loaded.filename) == source
    np.testing.assert_equal(loaded.to_numpy(), streamed.to_numpy())
    np.testing.assert_array_equal(np.ma.getmaskarray(loaded.to_numpy()), np.ma.getmaskarray(streamed.to_numpy()))
    assert loaded.column_headers == streamed.column_headers
    for key, value in streamed.metadata.items():
        assert loaded[key] == value
        assert type(loaded[key]) is type(value)


def test_tdi2_saver_round_trips_metadata(tmp_path):
    """Write named metadata entries and load them with their literal types."""
    source = Data(np.array([[1.0, 2.0], [3.0, 4.0]]), column_headers=["x", "y"])
    source["Sample Name{String}"] = "002"
    source["details"] = {"limits": [None, 1.5], "enabled": True}
    source["calibration"] = np.array([[1.0, 2.0], [3.0, 4.0]])
    source["TDI Format"] = 1.5
    path = tmp_path / "metadata.txt"
    source.save(path, as_loaded="TDI_2_0")

    loaded = Data(path)
    assert loaded["Loaded as"] == "TDI_2_0"
    assert loaded["TDI Format"] == 2.0
    assert loaded["Sample Name"] == "002"
    assert loaded["details"] == {"limits": [None, 1.5], "enabled": True}
    assert loaded["calibration"] == [[1.0, 2.0], [3.0, 4.0]]


@pytest.mark.parametrize(
    ("values", "mask"),
    [
        ([[1.0, 2.0]], [[False, False]]),
        ([[1.0, 2.0]], [[False, True]]),
        ([[1.0, 2.0]], [[True, True]]),
        ([[1.0, 2.0], [3.0, 4.0], [np.nan, 6.0], [7.0, 8.0]],
         [[False, True], [True, True], [False, False], [True, True]]),
    ],
)
def test_tdi2_saver_round_trips_data_and_mask(tmp_path, values, mask):
    """Preserve single rows, complete masked rows and unmasked NaN readings."""
    source = Data(np.ma.array(values, mask=mask), column_headers=["x", "y"])
    path = tmp_path / "masked.txt"
    source.save(path, as_loaded="TDI_2_0")

    loaded = Data(path)
    streamed = Data() << path.read_text(encoding="utf-8")
    assert loaded["Loaded as"] == "TDI_2_0"
    for result in (loaded, streamed):
        assert result.column_headers == ["x", "y"]
        data = np.ma.asarray(result.to_numpy())
        np.testing.assert_array_equal(np.ma.getmaskarray(data), mask)
        np.testing.assert_equal(data.compressed(), np.asarray(values)[~np.asarray(mask)])


def test_tdi2_loader_reads_explicit_mask_cells():
    """Read mask markers emitted by earlier Stoner savers."""
    with StringIO("TDI Format 2.0\tx\ty\n\t1\t--\n\t--\t2\n") as stream:
        loaded = load_tdi2_format(Data(), stream)
    np.testing.assert_array_equal(np.ma.getmaskarray(loaded.to_numpy()), [[False, True], [True, False]])


@pytest.mark.parametrize("header", ["TDI Format=Text 1.0", "TDI Format 1.5"])
@pytest.mark.parametrize("metadata_count", [1, 5])
def test_legacy_loader_length_cases(tmp_path, header, metadata_count):
    rows = [f"{header}\tx\ty"]
    for i in range(max(metadata_count, 3)):
        metadata = f"entry{i}{{Double Float}}={i}" if i < metadata_count else ""
        rows.append("\t".join([metadata, str(i) if i < 3 else "", str(i + 10) if i < 2 else ""]))
    source = tmp_path / "legacy.txt"
    source.write_text("\n".join(rows) + "\n")
    loaded = Data(source)
    assert loaded.shape == (3, 2)
    assert loaded["Loaded as"] == "DataFile"
    for i in range(metadata_count):
        assert loaded[f"entry{i}"] == i
    np.testing.assert_equal(loaded.to_numpy()[:, 0], [0, 1, 2])
    assert np.ma.getmaskarray(loaded.to_numpy())[2, 1]


@pytest.mark.parametrize("text", ["Not TDI\tx\n", "TDI Format 2.0\tx\nbad\t1\n",
                                "TDI Format 2.0\tx\n\t1\t2\n"])
def test_loader_rejects_invalid_tdi(text):
    with StringIO(text) as stream:
        with pytest.raises(StonerLoadError):
            load_tdi2_format(Data(), stream)
        assert not stream.closed


@pytest.mark.parametrize(
    ("key", "type_name", "representation"),
    [
        ("entry", "float", "missing_name"),
        ("entry", "float", "1 / 0"),
        ("entry", "list", "[1, 2"),
        ("entry", "NAType", "<NA>"),
        ("entry", "identifier", "0001"),
        ("outputs.details.timestamp", "datetime", "datetime.datetime(2026, 1, 2)"),
    ],
)
def test_loader_retains_unrecognised_metadata(tmp_path, key, type_name, representation):
    """Keep unreadable metadata as text through both normal loading paths."""
    text = (
        "TDI Format 2.0\tx\ty\n"
        f"{key}{{{type_name}}}={representation}\t1\t\n"
        "label{str}='002'\t2\t3\n"
    )
    source = tmp_path / "metadata.txt"
    source.write_text(text, encoding="utf-8")
    warning = rf"Unrecognised TDI 2\.0 metadata.*{re.escape(key)}"
    with pytest.warns(UserWarning, match=warning):
        loaded = Data(source)
    assert loaded["Loaded as"] == "TDI_2_0"
    with StringIO(text) as stream:
        with pytest.warns(UserWarning, match=warning):
            streamed = Data() << stream
        assert not stream.closed
    for result in (loaded, streamed):
        if key == "entry":
            assert result[key] == representation
            assert type(result[key]) is str
        else:
            assert result["outputs"] == {"details": {"timestamp": representation}}
        assert result["label"] == "002"
        assert result.shape == (2, 2)
        np.testing.assert_equal(result.to_numpy()[:, 0], [1, 2])
        assert result.to_numpy().mask[0, 1]
        assert result.to_numpy()[1, 1] == 3


def test_loader_preserves_none_and_nonfinite_metadata():
    """Read non-finite Python float representations in scalar and tuple metadata."""
    with StringIO(
        "TDI Format 2.0\tx\n"
        "empty{NoneType}=None\t1\n"
        "missing{float}=nan\t2\n"
        "limits{tuple}=(-inf, inf)\t3\n"
        "label{str}='nan'\t4\n"
    ) as stream:
        loaded = load_tdi2_format(Data(), stream)
        assert not stream.closed
    assert loaded["empty"] is None
    assert np.isnan(loaded["missing"])
    assert loaded["limits"] == (-np.inf, np.inf)
    assert loaded["label"] == "nan"
