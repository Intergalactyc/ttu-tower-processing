import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ttu_tower import schema
from ttu_tower.io import store


def test_write_fragment_and_read_table_roundtrip(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "b": pd.Categorical(["x", "y"])})
    store.write_fragment(tmp_path, "frag1", df)
    out = store.read_table(tmp_path)
    assert out["a"].tolist() == [1, 2]
    assert out["b"].tolist() == ["x", "y"]


def test_write_fragment_is_atomic_no_tmp_left(tmp_path):
    df = pd.DataFrame({"a": [1]})
    path = store.write_fragment(tmp_path, "frag", df)
    assert path.exists()
    assert not (tmp_path / "frag.parquet.tmp").exists()


def test_read_table_empty_directory(tmp_path):
    assert store.read_table(tmp_path).empty


def test_read_table_missing_directory(tmp_path):
    assert store.read_table(tmp_path / "missing").empty


def test_read_table_null_only_categorical_column_not_dropped(tmp_path):
    # One fragment's "variable" column is entirely null (boom-level flag rows);
    # another's is populated. Naive multi-file schema inference must not drop
    # the populated fragment's real values.
    boom_level = schema.cast("flags", pd.DataFrame({
        "start": [0], "end": [10], "test": ["direction"], "kind": ["quality"],
        "boom": [1], "variable": [None],
    }))
    per_variable = schema.cast("flags", pd.DataFrame({
        "start": [20], "end": [30], "test": ["bounds"], "kind": ["quality"],
        "boom": [1], "variable": ["ue"],
    }))
    store.write_fragment(tmp_path, "a", boom_level)
    store.write_fragment(tmp_path, "b", per_variable)

    out = store.read_table(tmp_path)
    assert len(out) == 2
    assert out.loc[out["test"] == "bounds", "variable"].iloc[0] == "ue"
    assert pd.isna(out.loc[out["test"] == "direction", "variable"].iloc[0])


def test_write_json_atomic(tmp_path):
    store.write_json_atomic(tmp_path / "x.json", {"a": 1})
    assert json.loads((tmp_path / "x.json").read_text()) == {"a": 1}
    assert not (tmp_path / "x.json.tmp").exists()


def test_manifest_write_and_read(tmp_path):
    store.write_manifest_entry(tmp_path / "manifest", "unit1", {"status": "success"})
    store.write_manifest_entry(tmp_path / "manifest", "unit2", {"status": "failed"})
    manifest = store.read_manifest(tmp_path / "manifest")
    assert manifest == {"unit1": {"status": "success"}, "unit2": {"status": "failed"}}


def test_read_manifest_missing_directory(tmp_path):
    assert store.read_manifest(tmp_path / "missing") == {}


def test_read_paths_reads_only_the_given_fragments(tmp_path):
    for key, boom in (("a", 1), ("b", 2), ("c", 3)):
        store.write_fragment(tmp_path, key, pd.DataFrame({"boom": [boom], "value": [float(boom)]}))
    df = store.read_paths([tmp_path / "a.parquet", tmp_path / "c.parquet"])
    assert sorted(df["boom"].tolist()) == [1, 3]


def test_read_paths_empty_list(tmp_path):
    assert store.read_paths([], columns=["boom"]).empty


def test_is_null_reads_a_row_group_that_is_null_throughout(tmp_path):
    # pyarrow's own is_null skips the second group: a dictionary with no values there
    df = pd.DataFrame({"stat": pd.Categorical(["mean", None, None, None]), "value": [1.0, 2.0, 3.0, 4.0]})
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp_path / "a.parquet", row_group_size=2)
    assert store.read_table(tmp_path, filter=store.is_null("stat"))["value"].tolist() == [2.0, 3.0, 4.0]
