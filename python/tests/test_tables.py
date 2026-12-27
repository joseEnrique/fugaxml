"""Streams over tables: Arrow, Parquet, pandas, Polars, and asynchronous sources."""
import asyncio

import numpy as np
import pytest

from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream import (ArrowStream, AsyncIterableStream, IterableStream, MultiLabelSchema, NumpyStream, PandasStream, ParquetStream,
                            PolarsStream, Schema)

pd = pytest.importorskip("pandas")
N = 3000


def frame():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"temp": rng.normal(size=N), "colour": rng.choice(["red", "green", "blue"], N), "count": rng.integers(0, 5, N),
                       "flag": rng.random(N) < 0.3})
    df["y"] = np.where((df.temp > 0) ^ (df.colour == "red"), "ok", "fail")
    df.loc[rng.random(N) < 0.05, "temp"] = np.nan
    df.loc[rng.random(N) < 0.05, "colour"] = None
    return df


def expected(df):
    """The encoding written out by hand."""
    colour = df.colour.map({"blue": 0.0, "green": 1.0, "red": 2.0}).to_numpy(dtype=float)
    X = np.column_stack([df.temp.to_numpy(dtype=float), colour, df["count"].to_numpy(dtype=float), df.flag.to_numpy(dtype=float)])
    return X, (df.y == "ok").to_numpy().astype(int)


def rows(stream):
    instances = list(stream)
    return np.array([i.x for i in instances]), np.array([i.y_index for i in instances])


def sources(df, tmp_path):
    """Every table stream that can be built here, by name: a function of the keyword arguments."""
    out = {"pandas": lambda **kw: PandasStream(df, **kw)}
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        table = pa.Table.from_pandas(df)
        pq.write_table(table, tmp_path / "data.parquet")
        out["arrow"] = lambda **kw: ArrowStream(table, **kw)
        out["parquet"] = lambda **kw: ParquetStream(tmp_path / "data.parquet", batch_size=700, **kw)
    except ImportError:
        pass
    try:
        import polars as pl
        def values(column):  # pandas 3 gives a missing string as NaN, which Polars refuses in a string column
            numeric = pd.api.types.is_numeric_dtype(column.dtype)
            return [v if numeric or v == v else None for v in column.to_list()]

        frame = pl.DataFrame({name: values(df[name]) for name in df.columns})  # without pyarrow
        out["polars"] = lambda **kw: PolarsStream(frame, **kw)
    except ImportError:
        pass
    return out


def test_every_table_gives_the_same_instances(tmp_path):
    df = frame()
    X, y = expected(df)
    for name, build in sources(df, tmp_path).items():
        stream = build(target="y")
        schema = stream.get_schema()
        assert schema.feature_names == ["temp", "colour", "count", "flag"], name
        assert schema.get_nominal_attributes() == {"colour": ["blue", "green", "red"]} and schema.get_label_values() == ["fail", "ok"], name
        got_X, got_y = rows(stream)
        assert np.array_equal(got_X, X, equal_nan=True) and np.array_equal(got_y, y), name
        stream.restart()
        assert prequential_evaluation(stream, HoeffdingTree(schema)).cumulative.accuracy() > 75, name
        assert stream.position == N, name


def test_unknown_categories_are_missing_or_an_error_in_every_table(tmp_path):
    df = frame()
    schema = Schema(["temp", "colour"], ["fail", "ok"], {"colour": ["red", "green"]}, "y")  # no blue
    blue_or_missing = int(((df.colour == "blue") | df.colour.isna()).sum())
    for name, build in sources(df, tmp_path).items():
        X, _ = rows(build(schema=schema))
        assert int(np.isnan(X[:, 1]).sum()) == blue_or_missing, name
        assert set(np.unique(X[~np.isnan(X[:, 1]), 1])) == {0.0, 1.0}, name
        with pytest.raises(ValueError, match="'blue' is not one of the categories"):
            rows(build(schema=schema, unknown="error"))
        with pytest.raises(ValueError, match="not a class of the schema"):
            rows(build(schema=Schema(["temp"], ["ok", "other"], None, "y")))
        with pytest.raises(ValueError, match="unknown is"):
            build(schema=schema, unknown="ignore")


def test_regression_multilabel_and_numeric_classes(tmp_path):
    df = frame().dropna(subset=["temp"])
    for name, build in sources(df, tmp_path).items():
        stream = build(target="temp", features=["count", "flag"], target_type="numeric")
        assert stream.get_schema().is_regression() and stream.next_instance().y_value == df.temp.iloc[0], name
        labels = build(schema=MultiLabelSchema(["temp", "count"], ["flag"])).next_instance()
        assert labels.y_labels.tolist() == [int(df.flag.iloc[0])], name
        assert build(target="count", features=["temp"]).get_schema().get_label_values() == ["0", "1", "2", "3", "4"], name
        with pytest.raises(ValueError):
            build()  # neither a schema nor a target


def test_a_frame_stream_is_evaluated_like_arrays():
    df = frame().dropna()
    stream = PandasStream(df, target="y")
    schema = stream.get_schema()
    fast = prequential_evaluation(stream, HoeffdingTree(schema)).cumulative.accuracy()  # the loop in the Rust core, over the arrays
    stream.restart()
    assert fast == prequential_evaluation(stream, HoeffdingTree(schema), optimise=False).cumulative.accuracy() and fast > 75
    stream.seek(10)
    assert len(stream) == len(df) and stream.next_instance().x[0] == df.temp.iloc[10]
    with pytest.raises(ValueError, match="columns not in the data"):
        PandasStream(df, schema=Schema(["temp", "nope"], ["fail", "ok"], None, "y"))


def test_arrow_batches_and_readers(tmp_path):
    pa = pytest.importorskip("pyarrow")
    df = frame()
    table = pa.Table.from_pandas(df)
    X, y = expected(df)
    schema = ArrowStream(table, target="y").get_schema()
    batch = table.to_batches(max_chunksize=500)[0]
    assert len(rows(ArrowStream(batch, schema=schema))[1]) == 500
    reader = ArrowStream(table.to_reader(max_chunksize=400), schema=schema)
    got_X, got_y = rows(reader)
    assert np.array_equal(got_X, X, equal_nan=True) and np.array_equal(got_y, y)
    with pytest.raises(ValueError, match="cannot restart"):
        reader.restart()
    with pytest.raises(ValueError, match="read only once"):
        ArrowStream(table.to_reader(), target="y")
    dictionary = table.set_column(1, "colour", table.column("colour").dictionary_encode())
    assert np.array_equal(rows(ArrowStream(dictionary, target="y"))[0], X, equal_nan=True), "dictionary-encoded strings are categories"

    # A Parquet file is read in batches: only the columns of the schema, and never the whole file.
    import pyarrow.parquet as pq

    pq.write_table(table, tmp_path / "data.parquet", row_group_size=250)
    stream = ParquetStream(tmp_path / "data.parquet", schema=Schema(["temp"], ["fail", "ok"], None, "y"), batch_size=100)
    stream.next_instance()
    assert len(stream._buffer) == 99 and stream._batches.columns == ["temp", "y"]
    assert sum(1 for _ in stream) == N - 1
    stream.restart()
    assert stream.next_instance().x[0] == df.temp.iloc[0] or np.isnan(df.temp.iloc[0])


def test_an_asynchronous_source():
    X = np.random.default_rng(0).normal(size=(40, 3))
    y = (X[:, 0] > 0).astype(int)
    schema = NumpyStream(X, y).get_schema()

    async def source():
        for row, label in zip(X[:10], y[:10]):
            await asyncio.sleep(0)
            yield row, int(label)
        yield X[10:], y[10:]  # a chunk

    async def run():
        stream = AsyncIterableStream(schema, source())
        learner, seen = HoeffdingTree(schema), []
        async for instance in stream:
            learner.predict(instance)
            learner.train(instance)
            seen.append((instance.x, instance.y_index))
        return stream, seen

    stream, seen = asyncio.run(run())
    assert stream.position == 40 and np.array_equal([x for x, _ in seen], X) and [t for _, t in seen] == y.tolist()
    same = list(IterableStream(schema, [(row, int(label)) for row, label in zip(X, y)]))
    assert all(np.array_equal(a.x, x) for a, (x, _) in zip(same, seen))

    async def wrong():
        yield X[0][:2], 0

    async def first():
        return await AsyncIterableStream(schema, wrong()).__anext__()

    with pytest.raises(ValueError, match="3 values"):
        asyncio.run(first())
