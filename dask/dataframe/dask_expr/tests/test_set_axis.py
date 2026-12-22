import pandas as pd
import pytest

from dask.dataframe.dask_expr import from_pandas
from dask.dataframe.dask_expr.tests._util import assert_eq


def test_set_axis_columns():
    pdf = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    df = from_pandas(pdf, npartitions=2)

    result = df.set_axis(["a", "b"], axis="columns")

    assert_eq(result, pdf.set_axis(["a", "b"], axis="columns"))
    assert result.divisions == df.divisions
    assert list(df.columns) == ["x", "y"]


def test_set_axis_column_count_mismatch():
    pdf = pd.DataFrame({"x": [1, 2], "y": [3, 4]})
    df = from_pandas(pdf, npartitions=2)

    with pytest.raises(ValueError, match="Length mismatch"):
        df.set_axis(["only_one"], axis=1)


@pytest.mark.parametrize("axis", [0, "index"])
def test_set_axis_index_not_supported(axis):
    pdf = pd.DataFrame({"x": [1, 2]})
    df = from_pandas(pdf, npartitions=2)

    with pytest.raises(NotImplementedError, match="row labels"):
        df.set_axis(["a", "b"], axis=axis)
