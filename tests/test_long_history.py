"""Bundesbank CSV parsing: description lines skipped, missing values dropped."""

from alpha_lab.data.loaders.long_history import _bundesbank_table


def test_bundesbank_table_keeps_only_dated_values():
    text = '"",KEY,KEY_FLAGS\n"",Gold price,\nunit,DEM,\n1998-12-29,15500,\n1998-12-30,15600,\n1998-12-31,.,No value available\n'
    out = _bundesbank_table(text)
    assert out["value"].tolist() == [15500.0, 15600.0]
    assert str(out.index[-1].date()) == "1998-12-30"
