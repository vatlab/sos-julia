#!/usr/bin/env python3

import os
import re

import pandas
from pyarrow import feather

from sos_julia.kernel import sos_Julia


class FakeSoSKernel:
    def warn(self, message):
        raise AssertionError(message)


def test_julia_repr_writes_dataframe_as_feather_v1():
    dataframe = pandas.DataFrame({
        'integer': [1, 2, 3],
        'text': ['one', 'two', 'three'],
    })
    kernel = sos_Julia(FakeSoSKernel())

    expression = kernel._julia_repr(dataframe)
    match = re.fullmatch(r'Feather\.read\("(.*)"\)', expression)
    assert match is not None
    filename = match.group(1)

    try:
        assert open(filename, 'rb').read(4) == b'FEA1'
        pandas.testing.assert_frame_equal(dataframe, feather.read_feather(filename))
    finally:
        os.unlink(filename)
