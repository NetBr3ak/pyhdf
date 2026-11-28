import pytest
from numpy.testing import assert_array_equal

from pyhdf.SD import SD, SDC


NATIVE = 0x1000
LITTLE_ENDIAN = 0x4000


def test_read_and_write_native_dataset_before_close(tmp_path):
    path = str(tmp_path / 'native.hdf')
    file = SD(path, SDC.WRITE | SDC.CREATE)
    dataset = file.create('values', SDC.INT16 | NATIVE, (3,))
    try:
        dataset.set([-1234, 0, 1234])
        assert_array_equal(dataset.get(), [-1234, 0, 1234])
    finally:
        dataset.endaccess()
        file.end()

    file = SD(path)
    dataset = file.select('values')
    try:
        assert_array_equal(dataset.get(), [-1234, 0, 1234])
    finally:
        dataset.endaccess()
        file.end()


@pytest.mark.parametrize('storage_format', [0, LITTLE_ENDIAN, NATIVE])
def test_fill_value_and_range(tmp_path, storage_format):
    path = str(tmp_path / 'metadata.hdf')
    file = SD(path, SDC.WRITE | SDC.CREATE)
    dataset = file.create('values', SDC.INT16 | storage_format, (3,))
    try:
        dataset.setfillvalue(-31768)
        dataset.setrange(-257, 1025)
        assert dataset.getfillvalue() == -31768
        assert dataset.getrange() == (-257, 1025)
    finally:
        dataset.endaccess()
        file.end()
