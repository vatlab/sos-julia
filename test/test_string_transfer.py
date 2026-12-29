#!/usr/bin/env python3
#
# Copyright (c) Bo Peng and the University of Texas MD Anderson Cancer Center
# Distributed under the terms of the 3-clause BSD License.
"""Data transferred between SoS and Julia must not be run as code.

These tests run the generated statements with julia, without a notebook.
"""
import asyncio
import shutil
import subprocess

import pytest
from sos.utils import env

from sos_julia.kernel import julia_init_statements, sos_Julia

pytestmark = pytest.mark.skipif(
    not shutil.which('julia'), reason='Julia is not available')

# the payloads try to create a file called "marker"
STRINGS = [
    '',
    'plain',
    'a\'b"c',
    'O\'Brien $(touch marker) `touch marker`',
    '#{`touch marker`}} %(x)',
    ')\n`touch marker`\n%(',
    '$(run(`touch marker`)) """ $x',
    'x\\\'; system("touch marker"); %',
    'x\'; touch marker; \'',
    'x" + str(open("marker", "w")) + r"',
    'x""" + str(open("marker", "w")) + r"""',
    'line1\nline2\r\n\tend',
    'back\\slash\\n\\',
    '\x03\x04\x15touch marker\n\x1b["',
    'é中😀',
    'long \'"\\$# ' * 60,
]


@pytest.fixture(autouse=True)
def no_marker(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    yield
    assert not (tmp_path / 'marker').exists(), 'data was run as code'


class Kernel:
    """The part of the SoS kernel used by the language module"""

    def __init__(self):
        self.statements = []

    async def run_cell(self, code, *args, **kwargs):
        self.statements.append(code)

    def warn(self, message):
        if str(message).startswith('Failed'):
            raise AssertionError(message)


class JuliaKernel(Kernel):

    def get_response(self, code, *args, **kwargs):
        script = '\n'.join([julia_init_statements, *self.statements, code])
        output = subprocess.run(['julia', '--startup-file=no', '-'], input=script, text=True,
                                capture_output=True, timeout=120, check=True).stdout
        return [('stream', {'text': output})]


def transfer_from_sos(value):
    kernel = JuliaKernel()
    env.sos_dict.set('var', value)
    asyncio.run(sos_Julia(kernel).get_vars(['var']))
    return kernel


def transfer_to_sos(kernel, name):
    return sos_Julia(kernel).put_vars([name])[name]


@pytest.mark.parametrize('value', STRINGS)
def test_string_round_trip(value):
    assert transfer_to_sos(transfer_from_sos(value), 'var') == value


def test_containers():
    value = {STRINGS[6]: [STRINGS[3], STRINGS[9]], STRINGS[10]: STRINGS[2]}
    assert transfer_to_sos(transfer_from_sos(value), 'var') == value


@pytest.mark.parametrize('value', [b'$(run(`touch marker`))', {STRINGS[6]}])
def test_other_types(value):
    kernel = transfer_from_sos(value)
    subprocess.run(['julia', '--startup-file=no', '-'], input='\n'.join(kernel.statements),
                   text=True, check=True)
