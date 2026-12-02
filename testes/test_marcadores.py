import importlib.util
from dataclasses import dataclass
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("marcadores", Path(__file__).parent.parent / "marcadores.py")
assert _spec is not None and _spec.loader is not None
marcadores = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(marcadores)


@dataclass
class MarcadorFalso:
    camera: object | None


def test_solta_a_camera_durante_o_render_e_devolve_depois_mesmo_com_erro() -> None:
    camera = object()
    preso, livre = MarcadorFalso(camera), MarcadorFalso(None)
    with pytest.raises(RuntimeError), marcadores.soltos_da_camera([preso, livre]):
        assert preso.camera is None
        raise RuntimeError("render falhou")
    assert preso.camera is camera
    assert livre.camera is None
