import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
# The repository root is the add-on package, whose __init__.py only imports inside Blender: register it as a bare package
# so motor_gpu's relative imports resolve without running __init__.py (and without an installed copy, as on CI).
_PACOTE = types.ModuleType("sala_imersiva_complemento")
_PACOTE.__path__ = [str(RAIZ)]
sys.modules["sala_imersiva_complemento"] = _PACOTE

from sala_imersiva_complemento import dados  # noqa: E402


def _instalar_fakes_blender(monkeypatch: pytest.MonkeyPatch) -> None:
    bpy_fake = types.ModuleType("bpy")
    bpy_fake.types = types.SimpleNamespace(
        Scene=object,
        Object=object,
        PointCloud=object,
        Mesh=object,
        Material=object,
        World=object,
        NodeSocket=object,
        Node=object,
        Depsgraph=object,
        Context=object,
        RenderEngine=object,
        PropertyGroup=object,
        Operator=object,
        Panel=object,
        Image=object,
    )
    bpy_fake.props = types.SimpleNamespace(
        BoolProperty=lambda **kw: kw,
        FloatProperty=lambda **kw: kw,
        IntProperty=lambda **kw: kw,
    )
    bpy_fake.utils = types.SimpleNamespace(register_class=lambda c: None, unregister_class=lambda c: None)
    monkeypatch.setitem(sys.modules, "bpy", bpy_fake)
    monkeypatch.setitem(sys.modules, "gpu", types.ModuleType("gpu"))
    monkeypatch.setitem(sys.modules, "mathutils", types.SimpleNamespace(Matrix=object, Vector=object))


def test_motor_gpu_padrao_vem_de_dados_json(monkeypatch: pytest.MonkeyPatch) -> None:
    _instalar_fakes_blender(monkeypatch)
    sys.modules.pop("sala_imersiva_complemento.motor_gpu", None)
    from sala_imersiva_complemento import motor_gpu

    padrao = dados.motor_gpu()
    assert padrao.modo_leve is False
    assert padrao.fracao_leve == 0.25
    assert motor_gpu.passo_do_modo_leve(padrao) == 1
    assert motor_gpu.passo_do_modo_leve(replace(padrao, modo_leve=True, fracao_leve=0.25)) == 4
    assert motor_gpu.passo_do_modo_leve(replace(padrao, modo_leve=True, fracao_leve=0.5)) == 2
