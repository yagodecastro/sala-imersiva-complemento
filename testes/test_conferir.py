import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

RAIZ = Path(__file__).resolve().parent.parent


class _Qualquer:
    def __getattr__(self, _nome: str) -> "_Qualquer":
        return _Qualquer()

    def __call__(self, *_args: object, **_kwargs: object) -> "_Qualquer":
        return _Qualquer()


_falsos = {"bpy": types.ModuleType("bpy"), "mathutils": types.ModuleType("mathutils")}
_falsos["bpy"].types = SimpleNamespace(Operator=object)
_falsos["bpy"].props = _Qualquer()
_antes = {n: sys.modules.get(n) for n in _falsos}
sys.modules.update(_falsos)
_spec = importlib.util.spec_from_file_location("complemento_conferir_teste", RAIZ / "conferir.py")
# Register fake package so relative import `from . import dados` works.
_pkg = types.ModuleType("sala_imersiva_complemento")
_pkg.__path__ = [str(RAIZ)]
sys.modules["sala_imersiva_complemento"] = _pkg
_spec = importlib.util.spec_from_file_location("sala_imersiva_complemento.conferir", RAIZ / "conferir.py")
conferir = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(conferir)
from sala_imersiva_complemento import dados  # noqa: E402

for _n, _m in _antes.items():
    if _m is None:
        del sys.modules[_n]
    else:
        sys.modules[_n] = _m


def test_diagnosticar_cena_sem_camera_e_duracao_zero() -> None:
    sala = dados.sala()
    cena = SimpleNamespace(frame_start=10, frame_end=5, camera=None, sala_imersiva_fontes=[], sequence_editor=None)
    erros, avisos = conferir.diagnosticar_cena(cena, sala)
    assert "a cena dura 0 quadros" in erros
    assert "a cena não tem câmera ativa" in erros
    assert avisos == []


def test_diagnosticar_cena_avisa_telas_sem_fonte_e_faixa_sem_camera() -> None:
    sala = dados.sala()
    faixa = SimpleNamespace(name="Ato I", type="SCENE", mute=False, scene_camera=None, scene=SimpleNamespace(camera=None))
    cena = SimpleNamespace(
        frame_start=1,
        frame_end=100,
        camera=SimpleNamespace(name="Cam"),
        sala_imersiva_fontes=[],
        sequence_editor=SimpleNamespace(strips_all=[faixa]),
    )
    erros, avisos = conferir.diagnosticar_cena(cena, sala)
    assert 'a faixa "Ato I" não tem câmera' in erros
    assert avisos == []

    cena_padrao = SimpleNamespace(frame_start=1, frame_end=100, camera=SimpleNamespace(name="Cam"), sala_imersiva_fontes=[], sequence_editor=None)
    erros2, avisos2 = conferir.diagnosticar_cena(cena_padrao, sala)
    assert erros2 == []
    assert "Parede B sem fonte" in avisos2
