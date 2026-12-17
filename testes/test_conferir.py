"""A conferência da cena (conferir.diagnosticar_cena) com cenas, faixas e fontes falsas; o Blender não entra."""
import importlib.util
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent


class _Qualquer:
    def __getattr__(self, _nome: str) -> "_Qualquer":
        return _Qualquer()

    def __call__(self, *_args: object, **_kwargs: object) -> "_Qualquer":
        return _Qualquer()


_falsos = {"bpy": types.ModuleType("bpy"), "mathutils": types.ModuleType("mathutils")}
_falsos["bpy"].types = types.SimpleNamespace(Operator=object)
_falsos["bpy"].props = _falsos["bpy"].data = _Qualquer()
_falsos["bpy"].app = types.SimpleNamespace(handlers=_Qualquer())
_falsos["bpy"].app.handlers.persistent = lambda funcao: funcao
_falsos["mathutils"].Matrix = _falsos["mathutils"].Vector = _Qualquer()
_antes = {n: sys.modules.get(n) for n in (*_falsos, "sala_imersiva_complemento")}
sys.modules.update(_falsos)
_pacote = types.ModuleType("sala_imersiva_complemento")
_pacote.__path__ = [str(RAIZ)]
sys.modules["sala_imersiva_complemento"] = _pacote
_spec = importlib.util.spec_from_file_location("sala_imersiva_complemento.conferir", RAIZ / "conferir.py")
conferir = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(conferir)
dados = sys.modules["sala_imersiva_complemento.dados"]
for _n, _m in _antes.items():
    if _m is None:
        sys.modules.pop(_n, None)
    else:
        sys.modules[_n] = _m

SALA = dados.sala()
LIMITES = dados.imersiva()


@dataclass
class DadosDeCameraFalsos:
    sala: bool = False
    lens: float = 50.0
    clip_start: float = 0.1


@dataclass
class CameraFalsa:
    name: str
    data: DadosDeCameraFalsos = field(default_factory=DadosDeCameraFalsos)
    matrix_world: object = None


@dataclass
class MarcaFalsa:
    usar: bool = False
    tela: str = "Parede A"


@dataclass
class FaixaFalsa:
    name: str
    scene_camera: CameraFalsa | None = None
    scene: object = None
    type: str = "SCENE"
    mute: bool = False
    scene_input: str = "CAMERA"
    sala_imersiva_fonte: MarcaFalsa = field(default_factory=MarcaFalsa)


@dataclass
class ImagemFalsa:
    name: str
    source: str = "FILE"


@dataclass
class FonteFalsa:
    tela: str
    tipo: str = "CAMERA_PROPRIA"
    camera: CameraFalsa | None = None
    montagem: object = None
    imagem: ImagemFalsa | None = None


@dataclass
class EditorFalso:
    strips_all: list[FaixaFalsa]


@dataclass
class CenaFalsa:
    name: str = "Cena"
    frame_start: int = 1
    frame_end: int = 100
    camera: CameraFalsa | None = None
    sala_imersiva_fontes: list[FonteFalsa] = field(default_factory=list)
    sequence_editor: EditorFalso | None = None


@pytest.fixture(autouse=True)
def _camera_da_sala_falsa(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """eh_da_sala e usa_a_sala_inteira pelo campo `sala` dos dados falsos; a imersiva devolve o aviso que o teste põe em `AVISOS_DA_IMERSIVA`."""
    monkeypatch.setattr(conferir.camera_da_sala, "eh_da_sala", lambda d: d.sala)
    monkeypatch.setattr(conferir.camera_da_sala, "usa_a_sala_inteira", lambda camera: camera.data.sala)
    monkeypatch.setattr(conferir.camera_da_sala, "imersiva", lambda *_a: None)
    monkeypatch.setattr(conferir.camera_da_sala, "avisos_da_imersiva", lambda nome, *_a: [f"imersiva {nome}"])
    return []


def _sem_fonte(avisos: list[str]) -> set[str]:
    return {a.split(" não tem fonte")[0].removeprefix("a ") for a in avisos if "não tem fonte" in a}


def test_cena_sem_camera_e_sem_duracao() -> None:
    erros, _ = conferir.diagnosticar_cena(CenaFalsa(frame_start=10, frame_end=5), SALA, LIMITES)
    assert any("dura 0 quadros" in e for e in erros)
    assert any("não tem câmera ativa" in e for e in erros)


def test_camera_comum_sozinha_vai_na_parede_a_e_as_outras_avisam() -> None:
    erros, avisos = conferir.diagnosticar_cena(CenaFalsa(camera=CameraFalsa("Cam")), SALA, LIMITES)
    assert erros == []
    assert _sem_fonte(avisos) == {s.nome for s in (*SALA.paredes[1:], SALA.piso)}


def test_camera_da_sala_cobre_todas() -> None:
    erros, avisos = conferir.diagnosticar_cena(CenaFalsa(camera=CameraFalsa("Sala", DadosDeCameraFalsos(sala=True))), SALA, LIMITES)
    assert erros == [] and avisos == []


def test_imersiva_avisa_e_faixa_larga_cobre_as_paredes() -> None:
    cam = CameraFalsa("Voo")
    cena = CenaFalsa(sala_imersiva_fontes=[FonteFalsa(SALA.paredes[0].nome, "FAIXA_LARGA", cam),
                                           FonteFalsa(SALA.piso.nome, "IMERSIVA", cam)])
    erros, avisos = conferir.diagnosticar_cena(cena, SALA, LIMITES)
    assert erros == []
    assert "imersiva Voo" in avisos
    assert _sem_fonte(avisos) == set()


def test_fontes_com_erro() -> None:
    cena = CenaFalsa(sala_imersiva_fontes=[
        FonteFalsa(SALA.piso.nome, "FAIXA_LARGA", CameraFalsa("C")),
        FonteFalsa(SALA.paredes[1].nome, "IMAGEM_PRONTA"),
        FonteFalsa(SALA.paredes[2].nome, "IMAGEM_PRONTA", imagem=ImagemFalsa("v", "MOVIE")),
        FonteFalsa(SALA.paredes[3].nome),
        FonteFalsa(SALA.paredes[3].nome, camera=CameraFalsa("D")),
    ])
    erros, _ = conferir.diagnosticar_cena(cena, SALA, LIMITES)
    assert any("faixa larga começa numa parede" in e for e in erros)
    assert any("imagem pronta sem imagem" in e for e in erros)
    assert any("só imagem parada" in e for e in erros)
    assert any("não tem câmera, e a cena não tem câmera ativa" in e for e in erros)
    assert any("mais de uma fonte" in e for e in erros)


def test_montagem_sem_marcas_nao_avisa_e_faixa_sem_camera_e_erro() -> None:
    cena = CenaFalsa(sequence_editor=EditorFalso([FaixaFalsa("Ato I", scene=types.SimpleNamespace(camera=None))]))
    erros, avisos = conferir.diagnosticar_cena(cena, SALA, LIMITES)
    assert erros == ["a faixa 'Ato I' não tem câmera"]
    assert avisos == []
