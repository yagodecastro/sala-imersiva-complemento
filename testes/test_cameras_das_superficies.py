"""As câmeras das superfícies seguem o enquadramento da câmera da sala inteira: com um horizonte e um alongamento fora do
físico, os cantos da parede A desenhada pelo sala_camera.osl caem nos cantos da imagem da câmera da Parede A."""
import importlib.util
import math
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parent.parent


class VetorFalso:
    """O pedaço do mathutils.Vector que `camera_da_sala.enquadramentos` usa."""

    def __init__(self, valores: object) -> None:
        self.v = np.asarray(valores, np.float64)

    def dot(self, outro: "VetorFalso") -> float:
        return float(self.v @ outro.v)

    def cross(self, outro: "VetorFalso") -> "VetorFalso":
        return VetorFalso(np.cross(self.v, outro.v))

    def normalized(self) -> "VetorFalso":
        return VetorFalso(self.v / np.linalg.norm(self.v))

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.v))

    def __iter__(self):  # noqa: ANN204
        return iter(self.v)


class MatrizFalsa:
    """O pedaço do mathutils.Matrix que `camera_da_sala.enquadramentos` usa."""

    def __init__(self, linhas: object) -> None:
        self.m = np.array([list(linha) for linha in linhas], np.float64)

    def transposed(self) -> "MatrizFalsa":
        return MatrizFalsa(self.m.T)

    def to_4x4(self) -> "MatrizFalsa":
        m = np.eye(4)
        m[:3, :3] = self.m[:3, :3]
        return MatrizFalsa(m)

    def __matmul__(self, outra: "MatrizFalsa") -> "MatrizFalsa":
        return MatrizFalsa(self.m @ outra.m)

    @staticmethod
    def Translation(deslocamento: tuple[float, float, float]) -> "MatrizFalsa":  # noqa: N802
        m = np.eye(4)
        m[:3, 3] = deslocamento
        return MatrizFalsa(m)


class Qualquer:
    def __getattr__(self, _nome: str) -> "Qualquer":
        return Qualquer()


def _carregar(nome: str, arquivo: Path, falsos: dict[str, types.ModuleType]) -> types.ModuleType:
    antes = {n: sys.modules.get(n) for n in falsos}
    sys.modules.update(falsos)
    try:
        spec = importlib.util.spec_from_file_location(nome, arquivo)
        modulo = importlib.util.module_from_spec(spec)
        sys.modules[nome] = modulo
        spec.loader.exec_module(modulo)
        return modulo
    finally:
        for n, m in antes.items():
            if m is None:
                del sys.modules[n]
            else:
                sys.modules[n] = m


_bpy = types.ModuleType("bpy")
_bpy.types, _bpy.data = Qualquer(), Qualquer()
_bpy.app = types.SimpleNamespace(handlers=Qualquer())
_bpy.app.handlers.persistent = lambda funcao: funcao
_mathutils = types.ModuleType("mathutils")
_mathutils.Vector, _mathutils.Matrix = VetorFalso, MatrizFalsa
camera_da_sala = _carregar("camera_da_sala_superficies", RAIZ / "camera_da_sala.py", {"bpy": _bpy, "mathutils": _mathutils})
dados = _carregar("dados_superficies", RAIZ / "dados.py", {})


@dataclass
class DadosDaCamera:
    type: str
    cycles_custom: dict[str, float] = field(default_factory=dict)
    sensor_width: float = 36.0
    sensor_fit: str = "HORIZONTAL"
    lens: float = 50.0
    shift_x: float = 0.0
    shift_y: float = 0.0
    clip_start: float = 0.05
    clip_end: float = 500.0
    library: None = None


@dataclass(eq=False)
class Objeto:
    name: str
    type: str
    data: DadosDaCamera | None = None
    parent: "Objeto | None" = None
    children: list["Objeto"] = field(default_factory=list)
    propriedades: dict[str, str] = field(default_factory=dict)

    def __contains__(self, chave: str) -> bool:
        return chave in self.propriedades

    def __getitem__(self, chave: str) -> str:
        return self.propriedades[chave]

    def evaluated_get(self, _grafo: object) -> "Objeto":
        return self


@dataclass
class RenderFalso:
    resolution_x: int
    resolution_y: int
    pixel_aspect_x: float = 1.0
    pixel_aspect_y: float = 1.0


@dataclass
class CenaFalsa:
    objects: list[Objeto]
    camera: Objeto
    render: RenderFalso


def test_camera_da_parede_mostra_a_parede_desenhada_pela_camera_da_sala_inteira() -> None:
    sala = dados.sala()
    propriedade = dados.visor().propriedade_da_superficie
    horizonte, alongamento, aproximacao = 0.25, 125.0, 1.0
    medidas = Objeto("Sala.001", "EMPTY")
    inteira = Objeto("Câmera da sala inteira", "CAMERA", DadosDaCamera("CUSTOM", {
        "horizonte": horizonte, "alongamento": alongamento, "aproximacao": aproximacao, "perto": 0.5}), medidas)
    superficies = [Objeto(f"Câmera · {s.nome}", "CAMERA", DadosDaCamera("PERSP"), medidas, propriedades={propriedade: s.nome})
                   for s in (*sala.paredes, sala.piso)]
    medidas.children = [inteira, *superficies]
    a = superficies[0]
    largura_px, altura_px = sala.paredes[0].largura_px, sala.paredes[0].altura_px
    cena = CenaFalsa([medidas, inteira, *superficies], a, RenderFalso(largura_px, altura_px))

    assert camera_da_sala.seguir_na_cena(cena, None, sala, propriedade) == len(superficies)

    # O desenho do sala_camera.osl na parede A: x para a parede, a direita da imagem para -y, z para cima, a partir do olho.
    comprimento, largura = sala.paredes[0].largura_m, sala.paredes[1].largura_m
    altura_desenhada = sala.paredes[0].altura_m * 100.0 / alongamento
    olho_desenhado = horizonte * altura_desenhada
    lente = a.data
    proporcao = lente.lens / lente.sensor_width
    altura_sobre_largura = altura_px * cena.render.pixel_aspect_y / (largura_px * cena.render.pixel_aspect_x)
    for coluna in (0.0, 1.0):
        for de_cima in (0.0, 1.0):
            u = (coluna - 0.5) * comprimento
            v = (altura_desenhada - olho_desenhado) - de_cima * altura_desenhada
            distancia = largura / 2 * aproximacao
            x = proporcao * u / distancia - lente.shift_x
            y = proporcao * v / distancia - lente.shift_y
            assert x == pytest.approx(coluna - 0.5, abs=1e-9)
            assert y == pytest.approx((0.5 - de_cima) * altura_sobre_largura, abs=1e-9)
    assert lente.clip_start == 0.5
    # Fora do físico (olho / altura), a câmera não pode ter ficado como a Sala a monta.
    assert not math.isclose(horizonte, sala.altura_do_olho_m / sala.paredes[0].altura_m)
    # Escrever de novo não muda nada: o handler do depsgraph não se chama sem fim.
    assert camera_da_sala.seguir_na_cena(cena, None, sala, propriedade) == 0
