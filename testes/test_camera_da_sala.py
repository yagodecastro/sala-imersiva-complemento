import importlib.util
import math
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent



class Qualquer:
    """Atributo de módulo do Blender que o teste não usa: tipos, handlers e o que o módulo registra ao carregar."""

    def __getattr__(self, _nome: str) -> "Qualquer":
        return Qualquer()

    def __call__(self, *_args: object, **_kwargs: object) -> "Qualquer":
        return Qualquer()


# A escolha da câmera não usa o Blender; o módulo só o importa para mexer nas câmeras.
_falsos = {"bpy": types.ModuleType("bpy"), "mathutils": types.ModuleType("mathutils")}
_falsos["bpy"].types, _falsos["bpy"].data = Qualquer(), Qualquer()
_falsos["bpy"].app = types.SimpleNamespace(handlers=Qualquer())
_falsos["bpy"].app.handlers.persistent = lambda funcao: funcao
_falsos["mathutils"].Matrix = _falsos["mathutils"].Vector = Qualquer()
_antes = {nome: sys.modules.get(nome) for nome in _falsos}
sys.modules.update(_falsos)
_spec = importlib.util.spec_from_file_location("camera_da_sala_em_teste", RAIZ / "camera_da_sala.py")
camera_da_sala = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(camera_da_sala)
for _nome, _modulo in _antes.items():
    if _modulo is None:
        del sys.modules[_nome]
    else:
        sys.modules[_nome] = _modulo


@dataclass
class DadosFalsos:
    type: str
    cycles_custom: dict[str, float] = field(default_factory=dict)


@dataclass(eq=False)
class ObjetoFalso:
    """Um objeto do Blender com o que a escolha lê: nome, tipo, dados, pai e filhos."""
    name: str
    type: str = "EMPTY"
    data: DadosFalsos | None = None
    parent: "ObjetoFalso | None" = None
    filhos: list["ObjetoFalso"] = field(default_factory=list)
    properties: set[str] = field(default_factory=set)

    def __contains__(self, name: str) -> bool:
        return name in self.properties

    @property
    def children_recursive(self) -> list["ObjetoFalso"]:
        return [n for f in self.filhos for n in (f, *f.children_recursive)]

    def filho(self, objeto: "ObjetoFalso") -> "ObjetoFalso":
        objeto.parent = self
        self.filhos.append(objeto)
        return objeto


def camera_da_tela(nome: str) -> ObjetoFalso:
    return ObjetoFalso(nome, "CAMERA", DadosFalsos("PERSP"))


def camera_inteira(nome: str) -> ObjetoFalso:
    return ObjetoFalso(nome, "CAMERA", DadosFalsos("CUSTOM", {"horizonte": 0.0, "alongamento": 1.0}))


def test_camera_de_uma_parede_ativa_da_a_camera_da_sala_inteira_da_mesma_sala() -> None:
    sala = ObjetoFalso("Sala")
    olho = sala.filho(ObjetoFalso("Olho"))
    parede = olho.filho(camera_da_tela("Câmera · Parede A"))
    inteira = olho.filho(camera_inteira("Câmera da sala inteira"))
    assert camera_da_sala.camera_da_sala_de(parede) is inteira


def test_camera_da_sala_inteira_ativa_fica() -> None:
    inteira = ObjetoFalso("Sala").filho(camera_inteira("Câmera da sala inteira"))
    assert camera_da_sala.camera_da_sala_de(inteira) is inteira


def test_camera_comum_sem_sala_interrompe() -> None:
    with pytest.raises(SystemExit, match="0 câmeras da sala inteira"):
        camera_da_sala.camera_da_sala_de(camera_da_tela("CAM"))


def test_camera_de_uma_tela_da_sala_usa_a_sala_inteira() -> None:
    """Regressão (17/12/2026): a câmera ativa do P.1 é a de uma parede da Sala; sem fonte marcada, a fita sai pela câmera da
    sala inteira dessa Sala, e não só pela Parede A."""
    olho = ObjetoFalso("Sala").filho(ObjetoFalso("Olho"))
    parede = olho.filho(camera_da_tela("Câmera · Parede A"))
    olho.filho(camera_inteira("Câmera da sala inteira"))
    assert camera_da_sala.usa_a_sala_inteira(parede)


def test_camera_comum_fora_de_sala_nao_usa_a_sala_inteira() -> None:
    assert not camera_da_sala.usa_a_sala_inteira(camera_da_tela("CAM"))


def test_duas_cameras_da_sala_inteira_na_mesma_sala_param() -> None:
    sala = ObjetoFalso("Sala")
    parede = sala.filho(camera_da_tela("Câmera · Parede A"))
    sala.filho(camera_inteira("Uma"))
    sala.filho(camera_inteira("Outra"))
    with pytest.raises(SystemExit, match="2 câmeras da sala inteira"):
        camera_da_sala.usa_a_sala_inteira(parede)


def test_atualizar_o_osl_preserva_parametros_das_superficies(monkeypatch: pytest.MonkeyPatch) -> None:
    """atualizar_o_osl keeps existing <s>_* per-surface override values after recompiling OSL."""
    class _FakeText:
        def __init__(self, body: str) -> None:
            self._body = body

        def as_string(self) -> str:
            return self._body

        def from_string(self, body: str) -> None:
            self._body = body

    class _FakeDict(dict):
        pass

    dados = types.SimpleNamespace(
        name="Câmera da sala inteira",
        custom_shader=_FakeText("antigo"),
        cycles_custom=_FakeDict({"primeira": 0, "horizonte": 0.62, "a_camera": 1, "piso_lente": 35.0}),
    )

    def _fake_update(cam: object, _cb: object) -> None:
        # Simulate Cycles resetting parameters during shader recompile.
        for k in list(cam.cycles_custom.keys()):
            cam.cycles_custom[k] = 0

    fake_cycles = types.ModuleType("cycles")
    fake_cycles.osl = types.SimpleNamespace(update_custom_camera_shader=_fake_update)
    monkeypatch.setitem(sys.modules, "cycles", fake_cycles)

    assert camera_da_sala.atualizar_o_osl(dados) is True
    assert dados.cycles_custom["horizonte"] == pytest.approx(0.62)
    assert dados.cycles_custom["a_camera"] == 1
    assert dados.cycles_custom["piso_lente"] == pytest.approx(35.0)


def test_olhar_de_camera_nivelada_para_o_mais_y() -> None:
    o = camera_da_sala.olhar((0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
    assert o.rumo == pytest.approx(math.pi / 2)
    assert o.inclinacao == pytest.approx(0.0)
    assert o.rolagem == pytest.approx(0.0)


def test_olhar_separa_inclinacao_e_rolagem() -> None:
    a = math.radians(20.0)
    r = math.radians(5.0)
    frente = (math.cos(a), 0.0, math.sin(a))
    direita = (0.0, -math.cos(r), math.sin(r))
    o = camera_da_sala.olhar(frente, direita)
    assert math.degrees(o.inclinacao) == pytest.approx(20.0)
    assert math.degrees(o.rolagem) == pytest.approx(5.0)
    assert o.rumo == pytest.approx(0.0)


def test_horizonte_da_inclinacao_com_a_sala_do_projeto() -> None:
    spec = importlib.util.spec_from_file_location("dados_em_teste", RAIZ / "dados.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    sala = modulo.sala()
    assert camera_da_sala.horizonte_da_inclinacao(sala, 0.0, 100.0, 1.0) == pytest.approx(0.5)
    distancia = sala.paredes[1].largura_m / 2
    altura = sala.paredes[0].altura_m
    esperado = 0.5 - math.tan(math.radians(10.0)) * distancia / altura
    assert camera_da_sala.horizonte_da_inclinacao(sala, math.radians(10.0), 100.0, 1.0) == pytest.approx(esperado)
    assert camera_da_sala.horizonte_da_inclinacao(sala, math.radians(10.0), 100.0, 1.0) < 0.5


def test_partida_vem_do_montagem_json() -> None:
    p = camera_da_sala.partida()
    assert set(p) == {"alongamento", "perto", "aproximacao"}


def test_room_cameras_and_surface_cameras_are_immersive() -> None:
    surface = camera_da_tela("Wall A")
    surface.properties.add("superficie_da_sala")
    assert camera_da_sala.is_immersive(camera_inteira("Room"), "superficie_da_sala")
    assert camera_da_sala.is_immersive(surface, "superficie_da_sala")


def test_a_hand_made_camera_is_immersive_only_when_declared_or_drawn_as_immersive() -> None:
    camera = camera_da_tela("CAM_wall")
    assert not camera_da_sala.is_immersive(camera, "superficie_da_sala")
    assert camera_da_sala.is_immersive(camera, "superficie_da_sala", declared=["CAM_wall"])
    assert camera_da_sala.is_immersive(camera, "superficie_da_sala", source_type="IMERSIVA")
    assert not camera_da_sala.is_immersive(camera, "superficie_da_sala", source_type="CAMERA_PROPRIA")
