import importlib.util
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
