import importlib.util
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from unittest import mock


class Qualquer:
    """Atributo de módulo do Blender que o teste não usa: anotações, tipos e listas de handlers."""

    def __getattr__(self, _nome: str) -> "Qualquer":
        return Qualquer()

    def __call__(self, *_args: object, **_kwargs: object) -> "Qualquer":
        return Qualquer()

    def __or__(self, _outro: object) -> "Qualquer":
        return Qualquer()

    def __ror__(self, _outro: object) -> "Qualquer":
        return Qualquer()

    def __getitem__(self, _chave: object) -> "Qualquer":
        return Qualquer()


class CenaFalsa:
    pass


@dataclass
class ObjetoFalso:
    name_full: str
    visivel: bool = True

    def visible_get(self) -> bool:
        return self.visivel


@dataclass
class AtualizacaoFalsa:
    id: object
    is_updated_geometry: bool = False
    is_updated_transform: bool = False
    is_updated_shading: bool = False


@dataclass
class GrafoFalso:
    updates: list[AtualizacaoFalsa] = field(default_factory=list)


def _carregar(objetos: list[ObjetoFalso]) -> types.ModuleType:
    bpy = types.ModuleType("bpy")
    bpy.types = Qualquer()
    bpy.types.Scene = CenaFalsa
    bpy.app = types.SimpleNamespace(handlers=Qualquer())
    bpy.app.handlers.persistent = lambda funcao: funcao
    bpy.context = types.SimpleNamespace(view_layer=types.SimpleNamespace(objects=objetos))
    pacote = types.ModuleType("sala_falsa")
    pacote.__path__ = []
    visor = types.ModuleType("sala_falsa.visor")
    visor.SALA = visor.VISOR = Qualquer()
    camera = types.ModuleType("sala_falsa.camera_da_sala")
    pacote.visor, pacote.camera_da_sala = visor, camera
    gpu_extras = types.ModuleType("gpu_extras")
    batch = types.ModuleType("gpu_extras.batch")
    batch.batch_for_shader = Qualquer()
    mathutils = types.ModuleType("mathutils")
    mathutils.Matrix = Qualquer()
    gpu = types.ModuleType("gpu")
    gpu.types = Qualquer()
    falsos = {"bpy": bpy, "gpu": gpu, "gpu_extras": gpu_extras, "gpu_extras.batch": batch,
              "mathutils": mathutils, "sala_falsa": pacote, "sala_falsa.visor": visor,
              "sala_falsa.camera_da_sala": camera}
    spec = importlib.util.spec_from_file_location("sala_falsa.ao_vivo", Path(__file__).parent.parent / "ao_vivo.py")
    assert spec is not None and spec.loader is not None
    modulo = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, falsos):
        spec.loader.exec_module(modulo)
    return modulo


def test_o_olho_do_outliner_muda_as_superficies_e_a_cena_sem_mudanca_nao() -> None:
    objetos = [ObjetoFalso("Hangar"), ObjetoFalso("Névoa")]
    ao_vivo = _carregar(objetos)
    da_cena = GrafoFalso([AtualizacaoFalsa(CenaFalsa())])
    ao_vivo._muda_as_superficies(da_cena)
    assert not ao_vivo._muda_as_superficies(da_cena)
    objetos[1].visivel = False
    assert ao_vivo._muda_as_superficies(da_cena)
    assert not ao_vivo._muda_as_superficies(da_cena)


def test_o_visor_processa_uma_superficie_por_desenho_e_recomeca_a_fila() -> None:
    ao_vivo = _carregar([])
    nomes = ["Parede A", "Parede B", "Parede C", "Parede D", "Piso"]

    assert [ao_vivo._superficies_a_desenhar(nomes, False)[0] for _ in nomes] == nomes
    assert ao_vivo._superficies_a_desenhar(nomes, False) == [nomes[0]]


def test_o_visor_desenha_todas_as_superficies_no_play() -> None:
    ao_vivo = _carregar([])
    nomes = ["Parede A", "Parede B", "Parede C", "Parede D", "Piso"]
    assert ao_vivo._superficies_a_desenhar(nomes, False) == [nomes[0]]

    assert ao_vivo._superficies_a_desenhar(nomes, True) == nomes
    assert ao_vivo._superficies_a_desenhar(nomes, False) == [nomes[0]]
