import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("dados", Path(__file__).parent.parent / "dados.py")
assert _spec is not None and _spec.loader is not None
dados = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dados)

SALA = dados.sala()


@pytest.mark.parametrize("primeira", [p.nome for p in SALA.paredes])
def test_paredes_seguem_a_ordem_da_sala_a_partir_da_primeira_e_o_piso_fica_sob_a_do_topo(primeira: str) -> None:
    lugares = SALA.lugares_na_fita(primeira)
    nomes = [p.nome for p in SALA.paredes]
    inicio = nomes.index(primeira)
    x = 0.0
    for nome in nomes[inicio:] + nomes[:inicio]:
        esquerda, de_cima, largura, _ = lugares[nome]
        assert (esquerda, de_cima) == pytest.approx((x, 0.0))
        x += largura
    esquerda, de_cima, largura, _ = lugares[SALA.piso.nome]
    x_do_topo, _, largura_do_topo, altura_das_paredes = lugares[SALA.topo_do_piso]
    assert de_cima == pytest.approx(altura_das_paredes)
    assert esquerda + largura / 2 == pytest.approx(x_do_topo + largura_do_topo / 2)
    assert 0.0 <= esquerda and esquerda + largura <= x + 1e-9


def test_indice_guardado_pelo_visor_conta_a_partir_da_primeira_parede_de_partida() -> None:
    visor = dados.visor()
    ordem = [p.nome for p in SALA.paredes_da_fita(visor.primeira_parede_da_fita)]
    assert [SALA.primeira_pelo_indice(visor.primeira_parede_da_fita, i) for i in range(len(ordem))] == ordem
    assert SALA.primeira_pelo_indice(visor.primeira_parede_da_fita, 0) == visor.primeira_parede_da_fita


def test_o_piso_sai_na_densidade_dele_e_as_paredes_na_delas() -> None:
    """The floor projectors show fewer pixels per metre than the wall ones, so the floor has its own density in sala.json
    (`piso.pixels_por_metro`) and the walls keep `pixels_por_metro`; each size rounds up to `multiplo_do_master`."""
    import json
    tabela = json.loads((Path(__file__).parent.parent / "sala.json").read_text(encoding="utf-8"))
    m = SALA.multiplo_do_master
    piso = SALA.piso
    assert 0 <= piso.largura_px - round(piso.largura_m * tabela["piso"]["pixels_por_metro"]) < m
    assert 0 <= piso.altura_px - round(piso.altura_m * tabela["piso"]["pixels_por_metro"]) < m
    assert SALA.paredes[0].altura_px - round(tabela["altura_da_projecao_m"] * tabela["pixels_por_metro"]) < m
