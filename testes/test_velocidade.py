import importlib.util
import sys
import types
from pathlib import Path

PASTA_SALA = Path(__file__).resolve().parent.parent


def _carregar(nome: str):
    spec = importlib.util.spec_from_file_location(f"sala.{nome}", PASTA_SALA / f"{nome}.py")
    assert spec is not None and spec.loader is not None
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[f"sala.{nome}"] = modulo
    spec.loader.exec_module(modulo)
    return modulo


if "sala" not in sys.modules:
    pacote = types.ModuleType("sala")
    pacote.__path__ = [str(PASTA_SALA)]
    sys.modules["sala"] = pacote

# A conta não usa o Blender; o módulo só o importa para medir uma cena.
if "bpy" not in sys.modules:
    sys.modules["bpy"] = types.ModuleType("bpy")

dados = _carregar("dados")
medicao = _carregar("medicao_da_velocidade")


def test_limites_vêm_do_dados_json() -> None:
    limites = dados.limites_de_velocidade()
    assert limites.metros_por_segundo > 0
    assert limites.graus_por_segundo > 0
    assert limites.folga >= 1.0
    assert limites.trecho_minimo_quadros >= 1


def test_detecta_trecho_acima_do_limite_e_corte() -> None:
    limites = dados.LimitesDeVelocidade(
        metros_por_segundo=0.8,
        graus_por_segundo=5.0,
        folga=1.05,
        salto_metros=2.0,
        salto_graus=20.0,
        trecho_minimo_quadros=3,
    )
    fps = 30.0
    # 1..5: slow (0.5 m/s), 6..12: fast (1.5 m/s -> 0.05 m/frame), 13: cut (+5m), 14..16: slow
    amostras: list[tuple[int, tuple[float, float, float], float, float]] = []
    x = 0.0
    for f in range(1, 17):
        if 2 <= f <= 5 or 14 <= f <= 16:
            x += 0.5 / fps
        elif 6 <= f <= 12:
            x += 1.5 / fps
        elif f == 13:
            x += 5.0
        amostras.append((f, (x, 0.0, 0.0), 0.0, 1.0))

    res = medicao.analisar_posicoes(amostras, fps, [(1, "Início"), (6, "Trecho rápido")], limites)
    assert round(res.vmax, 2) == 1.50
    assert len(res.trechos) == 1
    assert res.trechos[0].inicio == 6
    assert res.trechos[0].fim == 12
    assert res.trechos[0].marcador == "Trecho rápido"
    assert len(res.cortes) == 1
    assert res.cortes[0].inicio == 13
    assert res.cortes[0].fim == 13


def test_relatorio_diz_o_maximo_os_trechos_e_os_cortes() -> None:
    limites = dados.LimitesDeVelocidade(0.8, 5.0, 1.05, 2.0, 20.0, 3)
    amostras = [(f, (0.1 * f, 0.0, 0.0), 0.0, 1.0) for f in range(1, 10)] + [(10, (5.0, 0.0, 0.0), 0.0, 1.0)]
    linhas = medicao.relatorio("Cena (Sala)", medicao.analisar_posicoes(amostras, 30.0, [(1, "a")], limites), limites)
    assert linhas[0].startswith("Cena (Sala): vmax 3.00 m/s")
    assert linhas[1].startswith("  2-9 ")
    assert linhas[2] == "  corte no 10 (a)"


def test_marcadores_do_mesmo_quadro_se_desempatam_pelo_nome() -> None:
    limites = dados.LimitesDeVelocidade(0.8, 5.0, 1.05, 2.0, 20.0, 3)
    amostras = [(1, (0.0, 0.0, 0.0), 0.0, 1.0), (2, (5.0, 0.0, 0.0), 0.0, 1.0)]
    res = medicao.analisar_posicoes(amostras, 30.0, [(1, "b"), (1, "a")], limites)
    assert res.cortes[0].marcador == "b"


def test_sala_reduzida_sente_o_mundo_mais_rapido() -> None:
    """Com a sala a 1/5 do tamanho, 0,5 m/s no mundo são 2,5 m/s na medida da sala, e um passo de 1 m vira um salto de 5 m."""
    limites = dados.LimitesDeVelocidade(0.8, 5.0, 1.05, 2.0, 20.0, 3)
    devagar = [(f, (0.5 * f / 30.0, 0.0, 0.0), 0.0, 0.2) for f in range(1, 11)]
    res = medicao.analisar_posicoes(devagar, 30.0, [(1, "a")], limites)
    assert round(res.vmax, 2) == 2.50
    assert len(res.trechos) == 1
    salto = [(1, (0.0, 0.0, 0.0), 0.0, 0.2), (2, (1.0, 0.0, 0.0), 0.0, 0.2)]
    assert len(medicao.analisar_posicoes(salto, 30.0, [(1, "a")], limites).cortes) == 1
