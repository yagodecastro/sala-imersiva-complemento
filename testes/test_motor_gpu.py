"""Tests for dados.motor_gpu configuration loading."""
from pathlib import Path
import sys

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import raiz_sem_pacote  # noqa: E402, F401
import dados  # noqa: E402


def test_motor_gpu_reads_dados_json() -> None:
    """dados.motor_gpu loads all viewport GPU renderer options from dados.json."""
    cfg = dados.motor_gpu()
    assert cfg.malhas is True
    assert cfg.sombras is True
    assert cfg.ssao is True
    assert cfg.neblina is True
    assert cfg.tone_mapping is True
    assert cfg.geometria_dinamica is True
    assert cfg.tamanho_sombra == 2048
    assert cfg.luz_minima_malhas == 0.03
    assert cfg.lod_por_distancia is True
    assert cfg.lod_distancia_m == 40.0
    assert cfg.lod_minimo == 0.15
    assert cfg.ponto_redondo is False
    assert cfg.sombra_pontos == 0.0
    assert cfg.sombra_malhas == 0.0
    assert cfg.ceu_coberto == 0.2
    assert cfg.cosseno_do_sol_nos_pontos == 0.5
    assert cfg.ganho_lampadas == 0.7
