"""The data files the code reads at run time ship in both builds: the Python package (pyproject.toml) and the Blender
extension (blender_manifest.toml)."""
import tomllib
from fnmatch import fnmatch
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
# Files read next to the code at run time (camera_da_sala.MONTAGEM, dados, the OSL).
LIDOS = ("montagem/montagem.json", "sala.json", "dados.json", "sala_camera.osl")


def test_pacote_python_leva_os_dados_lidos() -> None:
    globs = tomllib.loads((RAIZ / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["package-data"][
        "sala_imersiva_complemento"]
    for lido in LIDOS:
        assert (RAIZ / lido).is_file(), lido
        assert any(fnmatch(lido, g) and lido.count("/") == g.count("/") for g in globs), f"{lido} fora do pacote"


def test_extensao_do_blender_leva_os_dados_lidos() -> None:
    excluidos = tomllib.loads((RAIZ / "blender_manifest.toml").read_text(encoding="utf-8"))["build"]["paths_exclude_pattern"]
    for lido in LIDOS:
        caminho = "/" + lido
        assert not any(caminho.startswith(p) if p.endswith("/") else fnmatch(caminho, p) for p in excluidos), \
            f"{lido} excluído da extensão"
