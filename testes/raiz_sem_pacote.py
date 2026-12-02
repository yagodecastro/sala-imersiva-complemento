"""Plugin do pytest (pytest.ini): a raiz do repositório é o pacote do complemento, que só importa dentro do Blender, e por
isso o pytest a coleta como pasta comum, sem importar o __init__.py."""
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent


@pytest.hookimpl(tryfirst=True)
def pytest_collect_directory(path: Path, parent: pytest.Collector) -> pytest.Collector | None:
    if path != RAIZ:
        return None
    return pytest.Dir.from_parent(parent, path=path)
