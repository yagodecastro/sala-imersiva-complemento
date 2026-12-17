"""Complemento do Blender da sala imersiva do ITA: a Sala pronta para soltar, o visor das cinco telas e o render da fita.
Cada parte é um módulo com register e unregister:

- biblioteca: a pasta `biblioteca/`, com a Sala, como biblioteca de assets nas preferências enquanto o complemento está ligado.
- ao_soltar: a coleção marcada (a Sala, as peças de nuvem do Nuvens) chega liberada com Library Override quando é solta do
  Asset Browser.
- camera_da_sala: as medidas do sala.json na câmera da sala inteira (sala_camera.osl), ao abrir e antes de cada render, e o
  enquadramento dela nas câmeras das cinco superfícies (Câmera A a D nas paredes e Câmera E no piso).
- sala_na_memoria: a sala do visor de uma cena sem a Sala no arquivo, só com a câmera da sala inteira, trazida só para a
  memória enquanto o arquivo está aberto e tirada antes de salvar.
- visor: o editor do visor da sala: a janela com a sala simulada, vista do olho do público, e a fita das cinco telas.
- ao_vivo: as cinco telas do visor desenhadas como a 3D View, com o enquadramento da câmera da sala inteira.
- vista_360: a vista de 360° chapada, do olho do público no centro da sala, a partir das cinco telas do visor.
- renderizar: o que sai pelo motor da cena e cria coisas no arquivo: Renderizar a fita e as câmeras da cena.
- marcas: as arestas da sala, a letra de cada parede e o teto, desenhados por cima da vista do olho do visor.
"""
def _partes() -> tuple[object, ...]:
    from . import (
        ao_soltar,
        ao_vivo,
        biblioteca,
        camera_da_sala,
        conferir,
        fontes,
        marcas,
        motor_gpu,
        renderizar,
        sala_na_memoria,
        velocidade,
        visor,
        vista_360,
    )
    return (biblioteca, ao_soltar, camera_da_sala, sala_na_memoria, visor, ao_vivo, vista_360, renderizar, marcas, velocidade, motor_gpu, fontes, conferir)


def register() -> None:
    for parte in _partes():
        parte.register()


def unregister() -> None:
    for parte in reversed(_partes()):
        parte.unregister()
