"""Monta a Sala (`arquivo` do montagem.json) a partir das medidas do sala.json e a marca como asset, com a miniatura e o
catálogo da pasta `biblioteca/`, que o complemento põe no Asset Browser.

No olho do público, no centro da sala, uma câmera por superfície (Câmera A a D nas paredes e Câmera E no piso), cada uma
enquadrando a sua superfície inteira: a lente e o deslocamento saem da distância do olho à superfície e de onde ficam as bordas
dela. As paredes vêm na ordem da fita, a primeira no `rumo_da_primeira_parede` e cada uma à direita da anterior, para quem está
dentro; o piso, com a borda de cima da imagem junto da parede `topo_junto_a`. As superfícies entram como contorno, e cada câmera
leva a resolução e o lugar dela no master (o formato que o sala.json define) e a anamorfose. Junto, a câmera da sala inteira, a
do render final (sala_camera.osl).

Confere que gravar não mudou a Sala: objetos, pais, posições, câmeras, propriedades e vértices, lidos antes e depois.

    /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python montagem/montar_sala.py
"""
import json
import math
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
import camera_da_sala
import dados

TABELA = Path(__file__).resolve().parent / "montagem.json"
OSL_DA_SALA = RAIZ / "sala_camera.osl"
CATALOGOS = "blender_assets.cats.txt"
CIMA = Vector((0.0, 0.0, 1.0))
PAREDE_A_NO_OSL = Vector((1.0, 0.0, 0.0))   # sala_camera.osl: x aponta para a parede A
TOLERANCIA_M = 1e-6


@dataclass(frozen=True)
class CameraDaSalaInteira:
    nome: str
    parametros_do_artista: dict[str, float]   # alongamento, perto, aproximacao: os de partida; o horizonte sai do sala.json


@dataclass(frozen=True)
class Montagem:
    objeto_da_sala: str
    objeto_das_medidas: str
    prefixo_da_camera: str
    rumo_da_primeira_parede: tuple[float, float, float]
    sensor_mm: float
    corte_da_camera_m: tuple[float, float]
    tamanho_da_camera: float
    tamanho_do_vazio_da_sala: float
    tamanho_do_vazio_das_medidas: float
    tamanho_do_ponto_de_vista: float
    camera_da_sala_inteira: CameraDaSalaInteira


@dataclass(frozen=True)
class Miniatura:
    lado_px: int
    azimute_graus: float
    elevacao_graus: float
    margem: float                                     # fração do lado deixada livre em volta da sala
    cor_das_superficies: tuple[float, float, float]   # sRGB, de 0 a 1
    cor_das_cameras: tuple[float, float, float]
    alcance_das_cameras_m: float
    espessura_px: int


@dataclass(frozen=True)
class Asset:
    arquivo: Path
    colecao: str
    titulo: str
    catalogo: str
    ao_soltar: str
    miniatura: Miniatura
    montagem: Montagem


@dataclass(frozen=True)
class Enquadramento:
    superficie: dados.Superficie
    cantos: tuple[Vector, Vector, Vector, Vector]   # vistos de dentro: inferior esquerdo, inferior direito, superior direito, superior esquerdo
    giro: Matrix                                    # colunas: direita, cima e para trás da câmera


def _rgb(valores: list[float]) -> tuple[float, float, float]:
    if len(valores) != 3:
        raise ValueError(f"cor precisa de RGB (três números de 0 a 1); veio {valores}")
    return float(valores[0]), float(valores[1]), float(valores[2])


def ler(tabela: Path = TABELA) -> Asset:
    t = json.loads(tabela.read_text(encoding="utf-8"))
    m = t["montagem"]
    x, y, z = (float(v) for v in m["rumo_da_primeira_parede"])
    comeco, fim = (float(v) for v in m["corte_da_camera_m"])
    if z != 0.0 or (x, y) == (0.0, 0.0):
        raise ValueError(f"montagem.rumo_da_primeira_parede precisa ser um rumo no chão (x, y, 0); veio {(x, y, z)}")
    if not 0 < comeco < fim:
        raise ValueError(f"montagem.corte_da_camera_m precisa de (começo, fim), com 0 < começo < fim; veio {(comeco, fim)}")
    camera = m["camera_da_sala_inteira"]
    if "horizonte" in camera:
        raise ValueError("montagem.camera_da_sala_inteira.horizonte não fica no montagem.json: montar_sala.py o calcula do "
                         "sala.json (horizonte_do_olho)")
    montagem = Montagem(str(m["objeto_da_sala"]), str(m["objeto_das_medidas"]), str(m["prefixo_da_camera"]), (x, y, z),
                        float(m["sensor_mm"]), (comeco, fim), float(m["tamanho_da_camera"]),
                        float(m["tamanho_do_vazio_da_sala"]), float(m["tamanho_do_vazio_das_medidas"]),
                        float(m["tamanho_do_ponto_de_vista"]),
                        CameraDaSalaInteira(str(camera["nome"]), {k: float(v) for k, v in camera.items() if k != "nome"}))
    n = t["miniatura"]
    miniatura = Miniatura(int(n["lado_px"]), float(n["azimute_graus"]), float(n["elevacao_graus"]), float(n["margem"]),
                          _rgb(n["cor_das_superficies"]), _rgb(n["cor_das_cameras"]), float(n["alcance_das_cameras_m"]),
                          int(n["espessura_px"]))
    return Asset(RAIZ / str(t["arquivo"]), str(t["colecao"]), str(t["titulo"]), str(t["catalogo"]), str(t["ao_soltar"]),
                 miniatura, montagem)


def id_do_catalogo(caminho: str) -> str:
    """O mesmo caminho dá sempre o mesmo id: a Sala não perde o catálogo quando é montada de novo."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"sala-imersiva-blender/{caminho}"))


def texto_dos_catalogos(caminho: str) -> str:
    """Conteúdo de blender_assets.cats.txt. Cada nível intermediário também vira catálogo, para a árvore abrir no Asset Browser."""
    partes = caminho.split("/")
    niveis = ["/".join(partes[:i]) for i in range(1, len(partes) + 1)]
    return "VERSION 1\n" + "".join(f"{id_do_catalogo(c)}:{c}:{c.replace('/', '-')}\n" for c in niveis)


def enquadramentos(sala: dados.Sala, montagem: Montagem) -> list[Enquadramento]:
    paredes = sala.paredes
    if len(paredes) != 4 or any(abs(paredes[i].largura_m - paredes[i + 2].largura_m) > TOLERANCIA_M for i in (0, 1)):
        raise SystemExit(f"sala.json: a sala é um retângulo, com quatro paredes e as opostas do mesmo comprimento; veio "
                         f"{[(p.nome, p.largura_m) for p in paredes]}")
    fora = Vector(montagem.rumo_da_primeira_parede).normalized()
    base, topo = sala.altura_da_base_m, sala.altura_da_base_m + paredes[0].altura_m
    resultado: list[Enquadramento] = []
    rumos: dict[str, tuple[Vector, Vector]] = {}
    for i, parede in enumerate(paredes):
        direita = fora.cross(CIMA)
        centro = fora * (paredes[(i + 1) % 4].largura_m / 2)
        meia = direita * (parede.largura_m / 2)
        cantos = (centro - meia + CIMA * base, centro + meia + CIMA * base, centro + meia + CIMA * topo, centro - meia + CIMA * topo)
        resultado.append(Enquadramento(parede, cantos, Matrix((direita, CIMA, -fora)).transposed()))
        rumos[parede.nome] = (fora, direita)
        fora = direita
    fora, direita = rumos[sala.topo_do_piso]
    largura, altura = direita * (sala.piso.largura_m / 2), fora * (sala.piso.altura_m / 2)
    cantos = (-largura - altura, largura - altura, largura + altura, -largura + altura)
    resultado.append(Enquadramento(sala.piso, cantos, Matrix((direita, fora, CIMA)).transposed()))
    return resultado


def lente(enquadramento: Enquadramento, olho: Vector, sensor_mm: float) -> tuple[float, float, float]:
    """A distância focal e o deslocamento (shift) que põem os quatro cantos da superfície nos cantos do quadro."""
    para_a_camera = enquadramento.giro.transposed()
    locais = [para_a_camera @ (canto - olho) for canto in enquadramento.cantos]
    distancias = {round(-p.z, 9) for p in locais}
    if len(distancias) != 1 or min(distancias) <= 0:
        raise SystemExit(f'"{enquadramento.superficie.nome}": os cantos não ficam num plano à frente do olho ({distancias})')
    distancia = -locais[0].z
    x0, x1 = min(p.x for p in locais), max(p.x for p in locais)
    y0, y1 = min(p.y for p in locais), max(p.y for p in locais)
    largura = x1 - x0
    return distancia * sensor_mm / largura, (x0 + x1) / 2 / largura, (y0 + y1) / 2 / largura


def vazio(nome: str, tipo: str, tamanho: float, pai: bpy.types.Object | None, colecao: bpy.types.Collection) -> bpy.types.Object:
    objeto = bpy.data.objects.new(nome, None)
    objeto.empty_display_type = tipo
    objeto.empty_display_size = tamanho
    objeto.parent = pai
    colecao.objects.link(objeto)
    return objeto


def horizonte_do_olho(sala: dados.Sala) -> float:
    """O horizonte da vista do público: a altura do olho acima da base da imagem das paredes, em fração da altura dela."""
    return (sala.altura_do_olho_m - sala.altura_da_base_m) / sala.paredes[0].altura_m


def camera_da_sala_inteira(sala: dados.Sala, montagem: Montagem, visor: dados.Visor, pai: bpy.types.Object) -> bpy.types.Object:
    """A câmera do render final: no chão, no meio da sala, girada para a parede A do OSL cair na primeira parede do
    sala.json, com a sala do sala.json e os parâmetros do artista de partida: os do montagem.json e o horizonte do olho."""
    from cycles import osl

    config = montagem.camera_da_sala_inteira
    texto = bpy.data.texts.get(OSL_DA_SALA.name) or bpy.data.texts.new(OSL_DA_SALA.name)
    texto.from_string(OSL_DA_SALA.read_text(encoding="utf-8"))
    camera = bpy.data.cameras.new(config.nome)
    camera.type = "CUSTOM"
    camera.custom_mode = "INTERNAL"
    camera.custom_shader = texto
    camera.clip_start, camera.clip_end = montagem.corte_da_camera_m
    camera.display_size = montagem.tamanho_da_camera
    erros: list[str] = []
    osl.update_custom_camera_shader(camera, lambda tipo, mensagem: erros.append(f"{tipo} {mensagem}") if "ERROR" in tipo else None)
    if erros or not camera_da_sala.eh_da_sala(camera):
        raise SystemExit(f"sala_camera.osl não compilou como câmera da sala: {erros}")
    for chave, valor in config.parametros_do_artista.items():
        camera.cycles_custom[chave] = valor
    camera.cycles_custom["horizonte"] = horizonte_do_olho(sala)
    camera_da_sala.escrever(camera, sala, visor.primeira_parede_da_fita)
    objeto = bpy.data.objects.new(config.nome, camera)
    objeto.parent = pai
    rumo = Vector(montagem.rumo_da_primeira_parede).normalized()
    objeto.rotation_euler.z = math.atan2(rumo.y, rumo.x) - math.atan2(PAREDE_A_NO_OSL.y, PAREDE_A_NO_OSL.x)
    if (objeto.rotation_euler.to_matrix() @ PAREDE_A_NO_OSL - rumo).length > 1e-6:
        raise SystemExit(f"{config.nome}: a parede A do OSL não caiu em rumo_da_primeira_parede {tuple(rumo)}")
    return objeto


def montar(sala: dados.Sala, montagem: Montagem, visor: dados.Visor, colecao: bpy.types.Collection) -> None:
    raiz = vazio(montagem.objeto_da_sala, "PLAIN_AXES", montagem.tamanho_do_vazio_da_sala, None, colecao)
    medidas = vazio(montagem.objeto_das_medidas, "PLAIN_AXES", montagem.tamanho_do_vazio_das_medidas, raiz, colecao)
    medidas[visor.propriedade_da_sala] = dados.ARQUIVO_DA_SALA.name
    # O complemento até a 1.4 lia o tamanho da fita destas propriedades; a 1.5 lê o sala.json.
    medidas["largura_da_fita"] = sala.composicao[0]
    medidas["altura_da_fita"] = sala.paredes[0].altura_px
    olho = CIMA * sala.altura_do_olho_m
    todos = enquadramentos(sala, montagem)
    for e in todos:
        nome = montagem.prefixo_da_camera + e.superficie.nome
        camera = bpy.data.cameras.new(nome)
        camera.sensor_fit = "HORIZONTAL"
        camera.sensor_width = montagem.sensor_mm
        camera.lens, camera.shift_x, camera.shift_y = lente(e, olho, montagem.sensor_mm)
        camera.clip_start, camera.clip_end = montagem.corte_da_camera_m
        camera.display_size = montagem.tamanho_da_camera
        objeto = bpy.data.objects.new(nome, camera)
        objeto.parent = medidas
        objeto.matrix_basis = Matrix.Translation(olho) @ e.giro.to_4x4()
        objeto[visor.propriedade_da_superficie] = e.superficie.nome
        objeto["resolucao_x"] = e.superficie.largura_px
        objeto["resolucao_y"] = e.superficie.altura_px
        objeto["recorte_x"] = e.superficie.x_px
        objeto["recorte_y"] = e.superficie.y_px
        objeto["espelhar_no_visor"] = False
        objeto["anamorfose"] = e.superficie.anamorfose
        colecao.objects.link(objeto)
    colecao.objects.link(camera_da_sala_inteira(sala, montagem, visor, medidas))
    ponto = vazio(visor.ponto_de_vista, "SPHERE", montagem.tamanho_do_ponto_de_vista, medidas, colecao)
    ponto.location = olho
    for e in todos:
        nome = visor.prefixo_da_superficie + e.superficie.nome
        malha = bpy.data.meshes.new(nome)
        malha.from_pydata([tuple(c) for c in e.cantos], [(0, 1), (1, 2), (2, 3), (3, 0)], [])
        malha.update()
        objeto = bpy.data.objects.new(nome, malha)
        objeto.parent = medidas
        objeto.display_type = "WIRE"
        objeto.hide_render = True
        colecao.objects.link(objeto)


def desenhar(coordenadas: np.ndarray, cores: np.ndarray, miniatura: Miniatura) -> np.ndarray:
    """Vista ortográfica dos pontos, de cima e de lado, sobre fundo preto. Cada pixel fica com a cor do ponto mais perto da vista.

    `coordenadas` em metros, já no mundo; `cores` em sRGB, de 0 a 1. Devolve RGBA (lado, lado, 4), linha 0 embaixo.
    """
    azimute, elevacao = math.radians(miniatura.azimute_graus), math.radians(miniatura.elevacao_graus)
    olhar = np.array([math.cos(elevacao) * math.cos(azimute), math.cos(elevacao) * math.sin(azimute), math.sin(elevacao)])
    direita = np.cross((0.0, 0.0, 1.0), olhar)
    direita /= np.linalg.norm(direita)
    cima = np.cross(olhar, direita)
    u, v, profundidade = coordenadas @ direita, coordenadas @ cima, coordenadas @ olhar
    centro_u, centro_v = (u.min() + u.max()) / 2, (v.min() + v.max()) / 2
    escala = (1 - 2 * miniatura.margem) * miniatura.lado_px / max(float(u.max() - u.min()), float(v.max() - v.min()), 1e-6)
    lado = miniatura.lado_px
    coluna = np.clip(((u - centro_u) * escala + lado / 2).astype(np.int64), 0, lado - 1)
    linha = np.clip(((v - centro_v) * escala + lado / 2).astype(np.int64), 0, lado - 1)
    ordem = np.argsort(-profundidade, kind="stable")   # maior profundidade = mais perto de quem olha
    pixel = (linha * lado + coluna)[ordem]
    pixels_usados, primeiro = np.unique(pixel, return_index=True)
    imagem = np.zeros((lado * lado, 4), np.float32)
    imagem[:, 3] = 1.0
    imagem[pixels_usados, :3] = cores[ordem[primeiro]]
    return imagem.reshape(lado, lado, 4)


def segmento_em_pontos(inicio: np.ndarray, fim: np.ndarray, passo_m: float) -> np.ndarray:
    quantos = max(2, int(np.ceil(np.linalg.norm(fim - inicio) / passo_m)) + 1)
    return inicio + np.linspace(0.0, 1.0, quantos)[:, None] * (fim - inicio)


def linhas_da_sala(colecao: bpy.types.Collection, alcance_das_cameras_m: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Segmentos no mundo: as arestas das malhas da coleção (as superfícies) e, de cada câmera do visor, a pirâmide do que
    ela vê, com as arestas do comprimento `alcance_das_cameras_m`. A pirâmide usa a resolução própria da câmera (`resolucao_x`
    e `resolucao_y`), posta na cena só enquanto o quadro da câmera é lido."""
    superficies: list[np.ndarray] = []
    cameras: list[np.ndarray] = []
    cena = bpy.context.scene
    resolucao_da_cena = (cena.render.resolution_x, cena.render.resolution_y)
    for objeto in colecao.all_objects:
        matriz = np.array(objeto.matrix_world, np.float64)
        if objeto.type == "MESH":
            vertices = np.array([tuple(v.co) for v in objeto.data.vertices], np.float64) @ matriz[:3, :3].T + matriz[:3, 3]
            superficies += [np.stack([vertices[a], vertices[b]]) for a, b in (tuple(e.vertices) for e in objeto.data.edges)]
            continue
        if objeto.type != "CAMERA" or objeto.data.type == "CUSTOM":
            continue
        cena.render.resolution_x, cena.render.resolution_y = int(objeto["resolucao_x"]), int(objeto["resolucao_y"])
        quadro = np.array([tuple(canto) for canto in objeto.data.view_frame(scene=cena)], np.float64)
        cena.render.resolution_x, cena.render.resolution_y = resolucao_da_cena
        quadro *= alcance_das_cameras_m / np.linalg.norm(quadro, axis=1).max()
        cantos = quadro @ matriz[:3, :3].T + matriz[:3, 3]
        olho = matriz[:3, 3]
        cameras += [np.stack([olho, canto]) for canto in cantos]
        cameras += [np.stack([cantos[i], cantos[(i + 1) % 4]]) for i in range(4)]
    if not superficies or not cameras:
        raise SystemExit(f"{colecao.name}: a sala devia ter superfícies e câmeras; achei {len(superficies)} arestas e {len(cameras)} linhas de câmera")
    return superficies, cameras


def desenhar_sala(colecao: bpy.types.Collection, miniatura: Miniatura) -> np.ndarray:
    """As linhas viram pontos bem juntos e passam pelo desenho ortográfico; depois cada linha engrossa até `espessura_px`."""
    superficies, cameras = linhas_da_sala(colecao, miniatura.alcance_das_cameras_m)
    todas = np.concatenate(superficies + cameras)
    passo_m = float(np.ptp(todas, axis=0).max()) / (miniatura.lado_px * 2)
    grupos = [(superficies, miniatura.cor_das_superficies), (cameras, miniatura.cor_das_cameras)]
    trechos = [(segmento_em_pontos(s[0], s[1], passo_m), cor) for linhas, cor in grupos for s in linhas]
    coordenadas = np.concatenate([pontos_do_trecho for pontos_do_trecho, _ in trechos])
    cores = np.concatenate([np.tile(np.array(cor, np.float32), (len(pontos_do_trecho), 1)) for pontos_do_trecho, cor in trechos])
    imagem = desenhar(coordenadas, cores, miniatura)
    grossa = imagem.copy()
    for deslocamento_linha in range(miniatura.espessura_px):
        for deslocamento_coluna in range(miniatura.espessura_px):
            grossa[:, :, :3] = np.maximum(grossa[:, :, :3], np.roll(imagem[:, :, :3], (deslocamento_linha, deslocamento_coluna), axis=(0, 1)))
    return grossa


def marcar(colecao: bpy.types.Collection, asset: Asset, ao_soltar: dados.AoSoltar) -> None:
    """Asset sem jeito de importar próprio: vale o da biblioteca (`importar_como` no dados.json, nas preferências)."""
    colecao.asset_mark()
    metadados = colecao.asset_data
    metadados.description = asset.titulo
    metadados.catalog_id = id_do_catalogo(asset.catalogo)
    imagem = desenhar_sala(colecao, asset.miniatura)
    previa = colecao.preview_ensure()
    previa.image_size = imagem.shape[:2]
    previa.image_pixels_float.foreach_set(imagem.ravel())
    colecao[ao_soltar.propriedade] = asset.ao_soltar


def retrato_da_sala(colecao: str) -> list[tuple[object, ...]]:
    """Tudo o que gravar não pode mudar: cada objeto da coleção, com pai, matriz, propriedades, câmera e vértices."""
    retrato: list[tuple[object, ...]] = []
    for objeto in sorted(bpy.data.collections[colecao].all_objects, key=lambda o: o.name):
        camera = objeto.data if objeto.type == "CAMERA" else None
        malha = objeto.data if objeto.type == "MESH" else None
        retrato.append((
            objeto.name, objeto.type, objeto.parent.name if objeto.parent else None,
            tuple(tuple(linha) for linha in objeto.matrix_world), tuple(sorted((k, str(v)) for k, v in objeto.items())),
            None if camera is None else (camera.type, camera.lens, camera.sensor_width, camera.sensor_fit, camera.shift_x,
                                         camera.shift_y, camera.clip_start, camera.clip_end),
            None if malha is None else (tuple(tuple(v.co) for v in malha.vertices), tuple(tuple(e.vertices) for e in malha.edges)),
        ))
    return retrato


def main() -> None:
    asset = ler()
    ao_soltar = dados.ao_soltar()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    colecao = bpy.data.collections.new(asset.colecao)
    bpy.context.scene.collection.children.link(colecao)
    montar(dados.sala(), asset.montagem, dados.visor(), colecao)
    bpy.context.view_layer.update()
    marcar(colecao, asset, ao_soltar)
    antes = retrato_da_sala(asset.colecao)
    asset.arquivo.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(asset.arquivo), compress=True, relative_remap=True)
    (asset.arquivo.parent / CATALOGOS).write_text(texto_dos_catalogos(asset.catalogo), encoding="utf-8")
    bpy.ops.wm.open_mainfile(filepath=str(asset.arquivo))
    if retrato_da_sala(asset.colecao) != antes:
        raise SystemExit("sala: mudou ao gravar")
    gravada = bpy.data.collections[asset.colecao]
    if gravada.preview is None or tuple(gravada.preview.image_size) != (asset.miniatura.lado_px,) * 2:
        raise SystemExit("sala: a miniatura não ficou gravada")
    cameras = [o.name for o in gravada.all_objects if o.type == "CAMERA"]
    print(f"MONTADA {asset.arquivo}: {len(antes)} objetos, câmeras {cameras}; catálogo {asset.catalogo}", flush=True)


if __name__ == "__main__":
    main()
