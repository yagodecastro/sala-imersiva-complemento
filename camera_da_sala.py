"""A câmera da sala inteira (`sala_camera.osl`, a do render final) com as medidas da sala do sala.json, e o enquadramento de
cada superfície por ela, que o visor usa para desenhar a fita igual ao render.

A câmera guarda dois tipos de parâmetro. Os da sala (medidas, olho do público, tamanhos em pixels e a parede que abre a
fita, `primeira`) não são dela: este módulo os escreve a partir do sala.json e da cena ao abrir um arquivo e antes de cada
render, antes de desenhar. A `primeira` é a do *Começar por* do visor de cada cena
(`primeira_da_cena`). Os do artista (`horizonte`, `alongamento`, `perto`, `aproximacao`) ficam na câmera e não são tocados.

A câmera de um arquivo feito com um `sala_camera.osl` mais antigo recebe o deste complemento, compilado de novo, ao abrir e
antes de cada render (`atualizar_o_osl`), como o artista faria recarregando o texto; os valores dela ficam.

As cinco câmeras das superfícies da Sala (Câmera A a D nas paredes e Câmera E no piso, irmãs da câmera da sala inteira) seguem o
enquadramento dela (`seguir_na_cena`): a lente, o deslocamento e o corte de cada uma saem da mesma conta do visor
(`enquadramentos`), com o Horizonte, o Alongamento, a Aproximação e o Perto da câmera da sala inteira no quadro atual, e a
proporção de pixel da cena, quando ela olha por uma superfície, também. O lugar e o giro delas não mudam: o olho do público
e o rumo de cada superfície não dependem desses parâmetros. Isso acontece ao abrir o arquivo, antes de cada render, ao mudar
de quadro e quando a câmera da sala inteira muda.

Na Sala dos artistas, as câmeras chegam com os dados vinculados; ao soltar a Sala e ao abrir um arquivo, os dados da câmera
da sala inteira e das câmeras das superfícies são liberados também (`liberar_os_dados`).

Uma câmera é da sala quando é do tipo personalizado (OSL) e tem os parâmetros `horizonte` e `alongamento`. Câmera vinculada
de outro arquivo não se escreve: ela recebe os valores no arquivo dela.

Sem importar nada do complemento, para os scripts que rodam no Blender sem ele ligado o carregarem sozinho, pelo caminho.
"""
from __future__ import annotations

import json
import math
from collections.abc import Collection, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import bpy
from mathutils import Matrix, Vector

if TYPE_CHECKING:
    from .dados import Imersiva as ImersivaDados
    from .dados import Sala, Visor

OSL_DA_SALA = Path(__file__).resolve().parent / "sala_camera.osl"
PARAMETROS_DO_ARTISTA = ("horizonte", "alongamento")
GRUPO_DO_VISOR = "visor_da_sala"            # a propriedade da cena com as opções do visor (visor.py)
PRIMEIRA_NO_VISOR = "primeira_da_fita"      # o Começar por, dentro dela
PARAMETROS_DO_ENQUADRAMENTO = ("horizonte", "alongamento", "aproximacao", "perto")
TOLERANCIA = 1e-6   # relativa: o Blender guarda lente, deslocamento e corte em float de 32 bits


class Lente(NamedTuple):
    """O que uma câmera comum precisa para cobrir um quadro a 1 m: a distância focal, os deslocamentos e a proporção de
    pixel (x, y) da cena com que a resolução cobre o quadro inteiro."""
    lens: float
    shift_x: float
    shift_y: float
    proporcao: tuple[float, float]


def valores_da_sala(sala: Sala, primeira: str) -> dict[str, float | int]:
    """Os parâmetros da sala, na ordem do OSL: a parede A dá o comprimento, a B a largura, os pixels são os do master, e
    `primeira` vira a posição da parede no sala.json."""
    a, b = sala.paredes[0], sala.paredes[1]
    return {"comprimento": a.largura_m, "largura": b.largura_m, "altura": a.altura_m, "olho": sala.altura_do_olho_m,
            "px_longa": a.largura_px, "px_curta": b.largura_px, "px_altura": a.altura_px, "px_piso": sala.piso.altura_px,
            "px_largura": sala.composicao[0], "px_largura_do_piso": sala.piso.largura_px,
            "primeira": [p.nome for p in sala.paredes].index(sala.paredes_da_fita(primeira)[0].nome)}


def eh_da_sala(dados: bpy.types.Camera) -> bool:
    return dados.type == "CUSTOM" and all(p in dados.cycles_custom for p in PARAMETROS_DO_ARTISTA)


def is_immersive(camera: bpy.types.Object, surface_property: str, *, source_type: str = "",
                 declared: Collection[str] = ()) -> bool:
    """Whether what `camera` draws is the room around the audience (screens A to E), not an ordinary shot: the room camera,
    a surface camera of a Sala (it has `surface_property`), a source drawn as IMERSIVA (`source_type`, fontes.py), or a
    camera made by hand for a wall, which only its take knows about and names in `declared`."""
    if source_type == "IMERSIVA" or camera.name in declared:
        return True
    return camera.type == "CAMERA" and (eh_da_sala(camera.data) or surface_property in camera)


def _da_sala_debaixo(ativa: bpy.types.Object) -> tuple[bpy.types.Object, list[bpy.types.Object]]:
    raiz = ativa
    while raiz.parent is not None:
        raiz = raiz.parent
    return raiz, [o for o in raiz.children_recursive if o.type == "CAMERA" and eh_da_sala(o.data)]


def usa_a_sala_inteira(ativa: bpy.types.Object) -> bool:
    """Se a cena cuja câmera ativa é `ativa` sai pela câmera da sala inteira: a `ativa` é ela, ou é a câmera de uma tela de
    uma Sala com uma câmera da sala inteira (camera_da_sala_de). Com mais de uma debaixo da mesma Sala, para."""
    if eh_da_sala(ativa.data):
        return True
    raiz, da_sala = _da_sala_debaixo(ativa)
    if len(da_sala) > 1:
        raise SystemExit(f'debaixo de "{raiz.name}" há {len(da_sala)} câmeras da sala inteira; é preciso uma')
    return len(da_sala) == 1


def camera_da_sala_de(ativa: bpy.types.Object) -> bpy.types.Object:
    """A câmera da sala inteira que desenha a cena cuja câmera ativa é `ativa`: ela mesma, ou, quando a ativa é a câmera de
    uma tela da Sala (o artista olhando por uma parede), a única câmera da sala inteira da mesma Sala, isto é, debaixo do
    objeto de cima da `ativa`."""
    if eh_da_sala(ativa.data):
        return ativa
    raiz, da_sala = _da_sala_debaixo(ativa)
    if len(da_sala) != 1:
        raise SystemExit(f'a câmera da cena, "{ativa.name}", não é a câmera da sala inteira, e debaixo de "{raiz.name}" há '
                         f"{len(da_sala)} câmeras da sala inteira (com os parâmetros {PARAMETROS_DO_ARTISTA} do "
                         "sala_camera.osl); é preciso uma")
    return da_sala[0]


def atualizar_o_osl(dados: bpy.types.Camera) -> bool:
    """Põe na câmera o `sala_camera.osl` deste complemento, se o texto dela for outro ou se ela ainda não foi compilada com
    ele, e a compila de novo, devolvendo os valores que ela tinha (a compilação pode zerá-los). Devolve se compilou."""
    osl_novo = OSL_DA_SALA.read_text(encoding="utf-8")
    texto = dados.custom_shader
    if texto.as_string() == osl_novo and "primeira" in dados.cycles_custom:
        return False
    from cycles import osl
    valores = dict(dados.cycles_custom.items())
    if texto.as_string() != osl_novo:
        texto.from_string(osl_novo)
    erros: list[str] = []
    osl.update_custom_camera_shader(dados, lambda tipo, mensagem: erros.append(f"{tipo} {mensagem}") if "ERROR" in tipo else None)
    if erros:
        raise RuntimeError(f'sala_camera.osl não compilou na câmera "{dados.name}": {erros}')
    for chave, valor in valores.items():
        if chave in dados.cycles_custom:
            dados.cycles_custom[chave] = valor
    return True


def primeira_da_cena(cena: bpy.types.Scene, sala: Sala, visor: Visor) -> str:
    """A parede que abre a fita na cena: a do *Começar por* do visor. Sem o complemento registrado (os scripts de fora, com
    --factory-startup), lida do que a cena guardou; se a cena nunca mexeu nele, a `primeira_parede_da_fita` do dados.json,
    o padrão dele."""
    if GRUPO_DO_VISOR in cena.bl_rna.properties:
        return str(getattr(getattr(cena, GRUPO_DO_VISOR), PRIMEIRA_NO_VISOR))
    guardadas = cena.bl_system_properties_get()
    grupo = None if guardadas is None else guardadas.get(GRUPO_DO_VISOR)
    indice = 0 if grupo is None else int(grupo.get(PRIMEIRA_NO_VISOR, 0))
    return sala.primeira_pelo_indice(visor.primeira_parede_da_fita, indice)


def escrever(dados: bpy.types.Camera, sala: Sala, primeira: str) -> None:
    """Escreve na câmera os parâmetros da sala que estiverem diferentes."""
    for chave, valor in valores_da_sala(sala, primeira).items():
        if chave not in dados.cycles_custom:
            raise KeyError(f'a câmera "{dados.name}" não tem o parâmetro "{chave}" de sala_camera.osl: o OSL dela é de antes')
        if dados.cycles_custom[chave] != valor:
            dados.cycles_custom[chave] = valor


def liberar_os_dados(objetos: Iterable[bpy.types.Object], propriedade_da_superficie: str) -> int:
    """Câmera de uma Sala liberada (Library Override) com os dados ainda vinculados, a da sala inteira ou a de uma
    superfície (com a propriedade `propriedade_da_superficie`): libera também os dados, como o artista faria no Outliner
    (Library Override > Make no dado da câmera), para o horizonte e o alongamento serem editados e animados na câmera da
    sala inteira e a lente das superfícies a seguir. Devolve quantas."""
    liberadas = 0
    for objeto in objetos:
        if objeto.type != "CAMERA" or objeto.override_library is None or objeto.data.library is None:
            continue
        if not (eh_da_sala(objeto.data) or propriedade_da_superficie in objeto):
            continue
        objeto.data = objeto.data.override_create(remap_local_usages=True)
        liberadas += 1
    return liberadas


def enquadramentos(sala: Sala, parametros: dict[str, float]) -> dict[str, tuple[Matrix, tuple[float, float, float, float]]]:
    """De cada superfície, a câmera comum que dá a mesma imagem que sala_camera.osl: a matriz dela no espaço da câmera da
    sala inteira (no chão, x para a parede A, z para cima) e o quadro (esquerda, direita, baixo, cima) a 1 m dela.

    No OSL, o raio sai do olho, `olho` metros acima da câmera, para um ponto de um plano (a parede ou o piso do desenho, de
    `altura * 100 / alongamento` de altura, com o olho na fração `horizonte` dela), com o eixo que vai até o plano
    multiplicado pela `aproximacao`. Cada pixel cai num ponto do plano na proporção dele: é uma câmera comum, com o quadro
    deslocado e esticado, e não uma imitação."""
    if sala.topo_do_piso != sala.paredes[0].nome:
        raise ValueError(f"sala_camera.osl põe a borda de cima do piso junto da {sala.paredes[0].nome}; o sala.json diz {sala.topo_do_piso}")
    v = valores_da_sala(sala, sala.paredes[0].nome)   # a primeira parede não muda o enquadramento de cada superfície
    comprimento, largura = float(v["comprimento"]), float(v["largura"])
    altura_desenhada = float(v["altura"]) * 100.0 / parametros["alongamento"]
    olho_desenhado = parametros["horizonte"] * altura_desenhada
    meio = altura_desenhada / 2 - olho_desenhado
    meia_altura = Vector((0.0, 0.0, altura_desenhada / 2))
    ap = parametros["aproximacao"]
    # O centro de cada plano e os vetores do centro à borda direita e à de cima, como o OSL os calcula. Os eixos de cada
    # superfície vêm da sala (dados.Sala.surface_axes).
    distancias = (largura / 2, comprimento / 2, largura / 2, comprimento / 2)
    meias_larguras = (comprimento / 2, largura / 2, comprimento / 2, largura / 2)
    eixos = sala.surface_axes()

    def ao_longo(eixo: tuple[int, int, int], comprimento_m: float, altura_m: float = 0.0) -> Vector:
        return Vector((eixo[0] * comprimento_m, eixo[1] * comprimento_m, eixo[2] * comprimento_m + altura_m))

    planos = {parede.nome: (ao_longo(eixos[parede.nome].forward, distancia_da_parede * ap, meio),
                            ao_longo(eixos[parede.nome].right, meia_largura), meia_altura)
              for parede, distancia_da_parede, meia_largura in zip(sala.paredes, distancias, meias_larguras)}
    do_piso = eixos[sala.piso.nome]
    planos[sala.piso.nome] = (ao_longo(do_piso.forward, olho_desenhado * ap), ao_longo(do_piso.right, comprimento / 2),
                              ao_longo(do_piso.up, largura / 2))
    olho = Matrix.Translation((0.0, 0.0, float(v["olho"])))
    resultado: dict[str, tuple[Matrix, tuple[float, float, float, float]]] = {}
    for nome, (centro, direita, cima) in planos.items():
        frente = direita.cross(cima).normalized()   # para trás da câmera, o z dela
        distancia = -centro.dot(frente)
        giro = Matrix((direita.normalized(), cima.normalized(), frente)).transposed().to_4x4()
        x, y = centro.dot(direita.normalized()), centro.dot(cima.normalized())
        resultado[nome] = (olho @ giro, ((x - direita.length) / distancia, (x + direita.length) / distancia,
                                         (y - cima.length) / distancia, (y + cima.length) / distancia))
    return resultado


MONTAGEM = Path(__file__).resolve().parent / "montagem" / "montagem.json"


class Olhar(NamedTuple):
    """Para onde uma câmera comum olha, em radianos: o rumo no chão (0 no +x do mundo, crescendo para o +y), a inclinação
    para cima (positiva) ou para baixo, e a rolagem, o quanto a direita da imagem sobe (positiva) ou desce."""
    rumo: float
    inclinacao: float
    rolagem: float


def olhar(frente: tuple[float, float, float], direita: tuple[float, float, float]) -> Olhar:
    """O Olhar de uma câmera pela direção em que ela olha (o -z dela no mundo) e pela direita da imagem (o x dela)."""
    fx, fy, fz = frente
    horizontal = math.hypot(fx, fy)
    inclinacao = math.atan2(fz, horizontal)
    rumo = math.atan2(fy, fx) if horizontal > 1e-9 else 0.0
    # A direita nivelada é a frente no chão girada 90° no sentido horário; a rolagem é quanto a direita sai dela para cima.
    rolagem = math.asin(max(-1.0, min(1.0, direita[2] / math.sqrt(sum(c * c for c in direita)))))
    return Olhar(rumo, inclinacao, rolagem)


def partida(montagem: Path = MONTAGEM) -> dict[str, float]:
    """Os parâmetros do artista de partida da câmera da sala inteira (`camera_da_sala_inteira` do montagem.json): o
    Alongamento, o Perto e a Aproximação com que a Sala nova é montada."""
    camera = json.loads(montagem.read_text(encoding="utf-8"))["montagem"]["camera_da_sala_inteira"]
    return {chave: float(camera[chave]) for chave in ("alongamento", "perto", "aproximacao")}


def horizonte_da_inclinacao(sala: Sala, inclinacao: float, alongamento: float, aproximacao: float) -> float:
    """O Horizonte que põe o centro da imagem da Parede A na `inclinacao` (radianos, para cima positiva): o centro dela fica
    a `meio = altura_desenhada / 2 - horizonte * altura_desenhada` do olho, à distância da parede (`largura / 2 *
    aproximacao`, como em `enquadramentos`), e tan(inclinacao) = meio / distância. Fora de 0 a 1, o horizonte sai da
    parede: quem chama decide se limita."""
    v = valores_da_sala(sala, sala.paredes[0].nome)
    altura_desenhada = float(v["altura"]) * 100.0 / alongamento
    distancia = float(v["largura"]) / 2 * aproximacao
    return 0.5 - math.tan(inclinacao) * distancia / altura_desenhada


class Imersiva(NamedTuple):
    """A câmera da sala inteira equivalente a uma câmera comum: onde ela fica no mundo (no chão, embaixo do olho, x para a
    Parede A, z para cima), os parâmetros do artista para `enquadramentos` e o que foi ignorado ou limitado."""
    na_cena: Matrix
    valores: dict[str, float]
    olhar: Olhar
    horizonte_pedido: float


def imersiva(matriz: Matrix, sala: Sala, perto: float, montagem: Path = MONTAGEM) -> Imersiva:
    """A fonte imersiva de uma câmera comum com a `matriz` no mundo (TASK-373, Yago, 17/12/2026): a posição dela é o olho
    do público, o rumo aponta a Parede A, a inclinação vira o Horizonte (limitado a 0 a 1) e a rolagem é ignorada. O
    Alongamento e a Aproximação são os de partida (montagem.json) e o Perto é o corte da própria câmera."""
    m3 = matriz.to_3x3()
    frente = m3 @ Vector((0.0, 0.0, -1.0))
    direita = m3 @ Vector((1.0, 0.0, 0.0))
    o = olhar(tuple(frente), tuple(direita))
    valores = partida(montagem)
    valores["perto"] = perto
    pedido = horizonte_da_inclinacao(sala, o.inclinacao, valores["alongamento"], valores["aproximacao"])
    valores["horizonte"] = min(1.0, max(0.0, pedido))
    no_chao = matriz.translation - Vector((0.0, 0.0, sala.altura_do_olho_m))
    na_cena = Matrix.Translation(no_chao) @ Matrix.Rotation(o.rumo, 4, "Z")
    return Imersiva(na_cena, valores, o, pedido)


def avisos_da_imersiva(nome: str, im: Imersiva, lente_mm: float, limites: "ImersivaDados") -> list[str]:
    """Os avisos da fonte imersiva de uma câmera comum, em português."""
    avisos: list[str] = []
    graus = math.degrees(abs(im.olhar.rolagem))
    if graus > limites.rolagem_maxima_graus:
        avisos.append(f"a inclinação lateral de {graus:.1f}° da câmera {nome!r} foi ignorada (fonte imersiva)")
    if abs(lente_mm - limites.lente_padrao_mm) > TOLERANCIA * limites.lente_padrao_mm:
        avisos.append(f"a lente de {lente_mm:g} mm da câmera {nome!r} não muda a sala (fonte imersiva)")
    if not 0.0 <= im.horizonte_pedido <= 1.0:
        avisos.append(f"a inclinação da câmera {nome!r} põe o horizonte em {im.horizonte_pedido:.2f}, fora da parede; "
                      f"ficou em {im.valores['horizonte']:.2f}")
    return avisos


def lente_do_quadro(quadro: tuple[float, float, float, float], sensor_largura: float, tamanho: tuple[int, int]) -> Lente:
    """A lente da câmera comum com encaixe horizontal que cobre o quadro a 1 m (esquerda, direita, baixo, cima) com
    `tamanho` pixels. O Blender mede a lente e os dois deslocamentos pela largura do quadro, e a altura sai da resolução
    vezes a proporção de pixel."""
    esquerda, direita, baixo, cima = quadro
    largura = direita - esquerda
    # O Blender só aceita proporção de pixel a partir de 1: o lado menor fica com 1.
    razao = (cima - baixo) * tamanho[0] / (largura * tamanho[1])
    return Lente(sensor_largura / largura, (direita + esquerda) / 2 / largura, (cima + baixo) / 2 / largura,
                 (1.0, razao) if razao >= 1 else (1 / razao, 1.0))


def _por(dono: bpy.types.bpy_struct, atributo: str, valor: float | str) -> bool:
    """Escreve só o que mudou: escrever o mesmo valor também avisa o depsgraph, e o handler dele rodaria de novo."""
    atual = getattr(dono, atributo)
    if isinstance(valor, str):
        if atual == valor:
            return False
    elif abs(atual - valor) <= TOLERANCIA * max(1.0, abs(valor)):
        return False
    setattr(dono, atributo, valor)
    return True


def enquadrar(dados: bpy.types.Camera, quadro: tuple[float, float, float, float], tamanho: tuple[int, int]) -> tuple[float, float]:
    """Põe na câmera comum o quadro a 1 m (esquerda, direita, baixo, cima) e devolve a proporção de pixel (x, y) com que
    `tamanho` pixels cobrem esse quadro inteiro (`lente_do_quadro`)."""
    _por(dados, "type", "PERSP")
    _por(dados, "sensor_fit", "HORIZONTAL")
    lente = lente_do_quadro(quadro, dados.sensor_width, tamanho)
    _por(dados, "lens", lente.lens)
    _por(dados, "shift_x", lente.shift_x)
    _por(dados, "shift_y", lente.shift_y)
    return lente.proporcao


def projecao(quadro: tuple[float, float, float, float], perto: float, longe: float) -> Matrix:
    """A projeção em perspectiva do quadro a 1 m (esquerda, direita, baixo, cima), como o glFrustum."""
    e, d, b, c = (lado * perto for lado in quadro)
    return Matrix(((2 * perto / (d - e), 0.0, (d + e) / (d - e), 0.0),
                   (0.0, 2 * perto / (c - b), (c + b) / (c - b), 0.0),
                   (0.0, 0.0, -(longe + perto) / (longe - perto), -2 * longe * perto / (longe - perto)),
                   (0.0, 0.0, -1.0, 0.0)))


def parametros(dados: bpy.types.Camera) -> dict[str, float]:
    """Os parâmetros do artista que mudam o enquadramento, já com a animação do quadro se `dados` for o avaliado."""
    return {chave: float(dados.cycles_custom[chave]) for chave in PARAMETROS_DO_ENQUADRAMENTO}


def corte(avaliada: bpy.types.Camera) -> tuple[float, float]:
    """O corte de perto e de longe da câmera comum que imita a câmera da sala inteira `avaliada`: o Perto dela, se passar
    do corte da própria câmera, e o longe dela. O Perto do OSL corta ao longo do raio; o da câmera comum é um plano, então
    os dois só batem no centro de cada tela."""
    return max(float(avaliada.cycles_custom["perto"]), avaliada.clip_start), avaliada.clip_end


def cameras_das_superficies(inteira: bpy.types.Object, propriedade_da_superficie: str) -> list[bpy.types.Object]:
    """As câmeras das superfícies da mesma Sala que a câmera da sala inteira `inteira`: as irmãs dela com a propriedade
    `propriedade_da_superficie`. Câmera da sala inteira sem pai não tem Sala."""
    if inteira.parent is None:
        return []
    return [filho for filho in inteira.parent.children if filho.type == "CAMERA" and propriedade_da_superficie in filho]


def seguir_na_cena(cena: bpy.types.Scene, grafo: bpy.types.Depsgraph, sala: Sala, propriedade_da_superficie: str) -> int:
    """Põe nas câmeras das superfícies de cada Sala da cena o enquadramento da câmera da sala inteira dela, no quadro de
    `grafo`: a lente, o deslocamento e o corte. Se a câmera da cena é uma delas, a proporção de pixel da cena também, para a
    resolução dela cobrir a superfície desenhada. Câmera vinculada de outro arquivo não se escreve. Devolve quantas câmeras
    mudaram."""
    mudaram = 0
    for inteira in cena.objects:
        if inteira.type != "CAMERA" or not eh_da_sala(inteira.data):
            continue
        superficies = cameras_das_superficies(inteira, propriedade_da_superficie)
        if not superficies:
            continue
        avaliada = inteira.evaluated_get(grafo).data
        quadros = enquadramentos(sala, parametros(avaliada))
        perto, longe = corte(avaliada)
        for camera in superficies:
            _, quadro = quadros[camera[propriedade_da_superficie]]
            dados = camera.data
            if dados.library is None:
                antes = (dados.lens, dados.shift_x, dados.shift_y, dados.clip_start, dados.clip_end)
                enquadrar(dados, quadro, (cena.render.resolution_x, cena.render.resolution_y))
                _por(dados, "clip_start", perto)
                _por(dados, "clip_end", longe)
                mudaram += antes != (dados.lens, dados.shift_x, dados.shift_y, dados.clip_start, dados.clip_end)
            if cena.camera == camera:
                x, y = lente_do_quadro(quadro, dados.sensor_width, (cena.render.resolution_x, cena.render.resolution_y)).proporcao
                _por(cena.render, "pixel_aspect_x", x)
                _por(cena.render, "pixel_aspect_y", y)
    return mudaram


def grafo_da_cena(cena: bpy.types.Scene) -> bpy.types.Depsgraph | None:
    """O depsgraph da primeira camada de vista em uso da cena, a que o render e a janela avaliam; None enquanto a cena não
    foi avaliada (logo depois de abrir o arquivo, ou uma cena que nem a janela nem o render mostraram)."""
    camadas = [c for c in cena.view_layers if c.use]
    if not camadas:
        raise RuntimeError(f'A cena "{cena.name}" não tem camada de vista em uso.')
    return camadas[0].depsgraph


def seguir_em_todas(sala: Sala, propriedade_da_superficie: str) -> int:
    """`seguir_na_cena` em cada cena já avaliada do arquivo, cada uma no quadro dela. A que ainda não foi avaliada fica:
    avaliá-la aqui custaria a memória de uma cena que ninguém mostra, e a primeira avaliação dela chama `_ao_atualizar`
    ou `_ao_mudar_de_quadro`, que seguem. Devolve quantas câmeras mudaram."""
    mudaram = 0
    for cena in bpy.data.scenes:
        grafo = grafo_da_cena(cena)
        if grafo is not None:
            mudaram += seguir_na_cena(cena, grafo, sala, propriedade_da_superficie)
    return mudaram


def _cameras_da_sala(objetos: Iterable[bpy.types.Object]) -> list[bpy.types.Camera]:
    """Os dados das câmeras da sala deste arquivo (as vinculadas recebem os valores no arquivo delas), sem repetir."""
    cameras: dict[str, bpy.types.Camera] = {}
    for objeto in objetos:
        if objeto.type == "CAMERA" and objeto.data.library is None and eh_da_sala(objeto.data):
            cameras[objeto.data.name] = objeto.data
    return list(cameras.values())


def escrever_na_cena(cena: bpy.types.Scene, sala: Sala, visor: Visor) -> int:
    """Escreve a sala, com a primeira parede da cena, nas câmeras da sala da cena; devolve quantas."""
    primeira = primeira_da_cena(cena, sala, visor)
    cameras = _cameras_da_sala(cena.objects)
    for dados in cameras:
        atualizar_o_osl(dados)
        escrever(dados, sala, primeira)
    return len(cameras)


def escrever_em_todas(sala: Sala, visor: Visor) -> int:
    """Escreve a sala nas câmeras da sala deste arquivo, cada uma com a primeira parede da cena em que está; a que não está
    em nenhuma cena (a da sala na memória do visor), com a `primeira_parede_da_fita`. Câmera em duas cenas com primeiras
    paredes diferentes não tem um valor certo: é erro. Devolve quantas."""
    de_quem: dict[str, tuple[str, str]] = {}
    for cena in bpy.data.scenes:
        primeira = primeira_da_cena(cena, sala, visor)
        for dados in _cameras_da_sala(cena.objects):
            antes = de_quem.setdefault(dados.name, (cena.name, primeira))
            if antes[1] != primeira:
                raise RuntimeError(f'a câmera "{dados.name}" está nas cenas "{antes[0]}" e "{cena.name}", que começam a fita '
                                   f"por paredes diferentes ({antes[1]} e {primeira}): use uma câmera em cada cena")
    cameras = _cameras_da_sala(bpy.data.objects)
    for dados in cameras:
        atualizar_o_osl(dados)
        escrever(dados, sala, de_quem.get(dados.name, ("", visor.primeira_parede_da_fita))[1])
    return len(cameras)


@bpy.app.handlers.persistent
def _escrever_a_sala(*_: object) -> None:
    from . import dados
    sala = dados.sala()
    escrever_em_todas(sala, dados.visor())
    seguir_em_todas(sala, dados.visor().propriedade_da_superficie)


@bpy.app.handlers.persistent
def _ao_abrir(*_: object) -> None:
    from . import dados
    propriedade = dados.visor().propriedade_da_superficie
    liberar_os_dados(bpy.data.objects, propriedade)
    _escrever_a_sala()
    # Logo depois de abrir, nenhuma cena foi avaliada ainda: a da janela é avaliada aqui, como a janela faria em seguida.
    seguir_na_cena(bpy.context.scene, bpy.context.evaluated_depsgraph_get(), dados.sala(), propriedade)


@bpy.app.handlers.persistent
def _ao_mudar_de_quadro(cena: bpy.types.Scene, grafo: bpy.types.Depsgraph) -> None:
    from .visor import SALA, VISOR  # lidos uma vez, na carga do complemento: este handler roda a cada quadro
    seguir_na_cena(cena, grafo, SALA, VISOR.propriedade_da_superficie)


def _muda_o_enquadramento(cena: bpy.types.Scene, grafo: bpy.types.Depsgraph, propriedade_da_superficie: str) -> bool:
    """Se a atualização mexeu numa câmera da sala inteira (o artista mudou o Horizonte, por exemplo), ou se a cena olha
    por uma superfície, cuja proporção de pixel depende da resolução da cena. As câmeras das superfícies, que
    `seguir_na_cena` escreve, não contam: senão o handler se chamaria de novo."""
    if cena.camera is not None and propriedade_da_superficie in cena.camera:
        return True
    for mudanca in grafo.updates:
        dado = mudanca.id
        if isinstance(dado, bpy.types.Object) and dado.type == "CAMERA":
            dado = dado.data
        if isinstance(dado, bpy.types.Camera) and eh_da_sala(dado):
            return True
    return False


@bpy.app.handlers.persistent
def _ao_atualizar(cena: bpy.types.Scene, grafo: bpy.types.Depsgraph) -> None:
    from .visor import SALA, VISOR
    if _muda_o_enquadramento(cena, grafo, VISOR.propriedade_da_superficie):
        seguir_na_cena(cena, grafo, SALA, VISOR.propriedade_da_superficie)


HANDLERS = ((bpy.app.handlers.load_post, _ao_abrir), (bpy.app.handlers.render_init, _escrever_a_sala),
            (bpy.app.handlers.frame_change_post, _ao_mudar_de_quadro), (bpy.app.handlers.depsgraph_update_post, _ao_atualizar))


def register() -> None:
    for lista, funcao in HANDLERS:
        lista.append(funcao)


def unregister() -> None:
    for lista, funcao in HANDLERS:
        if funcao in lista:
            lista.remove(funcao)
