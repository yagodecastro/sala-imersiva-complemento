"""Lê dados.json e sala.json, ao lado deste arquivo. Não depende do Blender, para os scripts que usam a sala (o nuvens-blender,
por exemplo) lerem os mesmos arquivos."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

ARQUIVO = Path(__file__).resolve().parent / "dados.json"
ARQUIVO_DA_SALA = Path(__file__).resolve().parent / "sala.json"


@dataclass(frozen=True)
class AoSoltar:
    propriedade: str
    propriedade_do_lugar: str


@dataclass(frozen=True)
class Visor:
    propriedade_da_sala: str
    propriedade_da_superficie: str
    superficie_do_piso: str
    rotulo_da_camera: str
    letra_da_camera_do_piso: str
    ponto_de_vista: str
    nome_do_olhar: str
    nome_da_imagem: str
    nome_do_olho: str
    nome_do_render: str
    escala: float
    campo_padrao: float
    campo_minimo: float
    campo_maximo: float
    inclinacao_maxima: float
    inclinacao_do_piso: float
    atraso_s: float
    redesenhar_no_play: bool
    passadas_do_visor: int
    shading_de_partida: str
    recorte_do_olho: tuple[float, float]
    graus_por_pixel: float
    graus_por_passo_da_roda: float
    fracao_da_divisao: float
    intervalo_da_janela_s: float
    prefixo_da_superficie: str
    cor_das_arestas: tuple[float, float, float, float]
    espessura_das_arestas_px: float
    cor_das_letras: tuple[float, float, float, float]
    tamanho_das_letras_px: int
    letras_acima_do_topo_px: float
    cor_do_teto: tuple[float, float, float, float]
    cor_das_divisorias: tuple[float, float, float, float]
    espessura_das_divisorias_px: float
    primeira_parede_da_fita: str
    fracao_da_area_na_fita: float
    cor_da_porta: tuple[float, float, float, float]
    espessura_da_porta_px: float
    passo_do_olho_m: float
    inverter_arrasto: bool
    margem_das_paredes_m: float
    cor_fora_da_sala: tuple[float, float, float]
    rotulo_no_cabecalho: str
    rotulo_da_fita_no_cabecalho: str
    nome_da_fonte: str
    nome_da_vista_360: str
    rotulo_da_360_no_cabecalho: str
    teto_na_360_graus: float


@dataclass(frozen=True)
class Biblioteca:
    nome: str
    pasta: Path
    importar_como: str


@dataclass(frozen=True)
class SalaNaMemoria:
    propriedade: str
    arquivo: str
    colecao: str


@dataclass(frozen=True)
class LimitesDeVelocidade:
    metros_por_segundo: float
    graus_por_segundo: float
    folga: float
    salto_metros: float
    salto_graus: float
    trecho_minimo_quadros: int


@dataclass(frozen=True)
class MotorGpu:
    malhas: bool
    sombras: bool
    ssao: bool
    neblina: bool
    tone_mapping: bool
    geometria_dinamica: bool
    tamanho_sombra: int
    distancia_luz: float
    extensao_luz: float
    alcance_luz: float
    vies_sombra: float
    sombra_pontos: float
    sombra_malhas: float
    luz_minima_malhas: float
    fator_brilho: float
    ssao_limiar_min: float
    ssao_limiar_max: float
    ssao_forca: float
    neblina_maxima: float
    ponto_min_px: float
    ponto_max_px: float
    ponto_sombra_max_px: float
    raio_padrao: float
    limiar_reuso_sombra: float
    max_pontos_vbo: int
    lod_por_distancia: bool
    lod_distancia_m: float
    lod_minimo: float
    modo_leve: bool
    fracao_leve: float
    ponto_redondo: bool
    ceu_coberto: float
    cosseno_do_sol_nos_pontos: float
    ganho_lampadas: float


@dataclass(frozen=True)
class Imersiva:
    rolagem_maxima_graus: float
    lente_padrao_mm: float


@dataclass(frozen=True)
class Superficie:
    nome: str
    x_px: int          # o canto de cima à esquerda do pedaço do master que é dela, com y a partir de cima
    y_px: int
    largura_px: int
    altura_px: int
    largura_m: float
    altura_m: float

    @property
    def anamorfose(self) -> float:
        """Quanto o pixel é mais alto que largo, na superfície: pixels por metro na largura sobre pixels por metro na altura."""
        return (self.largura_px / self.largura_m) / (self.altura_px / self.altura_m)


@dataclass(frozen=True)
class Porta:
    parede: str
    largura_m: float
    altura_m: float
    deslocamento_do_centro_m: float
    altura_da_barra_m: float
    comprimento_da_barra_m: float
    largura_do_encosto_m: float


class SurfaceAxes(NamedTuple):
    """Where a camera at the centre of the room looks to draw a surface (`forward`) and the right and top of its image, in
    the room camera's space: x towards the first wall of sala.json, z up."""
    forward: tuple[int, int, int]
    right: tuple[int, int, int]
    up: tuple[int, int, int]


# The four walls in the order of sala.json, then the floor, as sala_camera.osl draws them.
WALL_AXES = (SurfaceAxes((1, 0, 0), (0, -1, 0), (0, 0, 1)), SurfaceAxes((0, -1, 0), (-1, 0, 0), (0, 0, 1)),
             SurfaceAxes((-1, 0, 0), (0, 1, 0), (0, 0, 1)), SurfaceAxes((0, 1, 0), (1, 0, 0), (0, 0, 1)))
FLOOR_AXES = SurfaceAxes((0, 0, -1), (0, -1, 0), (1, 0, 0))


@dataclass(frozen=True)
class Sala:
    composicao: tuple[int, int]      # o tamanho do master, em pixels
    pixels_por_metro: float
    multiplo_do_master: int          # a largura e a altura de cada imagem do master são múltiplas dele
    paredes: tuple[Superficie, ...]
    piso: Superficie
    topo_do_piso: str
    altura_da_base_m: float
    altura_do_olho_m: float
    porta: Porta

    def porta_na_parede(self) -> tuple[float, float, float, float, float, float, float, float]:
        """A porta em fração da imagem da parede dela: esquerda, direita, topo, altura da barra, as duas pontas da barra e
        as duas bordas do encosto entre as folhas, no meio (x da esquerda para a direita de quem está dentro, y de baixo
        para cima)."""
        parede = self.superficie(self.porta.parede)
        meio = parede.largura_m / 2 + self.porta.deslocamento_do_centro_m
        esquerda = meio - self.porta.largura_m / 2
        barra = meio - self.porta.comprimento_da_barra_m / 2
        return (esquerda / parede.largura_m, (esquerda + self.porta.largura_m) / parede.largura_m,
                (self.porta.altura_m - self.altura_da_base_m) / parede.altura_m,
                (self.porta.altura_da_barra_m - self.altura_da_base_m) / parede.altura_m,
                barra / parede.largura_m, (barra + self.porta.comprimento_da_barra_m) / parede.largura_m,
                (meio - self.porta.largura_do_encosto_m / 2) / parede.largura_m,
                (meio + self.porta.largura_do_encosto_m / 2) / parede.largura_m)

    def paredes_da_fita(self, primeira: str) -> tuple[Superficie, ...]:
        """As paredes na ordem da fita: a do sala.json, girada para começar por `primeira`."""
        nomes = [p.nome for p in self.paredes]
        if primeira not in nomes:
            raise KeyError(f'sala.json não tem a parede "{primeira}"; tem {nomes}')
        i = nomes.index(primeira)
        return self.paredes[i:] + self.paredes[:i]

    def primeira_pelo_indice(self, padrao: str, indice: int) -> str:
        """A parede que o índice guardado pelo *Começar por* do visor escolhe: a lista dele é a das paredes na ordem da fita a
        partir do `padrao` (a `primeira_parede_da_fita` do dados.json), e o Blender guarda a posição do item, 0 enquanto o
        artista não mexe."""
        paredes = self.paredes_da_fita(padrao)
        if not 0 <= indice < len(paredes):
            raise IndexError(f"o Começar por do visor guardou o item {indice}; a sala tem {len(paredes)} paredes")
        return paredes[indice].nome

    def lugares_na_fita(self, primeira: str) -> dict[str, tuple[float, float, float, float]]:
        """Onde cada superfície fica na fita, em metros (x a partir da esquerda, y a partir de cima, largura, altura): as
        paredes lado a lado em cima, na ordem de `paredes_da_fita`, e o piso embaixo, centrado sob a parede junto da qual
        fica a borda de cima da imagem dele (`topo_do_piso`), sem sair da fita. É a conta da câmera da sala inteira, do
        visor e da vista de 360°."""
        lugares: dict[str, tuple[float, float, float, float]] = {}
        x = 0.0
        for parede in self.paredes_da_fita(primeira):
            lugares[parede.nome] = (x, 0.0, parede.largura_m, parede.altura_m)
            x += parede.largura_m
        x_da_parede, _, largura_da_parede, altura_das_paredes = lugares[self.topo_do_piso]
        largura_do_piso = self.piso.largura_m
        x_do_piso = min(max(0.0, x_da_parede + (largura_da_parede - largura_do_piso) / 2), max(0.0, x - largura_do_piso))
        lugares[self.piso.nome] = (x_do_piso, altura_das_paredes, largura_do_piso, self.piso.altura_m)
        return lugares

    def lugares_no_master(self, primeira: str) -> dict[str, tuple[int, int, int, int]]:
        """Onde cada superfície fica no master, em pixels (x a partir da esquerda, y a partir de cima, largura, altura), com as
        paredes na ordem de `paredes_da_fita`: o arranjo de `lugares_na_fita`, nos tamanhos em pixels de cada superfície. A
        largura do master (`composicao`) pode passar da soma das paredes; o que sobra à direita fica preto. É a conta de
        sala_camera.osl."""
        lugares: dict[str, tuple[int, int, int, int]] = {}
        x = 0
        for parede in self.paredes_da_fita(primeira):
            lugares[parede.nome] = (x, 0, parede.largura_px, parede.altura_px)
            x += parede.largura_px
        x_da_parede, _, largura_da_parede, altura_das_paredes = lugares[self.topo_do_piso]
        x_do_piso = _x_do_piso(x_da_parede, largura_da_parede, self.piso.largura_px, self.composicao[0])
        lugares[self.piso.nome] = (x_do_piso, altura_das_paredes, self.piso.largura_px, self.piso.altura_px)
        return lugares

    def surface_axes(self) -> dict[str, SurfaceAxes]:
        """The axes of each surface: the walls in the order of sala.json and, last, the floor."""
        if len(self.paredes) != len(WALL_AXES):
            raise ValueError(f"a câmera da sala inteira desenha quatro paredes; o sala.json tem {len(self.paredes)}")
        return {**{p.nome: axes for p, axes in zip(self.paredes, WALL_AXES)}, self.piso.nome: FLOOR_AXES}

    def superficie(self, nome: str) -> Superficie:
        for s in (*self.paredes, self.piso):
            if s.nome == nome:
                return s
        raise KeyError(f'sala.json não tem a superfície "{nome}"; tem {[s.nome for s in (*self.paredes, self.piso)]}')


def _para_cima(pixels: int, multiplo: int) -> int:
    """`pixels` arredondado para cima até o múltiplo seguinte de `multiplo`."""
    return -(-pixels // multiplo) * multiplo


def _x_do_piso(x_da_parede: int, largura_da_parede: int, largura_do_piso: int, largura_do_master: int) -> int:
    """A coluna do piso no master: centrado sob a parede do topo dele, sem sair do master. Divisão inteira para baixo, como o
    floor() de sala_camera.osl."""
    return min(max(0, x_da_parede + (largura_da_parede - largura_do_piso) // 2), max(0, largura_do_master - largura_do_piso))


def _tabela(arquivo: Path) -> dict[str, dict[str, object]]:
    return json.loads(arquivo.read_text(encoding="utf-8"))


def _rgba(valor: object) -> tuple[float, float, float, float]:
    cor = tuple(float(c) for c in valor)
    if len(cor) != 4:
        raise ValueError(f"cor precisa de RGBA (quatro números de 0 a 1); veio {valor}")
    return cor


def _rgb(valor: object) -> tuple[float, float, float]:
    cor = tuple(float(c) for c in valor)
    if len(cor) != 3:
        raise ValueError(f"cor precisa de RGB (três números de 0 a 1); veio {valor}")
    return cor


def ao_soltar(arquivo: Path = ARQUIVO) -> AoSoltar:
    a = _tabela(arquivo)["ao_soltar"]
    return AoSoltar(str(a["propriedade"]), str(a["propriedade_do_lugar"]))


def biblioteca(arquivo: Path = ARQUIVO) -> Biblioteca:
    b = _tabela(arquivo)["biblioteca"]
    return Biblioteca(str(b["nome"]), arquivo.parent / str(b["pasta"]), str(b["importar_como"]))


def _recorte(valores: list) -> tuple[float, float]:
    perto, longe = (float(v) for v in valores)
    if not 0 < perto < longe:
        raise ValueError(f"visor.recorte_do_olho_m precisa de (perto, longe), com 0 < perto < longe; veio {valores}")
    return perto, longe


def sala_na_memoria(arquivo: Path = ARQUIVO) -> SalaNaMemoria:
    s = _tabela(arquivo)["sala_na_memoria"]
    return SalaNaMemoria(str(s["propriedade"]), str(s["arquivo"]), str(s["colecao"]))


def imersiva(arquivo: Path = ARQUIVO) -> Imersiva:
    v = _tabela(arquivo)["imersiva"]
    return Imersiva(float(v["rolagem_maxima_graus"]), float(v["lente_padrao_mm"]))


def limites_de_velocidade(arquivo: Path = ARQUIVO) -> LimitesDeVelocidade:
    v = _tabela(arquivo)["velocidade"]
    return LimitesDeVelocidade(
        float(v["metros_por_segundo"]),
        float(v["graus_por_segundo"]),
        float(v["folga"]),
        float(v["salto_metros"]),
        float(v["salto_graus"]),
        int(v["trecho_minimo_quadros"]),
    )


def motor_gpu(arquivo: Path = ARQUIVO) -> MotorGpu:
    g = _tabela(arquivo)["motor_gpu"]
    return MotorGpu(
        bool(g["malhas"]), bool(g["sombras"]), bool(g["ssao"]), bool(g["neblina"]),
        bool(g["tone_mapping"]), bool(g["geometria_dinamica"]),
        int(g["tamanho_sombra"]), float(g["distancia_luz"]), float(g["extensao_luz"]),
        float(g["alcance_luz"]), float(g["vies_sombra"]), float(g["sombra_pontos"]),
        float(g["sombra_malhas"]), float(g["luz_minima_malhas"]), float(g["fator_brilho"]),
        float(g["ssao_limiar_min"]), float(g["ssao_limiar_max"]), float(g["ssao_forca"]),
        float(g["neblina_maxima"]), float(g["ponto_min_px"]), float(g["ponto_max_px"]),
        float(g["ponto_sombra_max_px"]), float(g["raio_padrao"]), float(g["limiar_reuso_sombra"]),
        int(g["max_pontos_vbo"]), bool(g["lod_por_distancia"]), float(g["lod_distancia_m"]),
        float(g["lod_minimo"]), bool(g["modo_leve"]), float(g["fracao_leve"]), bool(g["ponto_redondo"]),
        float(g["ceu_coberto"]), float(g["cosseno_do_sol_nos_pontos"]), float(g["ganho_lampadas"]),
    )


def visor(arquivo: Path = ARQUIVO) -> Visor:
    v = _tabela(arquivo)["visor"]
    campo = [float(c) for c in v["campo_graus"]]
    if len(campo) != 3 or not campo[1] <= campo[0] <= campo[2]:
        raise ValueError(f"visor.campo_graus precisa de (padrão, mínimo, máximo), com o padrão entre os dois; veio {campo}")
    return Visor(str(v["propriedade_da_sala"]), str(v["propriedade_da_superficie"]), str(v["superficie_do_piso"]),
                 str(v["rotulo_da_camera"]), str(v["letra_da_camera_do_piso"]),
                 str(v["ponto_de_vista"]), str(v["nome_do_olhar"]), str(v["nome_da_imagem"]), str(v["nome_do_olho"]),
                 str(v["nome_do_render"]),
                 float(v["escala"]),
                 campo[0], campo[1], campo[2], float(v["inclinacao_maxima_graus"]), float(v["inclinacao_do_piso_graus"]),
                 float(v["atraso_s"]), bool(v["redesenhar_no_play"]), int(v["passadas_do_visor"]), str(v["shading_de_partida"]), _recorte(v["recorte_do_olho_m"]), float(v["graus_por_pixel"]),
                 float(v["graus_por_passo_da_roda"]), float(v["fracao_da_divisao"]), float(v["intervalo_da_janela_s"]),
                 str(v["prefixo_da_superficie"]), _rgba(v["cor_das_arestas"]), float(v["espessura_das_arestas_px"]),
                 _rgba(v["cor_das_letras"]), int(v["tamanho_das_letras_px"]), float(v["letras_acima_do_topo_px"]),
                 _rgba(v["cor_do_teto"]), _rgba(v["cor_das_divisorias"]), float(v["espessura_das_divisorias_px"]),
                 str(v["primeira_parede_da_fita"]), float(v["fracao_da_area_na_fita"]),
 _rgba(v["cor_da_porta"]),
                 float(v["espessura_da_porta_px"]), float(v["passo_do_olho_m"]), bool(v["inverter_arrasto"]),
                 float(v["margem_das_paredes_m"]), _rgb(v["cor_fora_da_sala"]), str(v["rotulo_no_cabecalho"]),
                 str(v["rotulo_da_fita_no_cabecalho"]), str(v["nome_da_fonte"]), str(v["nome_da_vista_360"]),
                 str(v["rotulo_da_360_no_cabecalho"]), float(v["teto_na_360_graus"]))


def nome_da_camera(visor: Visor, superficie: str) -> str:
    """O nome da câmera de uma superfície para quem lê: Câmera A a D nas paredes (a letra é a última palavra do nome da
    parede) e Câmera E no piso."""
    if superficie == visor.superficie_do_piso:
        return visor.rotulo_da_camera + visor.letra_da_camera_do_piso
    return visor.rotulo_da_camera + superficie.split()[-1]


def sala(arquivo: Path = ARQUIVO_DA_SALA) -> Sala:
    """As medidas da sala e o lugar de cada superfície no master, que sai da conta: a medida em metros vezes a densidade,
    com a altura da fita, a largura dela e as medidas do piso arredondadas para cima até `multiplo_do_master`."""
    t = json.loads(arquivo.read_text(encoding="utf-8"))
    densidade = float(t["pixels_por_metro"])
    multiplo = t["multiplo_do_master"]
    if not isinstance(multiplo, int) or isinstance(multiplo, bool) or multiplo < 1:
        raise ValueError(f"sala.json: multiplo_do_master precisa ser um inteiro a partir de 1; veio {multiplo!r}")
    altura_m = float(t["altura_da_projecao_m"])
    p = t["piso"]
    medidas = [(str(w["superficie"]), float(w["largura_m"]), altura_m) for w in t["paredes"]]
    medidas.append((str(p["superficie"]), float(p["largura_m"]), float(p["altura_m"])))
    if densidade <= 0 or any(min(largura, altura) <= 0 for _, largura, altura in medidas):
        raise ValueError(f"sala.json: a densidade e as medidas precisam ser positivas; veio {densidade} px/m e {medidas}")
    if len({nome for nome, _, _ in medidas}) != len(medidas):
        raise ValueError(f"sala.json: superfícies com nome repetido: {[nome for nome, _, _ in medidas]}")
    topo = str(p["topo_junto_a"])
    if topo not in {nome for nome, _, _ in medidas[:-1]}:
        raise ValueError(f'sala.json: piso.topo_junto_a é "{topo}", que não é uma das paredes {[n for n, _, _ in medidas[:-1]]}')
    # Cada imagem do master tem largura e altura múltiplas de `multiplo`: a fita das paredes e o piso, arredondados para
    # cima. A largura de cada parede fica a da densidade; a fita que não der o múltiplo ganha colunas pretas à direita.
    paredes: list[Superficie] = []
    x = 0
    for nome, largura, altura in medidas[:-1]:
        paredes.append(Superficie(nome, x, 0, round(largura * densidade), _para_cima(round(altura * densidade), multiplo),
                                  largura, altura))
        x += paredes[-1].largura_px
    largura_da_fita = _para_cima(x, multiplo)
    altura_das_paredes = paredes[0].altura_px
    sob = next(w for w in paredes if w.nome == topo)
    nome, largura, altura = medidas[-1]
    densidade_do_piso = float(p["pixels_por_metro"])
    if densidade_do_piso <= 0:
        raise ValueError(f"sala.json: piso.pixels_por_metro precisa ser positivo; veio {densidade_do_piso}")
    largura_px = _para_cima(round(largura * densidade_do_piso), multiplo)
    altura_px = _para_cima(round(altura * densidade_do_piso), multiplo)
    largura_do_master = max(largura_da_fita, largura_px)
    x_do_piso = _x_do_piso(sob.x_px, sob.largura_px, largura_px, largura_do_master)
    piso = Superficie(nome, x_do_piso, altura_das_paredes, largura_px, altura_px, largura, altura)
    d = t["porta"]
    porta = Porta(str(d["parede"]), float(d["largura_m"]), float(d["altura_m"]), float(d["deslocamento_do_centro_m"]),
                  float(d["altura_da_barra_m"]), float(d["comprimento_da_barra_m"]),
                  float(d["largura_do_encosto_m"]))
    resultado = Sala((largura_do_master, altura_das_paredes + altura_px), densidade, multiplo, tuple(paredes), piso, topo,
                     float(t["altura_da_base_m"]), float(t["altura_do_olho_m"]), porta)
    if porta.parede not in {w.nome for w in paredes}:
        raise ValueError(f'sala.json: porta.parede é "{porta.parede}", que não é uma das paredes {[w.nome for w in paredes]}')
    esquerda, direita, topo_da_porta, barra, barra_0, barra_1, encosto_0, encosto_1 = resultado.porta_na_parede()
    if not (0 <= esquerda < encosto_0 <= encosto_1 < direita <= 1 and 0 < barra < topo_da_porta <= 1
            and esquerda <= barra_0 < barra_1 <= direita + 1e-9):
        raise ValueError(f"sala.json: a porta precisa caber na parede e na altura da projeção, e a barra e o encosto, dentro da porta; "
                         f"veio {porta}")
    return resultado
