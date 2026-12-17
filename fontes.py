"""Per-screen and per-strip source definitions stored in the `.blend` file."""
from __future__ import annotations

import bpy

from . import dados

TIPOS_DE_FONTE: tuple[tuple[str, str, str], ...] = (
    ("CAMERA_PROPRIA", "Câmera própria", "Mostra exatamente o que a câmera vê"),
    ("IMERSIVA", "Imersiva", "Calcula as telas da sala a partir da posição e direção da câmera"),
    ("FAIXA_LARGA", "Faixa larga", "Uma imagem larga atravessa várias paredes a partir desta tela"),
    ("IMAGEM_PRONTA", "Imagem pronta", "Imagem ou vídeo 2D aplicado direto na tela"),
)


def _itens_de_tela(_self: object, _context: object) -> list[tuple[str, str, str]]:
    sala = dados.sala()
    return [(s.nome, s.nome, f"Superfície {s.nome}") for s in (*sala.paredes, sala.piso)]


def _filtrar_camera(_self: object, obj: object) -> bool:
    return getattr(obj, "type", None) == "CAMERA"


def _filtrar_montagem(_self: object, cena: object) -> bool:
    return getattr(cena, "sequence_editor", None) is not None


class SALA_PG_fonte_da_tela(bpy.types.PropertyGroup):  # noqa: N801
    """Source assigned to one surface on a scene."""

    tela: bpy.props.EnumProperty(name="Tela", items=_itens_de_tela)
    tipo: bpy.props.EnumProperty(name="Fonte", items=TIPOS_DE_FONTE, default="CAMERA_PROPRIA")
    camera: bpy.props.PointerProperty(name="Câmera", type=bpy.types.Object, poll=_filtrar_camera)
    montagem: bpy.props.PointerProperty(
        name="Montagem", type=bpy.types.Scene, poll=_filtrar_montagem,
        description="Cena do Video Sequencer que é a montagem desta tela; cada faixa sai pela câmera dela",
    )
    imagem: bpy.props.PointerProperty(name="Imagem", type=bpy.types.Image)


class SALA_PG_fonte_da_faixa(bpy.types.PropertyGroup):  # noqa: N801
    """Optional per-strip override on a Video Sequencer strip."""

    usar: bpy.props.BoolProperty(name="Definir tela na faixa", default=False)
    tela: bpy.props.EnumProperty(name="Tela", items=_itens_de_tela)
    tipo: bpy.props.EnumProperty(name="Fonte", items=TIPOS_DE_FONTE, default="CAMERA_PROPRIA")
    imagem: bpy.props.PointerProperty(name="Imagem", type=bpy.types.Image)


class SALA_OT_fonte_adicionar(bpy.types.Operator):  # noqa: N801
    """Add a screen source entry to the active scene."""

    bl_idname = "sala_imersiva.fonte_adicionar"
    bl_label = "Adicionar fonte"

    def execute(self, context: bpy.types.Context) -> set[str]:
        cena = context.scene
        item = cena.sala_imersiva_fontes.add()
        if cena.camera is not None:
            item.camera = cena.camera
        cena.sala_imersiva_fontes_indice = len(cena.sala_imersiva_fontes) - 1
        return {"FINISHED"}


class SALA_OT_fonte_remover(bpy.types.Operator):  # noqa: N801
    """Remove the selected screen source entry from the active scene."""

    bl_idname = "sala_imersiva.fonte_remover"
    bl_label = "Remover fonte"

    def execute(self, context: bpy.types.Context) -> set[str]:
        cena = context.scene
        idx = cena.sala_imersiva_fontes_indice
        if 0 <= idx < len(cena.sala_imersiva_fontes):
            cena.sala_imersiva_fontes.remove(idx)
            cena.sala_imersiva_fontes_indice = max(0, idx - 1)
        return {"FINISHED"}


class SALA_PT_fontes(bpy.types.Panel):  # noqa: N801
    """Panel in 3D View -> Sala for configuring per-screen sources."""

    bl_label = "Fontes das telas"
    bl_idname = "SALA_PT_fontes"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Sala"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        cena = context.scene
        row = layout.row(align=True)
        row.operator("sala_imersiva.fonte_adicionar", icon="ADD")
        row.operator("sala_imersiva.fonte_remover", icon="REMOVE")
        for idx, item in enumerate(cena.sala_imersiva_fontes):
            box = layout.box()
            box.prop(item, "tela")
            box.prop(item, "tipo")
            if item.tipo == "IMAGEM_PRONTA":
                box.prop(item, "imagem")
            else:
                box.prop(item, "camera")
                box.prop(item, "montagem")
            if idx == cena.sala_imersiva_fontes_indice:
                box.label(text="Selecionada", icon="CHECKMARK")
        layout.operator("sala_imersiva.conferir", icon="CHECKMARK")


class SEQUENCER_PT_fontes(bpy.types.Panel):  # noqa: N801
    """Panel in Video Sequencer -> Strip for configuring strip surface/source."""

    bl_label = "Sala Imersiva · Fonte"
    bl_idname = "SEQUENCER_PT_fontes"
    bl_space_type = "SEQUENCE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Strip"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return getattr(context, "active_strip", None) is not None

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        faixa = context.active_strip
        fonte = faixa.sala_imersiva_fonte
        layout.prop(fonte, "usar")
        if fonte.usar:
            layout.prop(fonte, "tela")
            layout.prop(fonte, "tipo")
            if fonte.tipo == "IMAGEM_PRONTA":
                layout.prop(fonte, "imagem")


_CLASSES = (
    SALA_PG_fonte_da_tela,
    SALA_PG_fonte_da_faixa,
    SALA_OT_fonte_adicionar,
    SALA_OT_fonte_remover,
    SALA_PT_fontes,
    SEQUENCER_PT_fontes,
)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.sala_imersiva_fontes = bpy.props.CollectionProperty(type=SALA_PG_fonte_da_tela)
    bpy.types.Scene.sala_imersiva_fontes_indice = bpy.props.IntProperty(default=0)
    bpy.types.Strip.sala_imersiva_fonte = bpy.props.PointerProperty(type=SALA_PG_fonte_da_faixa)
    bpy.types.Object.sala_imersiva_inteiro_na_placa = bpy.props.BoolProperty(
        name="Fica inteiro na placa",
        description="Mantém o objeto inteiro na placa em vez de aplicar raleio/corte por distância",
        default=False,
    )


def unregister() -> None:
    for tipo, attr in (
        (bpy.types.Object, "sala_imersiva_inteiro_na_placa"),
        (bpy.types.Strip, "sala_imersiva_fonte"),
        (bpy.types.Scene, "sala_imersiva_fontes_indice"),
        (bpy.types.Scene, "sala_imersiva_fontes"),
    ):
        if hasattr(tipo, attr):
            delattr(tipo, attr)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
