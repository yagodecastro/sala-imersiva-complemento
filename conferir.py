"""Conferência da cena antes do render (TASK-373): o que falta para cada tela ter imagem, em português. Erro para o render;
aviso só informa. Serve ao botão Conferir do complemento e ao pipeline na VM, antes do primeiro quadro."""
from __future__ import annotations

import bpy

from . import camera_da_sala, dados

TIPOS_SO_DAS_PAREDES = ("FAIXA_LARGA",)


def _camera_da_faixa(faixa: object) -> object | None:
    return getattr(faixa, "scene_camera", None) or getattr(getattr(faixa, "scene", None), "camera", None)


def _faixas_de_cena(cena: object) -> list[object]:
    seq = getattr(cena, "sequence_editor", None)
    if seq is None:
        return []
    return [f for f in seq.strips_all if f.type == "SCENE" and not f.mute]


def _avisos_da_imersiva(camera: object, sala: dados.Sala, limites: dados.Imersiva) -> list[str]:
    if camera_da_sala.eh_da_sala(camera.data):
        return []
    im = camera_da_sala.imersiva(camera.matrix_world, sala, float(camera.data.clip_start))
    return camera_da_sala.avisos_da_imersiva(camera.name, im, float(camera.data.lens), limites)


def diagnosticar_cena(cena: object, sala: dados.Sala, limites: dados.Imersiva) -> tuple[list[str], list[str]]:
    """Os erros e os avisos da `cena`, no quadro atual (a câmera ativa e a posição da câmera da fonte imersiva são as dele)."""
    erros: list[str] = []
    avisos: list[str] = []
    superficies = [s.nome for s in (*sala.paredes, sala.piso)]
    paredes = [p.nome for p in sala.paredes]
    if cena.frame_end < cena.frame_start:
        erros.append(f"a cena {cena.name!r} dura 0 quadros")

    fontes = list(cena.sala_imersiva_fontes)
    faixas = _faixas_de_cena(cena)
    cobertas: set[str] = set()
    for faixa in faixas:
        if faixa.scene_input == "CAMERA" and _camera_da_faixa(faixa) is None:
            erros.append(f"a faixa {faixa.name!r} não tem câmera")
        marca = faixa.sala_imersiva_fonte
        if marca.usar:
            cobertas.add(str(marca.tela))

    vistas: set[str] = set()
    for item in fontes:
        tela, tipo = str(item.tela), str(item.tipo)
        if tela in vistas:
            erros.append(f"a {tela} tem mais de uma fonte")
        vistas.add(tela)
        if tipo == "IMAGEM_PRONTA":
            if item.imagem is None:
                erros.append(f"a fonte da {tela} é uma imagem pronta sem imagem")
            elif item.imagem.source != "FILE":
                erros.append(f"a imagem pronta da {tela} ({item.imagem.name!r}) é {item.imagem.source}; por enquanto só imagem parada")
            cobertas.add(tela)
            continue
        if tipo in TIPOS_SO_DAS_PAREDES:
            if tela not in paredes:
                erros.append(f"a faixa larga começa numa parede, e não na {tela}")
            cobertas.update(paredes)
            continue
        cobertas.add(tela)
        if item.montagem is not None:
            if item.montagem.sequence_editor is None:
                erros.append(f"a montagem da {tela} ({item.montagem.name!r}) não tem Video Sequencer")
            continue
        camera = item.camera or cena.camera
        if camera is None:
            erros.append(f"a fonte da {tela} não tem câmera, e a cena não tem câmera ativa")
            continue
        if tipo == "IMERSIVA":
            avisos.extend(a for a in _avisos_da_imersiva(camera, sala, limites) if a not in avisos)

    if not fontes and not faixas:
        if cena.camera is None:
            erros.append(f"a cena {cena.name!r} não tem câmera ativa: escolha uma câmera ou marque as fontes das telas "
                         "(aba Sala > Fontes das telas)")
        elif camera_da_sala.usa_a_sala_inteira(cena.camera):
            cobertas.update(superficies)
        else:
            cobertas.add(paredes[0])

    if fontes or not faixas:
        avisos.extend(f"a {nome} não tem fonte e sai preta" for nome in superficies if nome not in cobertas)
    return erros, avisos


class SALA_OT_conferir(bpy.types.Operator):  # noqa: N801
    """Confere se cada tela tem fonte e o que foi ignorado, como o render faz antes do primeiro quadro"""

    bl_idname = "sala_imersiva.conferir"
    bl_label = "Conferir"

    def execute(self, context: bpy.types.Context) -> set[str]:
        erros, avisos = diagnosticar_cena(context.scene, dados.sala(), dados.imersiva())
        for aviso in avisos:
            self.report({"WARNING"}, aviso)
        for erro in erros:
            self.report({"ERROR"}, erro)
        if erros:
            return {"CANCELLED"}
        if not avisos:
            self.report({"INFO"}, "Cena conferida, sem avisos")
        return {"FINISHED"}


def register() -> None:
    bpy.utils.register_class(SALA_OT_conferir)


def unregister() -> None:
    bpy.utils.unregister_class(SALA_OT_conferir)
