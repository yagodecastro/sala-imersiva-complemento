"""Scene validation ("Conferir") for the add-on UI and pre-render checks on the VM."""
from __future__ import annotations

import math

import bpy

from . import dados

_ROLL_LIMITE_RAD = math.radians(0.5)
_LENTE_PADRAO_MM = 35.0


def _inclinacao_e_horizonte(cam_obj: object, sala: dados.Sala) -> tuple[float, float]:
    """Return `(roll_deg, horizonte)` from a camera's world rotation and room wall height."""
    euler = cam_obj.matrix_world.to_euler("YXZ")
    roll_deg = abs(math.degrees(float(euler.y)))
    pitch = float(euler.x) - (math.pi / 2.0)
    parede_a = sala.paredes[0]
    dist_a = sala.profundidade / 2.0 if hasattr(sala, "profundidade") else 4.0
    altura = max(0.001, parede_a.altura_m if hasattr(parede_a, "altura_m") else sala.altura_desenhada)
    horizonte = 0.5 - math.tan(pitch) * dist_a / altura
    return roll_deg, horizonte


def diagnosticar_cena(cena: object, sala: dados.Sala) -> tuple[list[str], list[str]]:
    """Validate `cena` and return `(erros, avisos)` in Portuguese."""
    erros: list[str] = []
    avisos: list[str] = []

    if int(getattr(cena, "frame_end", 0)) < int(getattr(cena, "frame_start", 1)):
        erros.append("a cena dura 0 quadros")

    fontes_cena = list(getattr(cena, "sala_imersiva_fontes", ()))
    seq = getattr(cena, "sequence_editor", None)
    faixas_cena = [
        f for f in (getattr(seq, "strips_all", ()) if seq else ())
        if getattr(f, "type", None) == "SCENE" and not getattr(f, "mute", False)
    ]

    if not fontes_cena and not faixas_cena and getattr(cena, "camera", None) is None:
        erros.append("a cena não tem câmera ativa")

    for faixa in faixas_cena:
        cam_faixa = getattr(faixa, "scene_camera", None) or getattr(getattr(faixa, "scene", None), "camera", None)
        if cam_faixa is None:
            erros.append(f'a faixa "{faixa.name}" não tem câmera')

    telas_cobertas: set[str] = set()
    for item in fontes_cena:
        telas_cobertas.add(str(item.tela))
        if item.tipo == "IMERSIVA" and item.camera is not None:
            cam_data = item.camera.data
            if getattr(cam_data, "type", "PERSP") != "PERSP" or abs(float(getattr(cam_data, "lens", _LENTE_PADRAO_MM)) - _LENTE_PADRAO_MM) > 0.5:
                avisos.append(f'a lente da câmera "{item.camera.name}" não muda a sala')
            roll_deg, horizonte = _inclinacao_e_horizonte(item.camera, sala)
            if roll_deg > 0.5:
                avisos.append(f'inclinação lateral de {roll_deg:.1f}° ignorada na câmera "{item.camera.name}"')
            if horizonte < 0.0 or horizonte > 1.0:
                avisos.append(f'horizonte ({horizonte:.2f}) fora de [0, 1] na câmera "{item.camera.name}"')

    if not fontes_cena and not faixas_cena and getattr(cena, "camera", None) is not None:
        telas_cobertas.add(sala.paredes[0].nome)

    if telas_cobertas and not any(getattr(item, "tipo", "") in ("IMERSIVA", "FAIXA_LARGA") for item in fontes_cena):
        for sup in (*sala.paredes, sala.piso):
            if sup.nome not in telas_cobertas:
                avisos.append(f"{sup.nome} sem fonte")

    return erros, avisos


class SALA_OT_conferir(bpy.types.Operator):  # noqa: N801
    """Validate scene cameras, duration, and surface sources."""

    bl_idname = "sala_imersiva.conferir"
    bl_label = "Conferir"

    def execute(self, context: bpy.types.Context) -> set[str]:
        erros, avisos = diagnosticar_cena(context.scene, dados.sala())
        for av in avisos:
            self.report({"WARNING"}, av)
        for err in erros:
            self.report({"ERROR"}, err)
        if erros:
            return {"CANCELLED"}
        if not avisos:
            self.report({"INFO"}, "Cena conferida sem avisos")
        return {"FINISHED"}


def register() -> None:
    bpy.utils.register_class(SALA_OT_conferir)


def unregister() -> None:
    bpy.utils.unregister_class(SALA_OT_conferir)
