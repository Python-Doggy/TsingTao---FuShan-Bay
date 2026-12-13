"""Final high-resolution render pass + FBX/blend export.

Renders four composed views of the Qingdao Fushan Bay model with Cycles:
  * 01_hero_lighthouse   - white lighthouse, marina, skyline and conference centre
  * 02_aerial_bay        - the curved bay and complete CBD waterfront
  * 03_conference_center - flying-eave conference centre and glass colonnade
  * 04_boardwalk         - teak boardwalk, railing, lamps, marina

Raw images are written to qingdao/renders/raw; postprocess.py grades them into
qingdao/renders/final and makes a contact sheet.
"""

from __future__ import annotations

import math
import os
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blender_scene as bs


ROOT = bs.ROOT
OUT = os.path.join(ROOT, "qingdao", "output")
RAW = os.path.join(ROOT, "qingdao", "renders", "raw")
os.makedirs(OUT, exist_ok=True)
os.makedirs(RAW, exist_ok=True)

VIEWS = [
    # name, camera position (glTF), target (glTF), lens, description
    ("hero_lighthouse", (620, 22, -200), (390, 24, -45), 46.0,
     "White lighthouse, marina and sailboats, with the CBD skyline and the "
     "golden conference-centre roof beyond."),
    ("aerial_bay", (500, 240, -800), (-100, 45, 200), 32.0,
     "Aerial overview of the curved Fushan Bay coastline, boardwalk, marina and "
     "dense glass-curtain-wall CBD."),
    ("conference_center", (-30, 70, -170), (-250, 22, 242), 42.0,
     "Qingdao International Conference Center: 264 m flying roof, upturned "
     "corners, forty-column colonnade and the bronze-and-stone name wall."),
    ("boardwalk", (120, 7.0, 167.5), (420, 4.8, 123.8), 38.0,
     "Seaside timber boardwalk with cable railing, lamps, benches and the marina."),
]


def configure():
    bs.clear()
    bs.import_scene()
    bs.setup_world(strength=1.0, ambient_strength=0.30)
    bs.setup_sun()
    for o in bpy.data.objects:
        if o.type == "LIGHT" and o.data.type == "SUN":
            o.data.energy = 8.0
    bs.setup_practical_lights()
    bs.improve_water()
    bs.improve_hills()
    scene = bs.setup_render(res_x=1600, res_y=1000, samples=64)
    scene.use_nodes = False
    scene.cycles.adaptive_threshold = 0.01
    scene.cycles.use_adaptive_sampling = True
    scene.view_settings.exposure = 0.12
    scene.view_settings.look = "AgX - Medium High Contrast"
    # All cameras stay in the .blend for future re-framing.
    for name, pos, target, lens, _desc in VIEWS:
        bs.make_camera("Camera_" + name, pos, target, lens=lens)
    return scene


def render_views():
    scene = bpy.context.scene
    results = []
    for name, pos, target, lens, desc in VIEWS:
        cam = scene.objects.get("Camera_" + name)
        scene.camera = cam
        path = os.path.join(RAW, f"{name}.png")
        t = time.time()
        bs.render(path)
        print("rendered", name, round(time.time() - t, 1), "s", flush=True)
        results.append((name, path, desc))
    return results


def export_blend_and_fbx():
    scene = bpy.context.scene
    # Pack all images so the .blend and FBX are self-contained.
    try:
        bpy.ops.file.pack_all()
    except Exception as exc:
        print("pack_all warning:", exc, flush=True)
    # Save the authored scene with all cameras, lights and the render setup.
    blend_path = os.path.join(OUT, "Qingdao_FushanBay_CBD.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    print("saved blend", blend_path, flush=True)
    # Export the model only, with textures embedded.
    bpy.ops.object.select_all(action="DESELECT")
    mesh_objects = [o for o in scene.objects if o.type == "MESH"]
    for o in mesh_objects:
        o.select_set(True)
    if mesh_objects:
        bpy.context.view_layer.objects.active = mesh_objects[0]
    fbx_path = os.path.join(OUT, "Qingdao_FushanBay_CBD.fbx")
    bpy.ops.export_scene.fbx(
        filepath=fbx_path,
        use_selection=True,
        object_types={"MESH"},
        apply_scale_options="FBX_SCALE_ALL",
        axis_forward="-Z",
        axis_up="Y",
        use_mesh_modifiers=True,
        mesh_smooth_type="FACE",
        embed_textures=True,
        path_mode="COPY",
        batch_mode="OFF",
        use_batch_own_dir=False,
    )
    print("saved fbx", fbx_path, flush=True)
    return blend_path, fbx_path


def main():
    scene = configure()
    results = render_views()
    blend_path, fbx_path = export_blend_and_fbx()
    print("FINAL_RENDER_DONE", flush=True)


if __name__ == "__main__":
    main()
