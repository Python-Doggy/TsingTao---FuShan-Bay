from __future__ import annotations
import math
import os
import sys
import bpy
from mathutils import Vector

ROOT = r"C:\Users\HP\Documents\deepseek-harness\default-workspace"
GLB = os.path.join(ROOT, "qingdao", "output", "Qingdao_FushanBay_CBD.glb")
RENDERS = os.path.join(ROOT, "qingdao", "renders")
os.makedirs(RENDERS, exist_ok=True)

def gl(x, y, z):
    return Vector((x, -z, y))

def look_at(obj, target):
    d = Vector(target) - obj.location
    obj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()

def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)

def import_scene():
    bpy.ops.import_scene.gltf(filepath=GLB)
    return bpy.context.scene

def setup_world(strength=1.0, ambient_strength=0.42):
    scene = bpy.context.scene
    world = bpy.data.worlds.new("QingdaoSky")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    sky_path = os.path.join(ROOT, "qingdao", "textures", "Sky_Qingdao_Equirect.png")
    if os.path.exists(sky_path):
        env.image = bpy.data.images.load(sky_path)
        env.image.colorspace_settings.name = "sRGB"
    else:
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "NISHITA"
        sky.sun_disc = False
        sky.sun_elevation = math.radians(34.0)
        bg_fallback = nt.nodes.new("ShaderNodeBackground")
        nt.links.new(sky.outputs["Color"], bg_fallback.inputs["Color"])
        env = None
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_light = nt.nodes.new("ShaderNodeBackground")
    if env is not None:
        nt.links.new(env.outputs["Color"], bg_cam.inputs["Color"])
        nt.links.new(env.outputs["Color"], bg_light.inputs["Color"])
    else:
        nt.links.new(bg_fallback.outputs["Background"], bg_cam.inputs["Color"])
        nt.links.new(bg_fallback.outputs["Background"], bg_light.inputs["Color"])
    bg_cam.inputs["Strength"].default_value = strength
    bg_light.inputs["Strength"].default_value = ambient_strength
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bg_light.outputs["Background"], mix.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return world

def setup_sun():
    scene = bpy.context.scene
    sun_data = bpy.data.lights.new("Sun", type="SUN")
    sun = bpy.data.objects.new("Sun", sun_data)
    bpy.context.collection.objects.link(sun)
    sun.location = (700, 1050, 620)
    look_at(sun, (0, 0, 0))
    sun_data.energy = 7.5
    sun_data.angle = math.radians(1.3)
    sun_data.color = (1.0, 0.91, 0.78)
    return sun

def setup_haze(density=0.00014):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 650))
    obj = bpy.context.object
    obj.name = "Atmosphere_Haze"
    obj.scale = (4200, 4200, 1650)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    mat = bpy.data.materials.new("Atmosphere_Haze")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = (0.67, 0.78, 0.90, 1.0)
    vol.inputs["Density"].default_value = density
    vol.inputs["Anisotropy"].default_value = 0.25
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    obj.data.materials.append(mat)
    return obj

def _principled(mat):
    if not mat or not mat.use_nodes:
        return None
    for n in mat.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED":
            return n
    return None

def improve_water():
    mat = bpy.data.materials.get("Water_Sea")
    if not mat:
        return
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = _principled(mat)
    if not bsdf:
        return
    for name, value in (("Roughness", 0.11), ("Metallic", 0.0),
                        ("IOR", 1.333), ("Specular IOR Level", 0.52)):
        if name in bsdf.inputs:
            inp = bsdf.inputs[name]
            for link in list(inp.links):
                nt.links.remove(link)
            inp.default_value = value
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 0.021
    n1.inputs["Detail"].default_value = 10.0
    n1.inputs["Roughness"].default_value = 0.66
    n1.inputs["Lacunarity"].default_value = 2.2
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])
    n2 = nt.nodes.new("ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = 0.125
    n2.inputs["Detail"].default_value = 6.0
    n2.inputs["Roughness"].default_value = 0.58
    nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "DIAGONAL"
    wave.inputs["Scale"].default_value = 0.038
    wave.inputs["Distortion"].default_value = 7.0
    wave.inputs["Detail"].default_value = 2.0
    wave.inputs["Detail Scale"].default_value = 2.4
    nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])
    mix1 = nt.nodes.new("ShaderNodeMixRGB")
    mix1.blend_type = "ADD"
    mix1.inputs[0].default_value = 0.55
    nt.links.new(n1.outputs["Fac"], mix1.inputs[1])
    nt.links.new(n2.outputs["Fac"], mix1.inputs[2])
    mix2 = nt.nodes.new("ShaderNodeMixRGB")
    mix2.blend_type = "ADD"
    mix2.inputs[0].default_value = 0.28
    nt.links.new(mix1.outputs[0], mix2.inputs[1])
    nt.links.new(wave.outputs["Fac"], mix2.inputs[2])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.9
    bump.inputs["Distance"].default_value = 0.32
    nt.links.new(mix2.outputs[0], bump.inputs["Height"])
    norm_map = next((n for n in nt.nodes if n.type == "NORMAL_MAP"), None)
    if norm_map:
        norm_map.inputs["Strength"].default_value = 0.55
        nt.links.new(norm_map.outputs["Normal"], bump.inputs["Normal"])
    normal_in = bsdf.inputs.get("Normal")
    if normal_in:
        for link in list(normal_in.links):
            nt.links.remove(link)
        nt.links.new(bump.outputs["Normal"], normal_in)
    base = bsdf.inputs.get("Base Color")
    if base and base.links:
        tint = nt.nodes.new("ShaderNodeMixRGB")
        tint.blend_type = "MULTIPLY"
        tint.inputs[0].default_value = 0.50
        tint.inputs[2].default_value = (0.44, 0.66, 0.76, 1.0)
        nt.links.new(base.links[0].from_socket, tint.inputs[1])
        nt.links.new(tint.outputs[0], base)

def improve_hills():
    for mat_name in ("Hill_Front", "Hill_Back", "Hill_Foothill"):
        mat = bpy.data.materials.get(mat_name)
        if not mat or not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = _principled(mat)
        if not bsdf:
            continue
        tc = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 7.0
        noise.inputs["Detail"].default_value = 8.0
        noise.inputs["Roughness"].default_value = 0.68
        nt.links.new(tc.outputs["Generated"], noise.inputs["Vector"])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.30
        ramp.color_ramp.elements[0].color = (0.075, 0.115, 0.105, 1)
        ramp.color_ramp.elements[1].position = 0.75
        ramp.color_ramp.elements[1].color = (0.185, 0.245, 0.235, 1)
        nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.22
        bump.inputs["Distance"].default_value = 15.0
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        if bsdf.inputs.get("Normal"):
            nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def setup_practical_lights():
    """Soft architectural fill for the deep eaves and the entrance portico."""
    scene = bpy.context.scene
    def area(name, loc, target, size, size_y, power, color):
        data = bpy.data.lights.new(name, type="AREA")
        data.shape = "RECTANGLE"
        data.size = size
        data.size_y = size_y
        data.energy = power
        data.color = color
        obj = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(obj)
        obj.location = gl(*loc)
        look_at(obj, gl(*target))
        return obj
    # broad, warm facade wash under the conference centre roof
    area("CC_FacadeFill", (-250, 38, 132), (-250, 22, 215), 150, 35, 2600,
         (1.0, 0.82, 0.60))
    # a smaller pool of warm light at the ceremonial entrance
    area("CC_EntranceFill", (-250, 12, 173), (-250, 12, 205), 50, 14, 900,
         (1.0, 0.76, 0.48))
    # gentle fill for the marina and lighthouse close shots
    area("Marina_Fill", (360, 35, -150), (400, 8, 50), 120, 60, 1600,
         (0.72, 0.84, 1.0))


def setup_compositor():
    scene = bpy.context.scene
    scene.view_layers[0].use_pass_mist = True
    scene.world.mist_settings.start = 250.0
    scene.world.mist_settings.depth = 1900.0
    scene.world.mist_settings.falloff = "QUADRATIC"
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    denoise = nt.nodes.new("CompositorNodeDenoise")
    nt.links.new(rl.outputs["Image"], denoise.inputs["Image"])
    glare = nt.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "HIGH"
    glare.threshold = 0.9
    glare.size = 7
    nt.links.new(denoise.outputs["Image"], glare.inputs["Image"])
    # subtle aerial perspective
    mist = nt.nodes.new("CompositorNodeMath")
    mist.operation = "MULTIPLY"
    mist.inputs[1].default_value = 0.34
    nt.links.new(rl.outputs["Mist"], mist.inputs[0])
    mix = nt.nodes.new("CompositorNodeMixRGB")
    mix.blend_type = "MIX"
    mix.inputs[1].default_value = (0.72, 0.80, 0.86, 1.0)
    nt.links.new(glare.outputs["Image"], mix.inputs[2])
    nt.links.new(mist.outputs["Value"], mix.inputs[0])
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(mix.outputs[0], comp.inputs["Image"])


def setup_render(res_x=960, res_y=600, samples=32):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaption = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 4
    scene.cycles.use_fast_gi = True
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.45
    return scene


def make_camera(name, cam_gltf, target_gltf, lens=34.0, sensor=36.0):
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new(name)
    cam = bpy.data.objects.new(name, cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = gl(*cam_gltf)
    look_at(cam, gl(*target_gltf))
    cam_data.lens = lens
    cam_data.sensor_width = sensor
    cam_data.clip_start = 1.0
    cam_data.clip_end = 6000.0
    scene.camera = cam
    return cam


def render(path):
    scene = bpy.context.scene
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("rendered", path, flush=True)


def main():
    clear()
    import_scene()
    setup_world(strength=0.9)
    setup_sun()
    improve_water()
    setup_render(res_x=1120, res_y=700, samples=32)
    setup_compositor()
    cam = make_camera("HeroCamera", (500, 240, -800), (-30, 65, 200), lens=32.0)
    render(os.path.join(RENDERS, "draft_hero2.png"))

if __name__ == "__main__":
    main()
