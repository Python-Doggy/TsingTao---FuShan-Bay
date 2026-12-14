《浮山湾生成图景》 / Fushan Bay: A Procedural City
程序化生成（Procedural Generation）建筑场景 · 代码与创作说明
Python + NumPy + Pillow + trimesh + Blender Cycles · 2026

一、作品陈述
《浮山湾生成图景》不是在一张空白画布上手动摆出的城市，而是由一组海岸线函数、塔楼参数、材质合成规则和渲染参数共同“长”出来的滨海场景。作品把青岛浮山湾的弧形海岸、密集的玻璃幕墙 CBD、奥帆中心的白色灯塔与帆船码头、海滨木栈道，以及青岛国际会议中心的飞檐曲面屋顶，转译成可执行、可复现的三维生成系统。

代码从一条数学岸线开始：岸线决定地形、木栈道、防浪堤、道路和建筑基面；塔楼不是单独建模，而是由高度、平面类型、退台比例、冠部类型、玻璃材质等参数组合而成；会议中心的 264 m 展翼屋顶由参数曲面和曲线管道生成；立面窗格、石材、木纹、海水法线则由程序化图像合成。最后，GLB 被导入 Blender，经日光、环境光、水材质和相机系统渲染为四幅 1600 × 1000 的建筑影像。

作品的重点不是“复制一栋楼”，而是把城市形态拆成可调参数与生成规则：岸线、塔楼语法、地标语法、材质语法与渲染语法。

二、程序化系统

参数层
  ├─ 海岸线函数 / 道路偏移 / 地形网格
  ├─ 49 组塔楼参数（位置、宽深、高度、平面类型、冠部、玻璃）
  ├─ 地标参数（灯塔、码头、会议中心屋顶、广场）
  └─ 材质参数（窗格、金属度、粗糙度、颜色族）
        ↓
几何生成（Python / trimesh）
  ├─ MeshBuilder：box / prism / tapered_prism / ribbon / height_surface
  ├─ 建筑：退台、切角、椭圆、双塔连桥、冠顶、桅杆、立面竖梃
  ├─ 地标：曲面屋顶、起翘尖角、40 柱柱廊、灯塔、浮桥与帆船
  └─ 地形 / 海岸 / 天空 / 海水
        ↓
UV + 程序化 PBR 贴图（NumPy / Pillow）
  ├─ 窗格基础色 / ORM / 法线
  ├─ 石材、木材、金属、混凝土、草地、水面、招牌、旗帜
  └─ 固定随机种子，保证可复现
        ↓
场景装配 + GLB 导出（trimesh）
        ↓
Blender（glTF 导入 + 日光 + 环境 + 水材质 + 相机）
        ↓
Cycles 渲染 + 后期调色 + 联系表
2.1 海岸线：一条函数生成整条滨海界面

# qingdao/build_scene.py
def SHORE(x: float) -> float:
    return 160.0 - 0.00030 * x * x
岸线是一个开口向海的抛物线。shore_path() 沿 x 采样后，配合 ribbon_edges() 生成：

弧形花岗岩防浪墙；
8 m 宽石材前场；
7.4 m 宽木栈道；
绿化带、沿海道路、公园与码头岸线。
一个函数同时约束了几十种几何构件，使“弧形海岸线”成为整个场景的统一坐标骨架。

2.2 塔楼语法：参数组合，而不是逐栋建模
塔楼由 TOWERS 参数表驱动（约 49 组）：


dict(
    x=-98, z=620, w=44, d=42, h=270,
    glass="Glass_Graphite",
    style="setback",
    crown="spire",
    landmark=True,
)
build_tower() 根据这些参数生成：

裙房、入口玻璃与雨篷；
slab / chamfer / setback / taper / oval / podium 等平面类型；
分段退台与顶部冠部（flat / mech / crown / angled / spire）；
转角金属收边、竖向遮阳肋、顶部设备层、天线与红色航空障碍灯；
基于立面高度的 UV 偏移，使每栋楼的窗格不重复。
代表性生成片段：


# qingdao/build_scene.py
sections = [(0.0, 0.50, 1.00), (0.50, 0.78, 0.86), (0.78, 1.0, 0.68)]
for f0, f1, scale in sections:
    p0 = _tower_poly(style, x, z, w, d, prev_scale)
    p1 = _tower_poly(style, x, z, w, d, scale)
    b.tapered_prism(p0, p1, y0 + H * f0, y0 + H * f1, ...)
2.3 地标语法：会议中心的飞檐屋顶
会议中心屋顶不是固定网格，而是一个参数曲面：


# qingdao/build_scene.py — _build_roof_shell()
def hfun(x, z):
    ax = abs((x - cx) / hx)
    az = abs((z - cz) / hz)
    m = max(ax, az)
    return (top_center
            - (top_center - top_edge) * (m ** slope_power)
            + corner_uplift * ((ax * az) ** 3))
top_center - top_edge 控制屋面中央与檐口的落差；
slope_power 控制中式屋面“上陡下缓”的凹曲率；
(ax * az) ** 3 在四角抬升，形成飞檐起翘；
再叠加 30 条瓦缝肋、4 条戗脊、中央屋脊、三层檐口线脚与金色曲线尖角。
屋顶的 UV 直接以米为单位映射金属板贴图；40 根柱由 np.linspace 在 14 + 12 + 7 + 7 的分布上生成——柱、檐、幕墙、入口格栅全部来自同一组坐标。

2.4 材质语法：程序化 PBR 贴图
玻璃幕墙不是一张照片，而是按楼层/开间生成的 1024² 图集：


# qingdao/textures.py
for by in range(floors):
    for bx in range(bays):
        c = palette[(bx * 3 + by * 5 + seed) % len(palette)]
        base_pane = c * tint * (1 - reflection_mix) + reflected_sky * reflection_mix
        img[region] = base_pane * grad
再生成：

Base Color：窗格色、天空反射、室内百叶、室内灯光；
ORM：玻璃金属度 / 窗框粗糙度 / 遮阳带；
Normal：窗框、横梁、金属竖梃的凹凸；
招牌 / 旗帜：Pillow 绘制中文与英文，输出 PNG 并挂到网格上。

PBRMaterial(
    baseColorTexture=base,
    metallicRoughnessTexture=orm,
    normalTexture=normal,
    metallicFactor=1.0,
    roughnessFactor=1.0,
)
最终 GLB 内嵌 63 张 PNG 贴图（21 组基础色 / ORM / 法线），对应 21 个带贴图的 PBR 材质。

2.5 场景装配与导出

def assemble() -> Scene:
    mats = Materials(get_texture_library(), verbose=True)
    scene = Scene(mats)
    build_water(scene)
    build_land(scene)
    build_hills(scene)
    build_boardwalk(scene)
    build_boardwalk_vegetation(scene)
    build_marina(scene)
    build_breakwater(scene)
    build_conference_center(scene)
    build_city(scene)
    return scene
导出由 Scene.export_glb() 完成：为每个独立对象写出 glTF 节点，包含法线、UV、材质和项目元数据 extras。

三、代码结构
文件	主要职责
qingdao/build_scene.py	场景总装：海岸线、地形、木栈道、码头、灯塔、会议中心、CBD、树木、车辆、帆船；输出 GLB 与 manifest。
qingdao/geometry.py	通用 MeshBuilder：box / prism / tapered prism / ribbon / tube / 曲面 height surface、UV 与法线工具。
qingdao/textures.py	程序化 PBR 贴图库：玻璃、石材、木材、金属、混凝土、草地、海水、招牌、旗帜。
qingdao/materials.py	将贴图库包装为 trimesh PBRMaterial，并管理纯色材质（船、树、车、灯、旗等）。
qingdao/sky.py	生成 4096 × 2048 赤道全景天空（云、太阳、海雾）。
qingdao/blender_scene.py	Blender 端：日光、环境光、水材质、山体材质、建筑补光、相机与输出。
qingdao/final_render.py	四机位 1600 × 1000 Cycles 渲染 + .blend 保存 + FBX 导出。
qingdao/postprocess.py	后期调色、辉光、暗角、颗粒、拼版联系表。
qingdao/fix_fbx.py	重新导出带独立贴图名的 FBX，避免 Blender 内嵌贴图重名塌缩。
run_pipeline.ps1	Windows 一键执行全部步骤。
四、可复现性与参数
海岸线：SHORE(x) = 160 − 0.00030 x²。
核心区：约 X −1080…860 m，Z −60…800 m；海平面 Y = 0。
塔楼：49 组显式参数；固定种子控制树木、飘窗、码头细节。
会议中心：264 m 展翼、40 柱、檐口 3 层线脚、屋面 30 条瓦缝肋。
输出 GLB：918 个节点、78 个材质、63 张贴图、约 57.2 万三角面，29.6 MB。
渲染：1600 × 1000，Cycles CPU，64 samples，OpenImageDenoise，AgX Medium High Contrast。
主要软件：Blender 4.3.2；Python 3.12；trimesh 5.x；Pillow；NumPy；SciPy（仅 trimesh 法线导出使用）。
程序化不等于完全随机：塔楼参数、材料族、相机和光照都是人工设定的规则，随机数只用于窗格、树木、砖缝、帆船角度等局部变化，以保证作品的可控性与可复现性。

五、如何运行
环境
Windows 10/11；
Python 3.12；
Blender 4.3+（blender 在 PATH 中，或设置 BLENDER 环境变量）；
pip install -r requirements.txt。
一键运行

# 在 Qingdao_Procedural_Source 根目录
./run_pipeline.ps1
或者逐步运行：


python qingdao/sky.py                        # 生成天空
python qingdao/build_scene.py                # 生成几何 + PBR 贴图 + GLB
blender -b --factory-startup --python qingdao/final_render.py
python qingdao/postprocess.py                # 调色 + 联系表
blender -b --factory-startup --python qingdao/fix_fbx.py
目录约定

Qingdao_Procedural_Source/
├─ qingdao/
│  ├─ build_scene.py
│  ├─ textures.py
│  ├─ geometry.py
│  ├─ materials.py
│  ├─ sky.py
│  ├─ blender_scene.py
│  ├─ final_render.py
│  ├─ postprocess.py
│  └─ fix_fbx.py
├─ requirements.txt
└─ run_pipeline.ps1
运行后会生成：


qingdao/textures/     # 程序化 PBR 贴图与天空
qingdao/output/       # GLB / FBX / BLEND / manifest
qingdao/renders/      # raw / final / contact sheet
代码中的中文招牌使用 Windows 字体（微软雅黑）。在无该字体的系统上，可将 textures.py 中的 FONT_CN 指向其他中文字体。

六、作品简介（可直接用于作品集 / 展览）
中文（80–120 字）

《浮山湾生成图景》以程序化生成为方法，将青岛浮山湾的海岸线、CBD 玻璃幕墙群、奥帆中心灯塔与青岛国际会议中心转译为可执行的三维系统。规则控制城市，随机只负责细节；最终在 Blender 的日光与海风中生成一组可漫游、可复现的建筑影像。

English (short)

Fushan Bay: A Procedural City is a rule-based 3D reconstruction of Qingdao's coastal CBD. A parametric shoreline, a tower grammar, landmark generators and procedural PBR textures produce a dense, reproducible waterfront scene—rendered in daylight with Blender Cycles.

技术关键词

procedural modeling · parametric architecture · tower grammar · PBR texture synthesis · glTF · Blender Cycles · architectural visualization

七、边界与说明
这是一个面向视觉呈现与空间研究的艺术化重建，不是测绘级 BIM，也不对应任何一栋楼的施工图。
会议中心的屋顶曲率、塔楼组合和景观细部为适配该场景做了设计化提炼；设计要点参考公开报道中的 264 m 展翼屋面、40 根外廊柱、“青岛金”金属板等描述。
代码保留了独立对象名（ConferenceCenter_FlyingRoof、Lighthouse_Tower、CBD_Tower_* 等），便于继续生成、替换与再创作。
交付资产中的 GLB 是完整 PBR 版本；FBX 因格式限制保留独立基础色/法线贴图与金属/粗糙度因子。
参考：上合青岛峰会的“华工设计”

This source bundle accompanies the delivered scene Qingdao_FushanBay_CBD.glb / .fbx / .blend.


目录

