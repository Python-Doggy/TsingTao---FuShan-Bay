"""PBR material library for the Qingdao Fushan Bay scene."""

from __future__ import annotations

import os
from typing import Dict, Optional

from PIL import Image
from trimesh.visual.material import PBRMaterial

import textures as texmod


class Materials:
    def __init__(self, specs: Dict[str, dict], verbose: bool = True):
        self.specs = specs
        self.cache: Dict[str, PBRMaterial] = {}
        self.verbose = verbose

    # ------------------------------------------------------------------
    def texture(self, name: str) -> PBRMaterial:
        if name in self.cache:
            return self.cache[name]
        spec = self.specs[name]
        mat = PBRMaterial(
            name=name,
            baseColorTexture=spec["base"],
            baseColorFactor=[1.0, 1.0, 1.0, 1.0],
            metallicFactor=1.0,
            roughnessFactor=1.0,
            metallicRoughnessTexture=spec["orm"],
            normalTexture=spec["normal"],
            doubleSided=spec.get("double_sided", False),
        )
        self.cache[name] = mat
        return mat

    # ------------------------------------------------------------------
    def solid(self, name: str, color, metallic=0.0, roughness=0.5,
              emission=None, double_sided=False, alpha=None) -> PBRMaterial:
        if name in self.cache:
            return self.cache[name]
        rgba = list(color) + [1.0]
        if alpha is not None:
            rgba[3] = float(alpha)
        mat = PBRMaterial(
            name=name,
            baseColorFactor=rgba,
            metallicFactor=float(metallic),
            roughnessFactor=float(roughness),
            emissiveFactor=list(emission) if emission is not None else None,
            doubleSided=double_sided,
        )
        if alpha is not None and alpha < 1.0:
            mat.alphaMode = "BLEND"
        self.cache[name] = mat
        return mat

    # ------------------------------------------------------------------
    # common shorthands
    def glass(self, variant: str) -> PBRMaterial:
        return self.texture(variant)

    def stone(self, name="Stone_Limestone") -> PBRMaterial:
        return self.texture(name)

    def metal_gold(self) -> PBRMaterial:
        return self.texture("Metal_Gold")

    def metal_white(self) -> PBRMaterial:
        return self.texture("Metal_White")

    def metal_dark(self) -> PBRMaterial:
        return self.texture("Metal_Dark")

    def wood(self) -> PBRMaterial:
        return self.texture("Wood_Deck")

    def water(self) -> PBRMaterial:
        return self.texture("Water_Sea")

    def paving(self) -> PBRMaterial:
        return self.texture("Paving_Plaza")

    def granite(self) -> PBRMaterial:
        return self.texture("Stone_Granite")

    def concrete(self) -> PBRMaterial:
        return self.texture("Concrete_Seawall")

    def grass(self) -> PBRMaterial:
        return self.texture("Ground_Grass")

    def asphalt(self) -> PBRMaterial:
        return self.texture("Ground_Asphalt")

    # ------------------------------------------------------------------
    def build_commons(self):
        # vegetation
        self.solid("Tree_Green_A", (0.13, 0.24, 0.09), roughness=0.82)
        self.solid("Tree_Green_B", (0.18, 0.30, 0.11), roughness=0.8)
        self.solid("Tree_Green_C", (0.22, 0.34, 0.14), roughness=0.78)
        self.solid("Tree_Green_D", (0.09, 0.19, 0.07), roughness=0.85)
        self.solid("Tree_Trunk", (0.20, 0.14, 0.09), roughness=0.86)
        self.solid("Hedge_Green", (0.10, 0.22, 0.08), roughness=0.84)
        self.solid("Soil", (0.16, 0.12, 0.08), roughness=0.9)
        # boats and harbour details
        self.solid("Boat_Hull_White", (0.82, 0.83, 0.80), roughness=0.26, metallic=0.05)
        self.solid("Boat_Hull_Blue", (0.045, 0.12, 0.20), roughness=0.22, metallic=0.08)
        self.solid("Boat_Hull_Navy", (0.02, 0.06, 0.10), roughness=0.2, metallic=0.1)
        self.solid("Boat_Trim", (0.58, 0.42, 0.20), roughness=0.35, metallic=0.4)
        self.solid("Boat_Deck", (0.45, 0.31, 0.18), roughness=0.58)
        self.solid("Sail_White", (0.93, 0.92, 0.87), roughness=0.62, double_sided=True)
        self.solid("Sail_Cream", (0.88, 0.83, 0.72), roughness=0.66, double_sided=True)
        self.solid("Mast_Alu", (0.72, 0.74, 0.75), roughness=0.28, metallic=0.75)
        self.solid("Rigging", (0.16, 0.17, 0.17), roughness=0.4, metallic=0.4)
        self.solid("Dock_Foam", (0.72, 0.73, 0.69), roughness=0.7)
        self.solid("Dock_Post", (0.18, 0.20, 0.20), roughness=0.45, metallic=0.3)
        # urban details
        self.solid("Road_Marking", (0.86, 0.85, 0.79), roughness=0.55)
        self.solid("Curb_Stone", (0.55, 0.53, 0.49), roughness=0.6)
        self.solid("Car_Glass", (0.07, 0.12, 0.16), roughness=0.08, metallic=0.55)
        self.solid("Car_White", (0.75, 0.76, 0.74), roughness=0.24, metallic=0.4)
        self.solid("Car_Black", (0.025, 0.028, 0.03), roughness=0.22, metallic=0.45)
        self.solid("Car_Silver", (0.44, 0.46, 0.47), roughness=0.25, metallic=0.55)
        self.solid("Car_Blue", (0.05, 0.16, 0.28), roughness=0.24, metallic=0.4)
        self.solid("Car_Red", (0.38, 0.04, 0.045), roughness=0.25, metallic=0.4)
        self.solid("Tyre", (0.025, 0.025, 0.025), roughness=0.8)
        # waterfront
        self.solid("Rock_Grey", (0.30, 0.31, 0.29), roughness=0.9)
        self.solid("Rock_Dark", (0.19, 0.20, 0.19), roughness=0.86)
        self.solid("Railing_Metal", (0.12, 0.14, 0.15), roughness=0.4, metallic=0.65)
        self.solid("Railing_Cable", (0.52, 0.53, 0.52), roughness=0.3, metallic=0.75)
        self.solid("Lamp_Glass", (0.96, 0.86, 0.62), roughness=0.18, metallic=0.0,
                   emission=(1.0, 0.75, 0.38))
        self.solid("Bench_Wood", (0.32, 0.21, 0.12), roughness=0.58)
        self.solid("Planter_Stone", (0.56, 0.55, 0.51), roughness=0.65)
        self.solid("Flag_Blue", (0.05, 0.18, 0.34), roughness=0.7, double_sided=True)
        self.solid("Flag_Yellow", (0.88, 0.67, 0.10), roughness=0.7, double_sided=True)
        self.solid("Flag_Red", (0.60, 0.06, 0.08), roughness=0.7, double_sided=True)
        self.solid("Flag_Green", (0.05, 0.26, 0.15), roughness=0.7, double_sided=True)
        self.solid("Flag_Cyan", (0.06, 0.37, 0.45), roughness=0.7, double_sided=True)
        self.solid("Flag_White", (0.88, 0.88, 0.84), roughness=0.7, double_sided=True)
        # lighthouse
        self.solid("Lantern_Glass", (0.66, 0.82, 0.85), roughness=0.05, metallic=0.15,
                   alpha=0.32, double_sided=True)
        self.solid("Lantern_Lens", (1.0, 0.82, 0.42), roughness=0.05, metallic=0.0,
                   emission=(1.0, 0.63, 0.18))
        self.solid("Beacon_Red", (0.75, 0.03, 0.02), roughness=0.3, metallic=0.1,
                   emission=(1.0, 0.02, 0.0))
        # artwork / misc
        self.solid("Bronze_Dark", (0.09, 0.08, 0.07), roughness=0.4, metallic=0.4)
        self.solid("Solar_Panel", (0.02, 0.04, 0.08), roughness=0.16, metallic=0.6)
        self.solid("People_Dark", (0.07, 0.08, 0.09), roughness=0.7)
        self.solid("People_Skin", (0.58, 0.42, 0.31), roughness=0.6)


def load_materials(verbose=True) -> Materials:
    specs = texmod.build_texture_library(verbose=verbose)
    mats = Materials(specs, verbose=verbose)
    mats.build_commons()
    return mats
