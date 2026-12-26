"""
Unity Prefab Manager for MADWE
Day 4: Prefab system and asset loading pipeline
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from dataclasses import dataclass, asdict
import hashlib
import shutil
from PIL import Image


@dataclass
class PrefabDefinition:
    """Definition of a Unity prefab"""
    prefab_id: str
    prefab_name: str
    asset_path: str
    tile_type: str
    biome: str
    position_offset: Tuple[float, float, float] = (0, 0, 0)
    rotation_offset: Tuple[float, float, float] = (0, 0, 0)
    scale: Tuple[float, float, float] = (1, 1, 1)
    material_properties: Dict[str, Any] = None
    collider_type: str = "box"
    layer: str = "default"
    tags: List[str] = None
    
    def __post_init__(self):
        if self.material_properties is None:
            self.material_properties = {}
        if self.tags is None:
            self.tags = []


class PrefabManager:
    """Manages Unity prefab generation and placement"""
    
    def __init__(self, project_path: Path, asset_cache_path: Path):
        self.project_path = Path(project_path)
        self.asset_cache_path = Path(asset_cache_path)
        self.asset_cache_path.mkdir(parents=True, exist_ok=True)
        
        # Prefab registry
        self.prefab_registry: Dict[str, PrefabDefinition] = {}
        
        # Asset cache for generated textures/sprites
        self.asset_cache: Dict[str, str] = {}
        
        # Tile to prefab mapping
        self.tile_prefab_map: Dict[Tuple[str, int], str] = {}
        
        # Unity paths
        self.prefabs_path = self.project_path / "Assets" / "Prefabs" / "Generated"
        self.materials_path = self.project_path / "Assets" / "Materials" / "Generated"
        self.textures_path = self.project_path / "Assets" / "Textures" / "Generated"
        
        # Create directories
        for path in [self.prefabs_path, self.materials_path, self.textures_path]:
            path.mkdir(parents=True, exist_ok=True)
            
        # Load or create registry
        self._load_registry()
        
    def _load_registry(self):
        """Load prefab registry from file"""
        registry_path = self.asset_cache_path / "prefab_registry.json"
        
        if registry_path.exists():
            with open(registry_path, 'r') as f:
                data = json.load(f)
                for prefab_data in data['prefabs']:
                    prefab = PrefabDefinition(**prefab_data)
                    self.prefab_registry[prefab.prefab_id] = prefab
                    
                self.tile_prefab_map = {
                    tuple(k): v for k, v in data.get('tile_map', {}).items()
                }
                
    def save_registry(self):
        """Save prefab registry to file"""
        registry_path = self.asset_cache_path / "prefab_registry.json"
        
        data = {
            'prefabs': [asdict(p) for p in self.prefab_registry.values()],
            'tile_map': {str(k): v for k, v in self.tile_prefab_map.items()}
        }
        
        with open(registry_path, 'w') as f:
            json.dump(data, f, indent=2)
            
    def register_prefab(self, prefab: PrefabDefinition):
        """Register a new prefab definition"""
        self.prefab_registry[prefab.prefab_id] = prefab
        
        # Map to tile type
        tile_key = (prefab.biome, hash(prefab.tile_type) % 100)
        self.tile_prefab_map[tile_key] = prefab.prefab_id
        
        self.save_registry()
        
    def create_prefab_from_asset(self, asset_path: Path, tile_type: str, 
                                biome: str) -> PrefabDefinition:
        """Create prefab definition from generated asset"""
        # Generate unique ID
        prefab_id = self._generate_prefab_id(asset_path, tile_type, biome)
        
        # Copy asset to Unity project
        unity_asset_path = self._copy_asset_to_unity(asset_path, prefab_id)
        
        # Create prefab definition
        prefab = PrefabDefinition(
            prefab_id=prefab_id,
            prefab_name=f"{biome}_{tile_type}_{prefab_id[:8]}",
            asset_path=str(unity_asset_path),
            tile_type=tile_type,
            biome=biome,
            material_properties={
                'shader': 'Universal Render Pipeline/Lit',
                'main_texture': str(unity_asset_path),
                'tiling': [1, 1],
                'offset': [0, 0]
            }
        )
        
        # Register prefab
        self.register_prefab(prefab)
        
        # Generate Unity prefab file
        self._generate_unity_prefab(prefab)
        
        return prefab
        
    def _generate_prefab_id(self, asset_path: Path, tile_type: str, biome: str) -> str:
        """Generate unique prefab ID"""
        content = f"{asset_path.stem}_{tile_type}_{biome}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]
        
    def _copy_asset_to_unity(self, asset_path: Path, prefab_id: str) -> Path:
        """Copy asset to Unity project structure"""
        # Determine target path based on asset type
        if asset_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
            target_dir = self.textures_path
        else:
            target_dir = self.textures_path  # Default to textures
            
        target_path = target_dir / f"{prefab_id}{asset_path.suffix}"
        
        # Copy file
        shutil.copy2(asset_path, target_path)
        
        # Generate Unity meta file
        self._generate_texture_meta(target_path)
        
        return target_path.relative_to(self.project_path / "Assets")
        
    def _generate_texture_meta(self, texture_path: Path):
        """Generate Unity .meta file for texture"""
        meta_content = f"""fileFormatVersion: 2
guid: {hashlib.md5(str(texture_path).encode(), usedforsecurity=False).hexdigest()}
TextureImporter:
  internalIDToNameTable: []
  externalObjects: {{}}
  serializedVersion: 12
  mipmaps:
    mipMapMode: 0
    enableMipMap: 1
    sRGBTexture: 1
    linearTexture: 0
    fadeOut: 0
    borderMipMap: 0
    mipMapsPreserveCoverage: 0
    alphaTestReferenceValue: 0.5
    mipMapFadeDistanceStart: 1
    mipMapFadeDistanceEnd: 3
  bumpmap:
    convertToNormalMap: 0
    externalNormalMap: 0
    heightScale: 0.25
    normalMapFilter: 0
  isReadable: 0
  streamingMipmaps: 0
  streamingMipmapsPriority: 0
  vTOnly: 0
  ignoreMasterTextureLimit: 0
  grayScaleToAlpha: 0
  generateCubemap: 6
  cubemapConvolution: 0
  seamlessCubemap: 0
  textureFormat: 1
  maxTextureSize: 2048
  textureSettings:
    serializedVersion: 2
    filterMode: 1
    aniso: 1
    mipBias: 0
    wrapU: 0
    wrapV: 0
    wrapW: 0
  nPOTScale: 0
  lightmap: 0
  compressionQuality: 50
  spriteMode: 1
  spriteExtrude: 1
  spriteMeshType: 1
  alignment: 0
  spritePivot: {{x: 0.5, y: 0.5}}
  spritePixelsToUnits: 100
  spriteBorder: {{x: 0, y: 0, z: 0, w: 0}}
  spriteGenerateFallbackPhysicsShape: 1
  alphaUsage: 1
  alphaIsTransparency: 1
  spriteTessellationDetail: -1
  textureType: 8
  textureShape: 1
  singleChannelComponent: 0
  flipbookRows: 1
  flipbookColumns: 1
  maxTextureSizeSet: 0
  compressionQualitySet: 0
  textureFormatSet: 0
  ignorePngGamma: 0
  applyGammaDecoding: 0
  cookieLightType: 0
  platformSettings:
  - serializedVersion: 3
    buildTarget: DefaultTexturePlatform
    maxTextureSize: 2048
    resizeAlgorithm: 0
    textureFormat: -1
    textureCompression: 1
    compressionQuality: 50
    crunchedCompression: 0
    allowsAlphaSplitting: 0
    overridden: 0
    androidETC2FallbackOverride: 0
    forceMaximumCompressionQuality_BC6H_BC7: 0
  spriteSheet:
    serializedVersion: 2
    sprites: []
    outline: []
    physicsShape: []
    bones: []
    spriteID: 5e97eb03825dee720800000000000000
    internalID: 0
    vertices: []
    indices: 
    edges: []
    weights: []
    secondaryTextures: []
    nameFileIdTable: {{}}
  spritePackingTag: 
  pSDRemoveMatte: 0
  pSDShowRemoveMatteOption: 0
  userData: 
  assetBundleName: 
  assetBundleVariant: 
"""
        
        meta_path = texture_path.with_suffix(texture_path.suffix + '.meta')
        with open(meta_path, 'w') as f:
            f.write(meta_content)
            
    def _generate_unity_prefab(self, prefab: PrefabDefinition):
        """Generate Unity prefab file"""
        prefab_content = f"""{{
  "GameObject": {{
    "name": "{prefab.prefab_name}",
    "layer": "{prefab.layer}",
    "tags": {json.dumps(prefab.tags)},
    "transform": {{
      "position": {json.dumps(prefab.position_offset)},
      "rotation": {json.dumps(prefab.rotation_offset)},
      "scale": {json.dumps(prefab.scale)}
    }},
    "components": [
      {{
        "type": "MeshRenderer",
        "material": "{prefab.prefab_id}_material"
      }},
      {{
        "type": "MeshFilter",
        "mesh": "Quad"
      }},
      {{
        "type": "BoxCollider",
        "isTrigger": false,
        "size": [1, 1, 0.1]
      }}
    ]
  }}
}}"""
        
        prefab_path = self.prefabs_path / f"{prefab.prefab_name}.prefab"
        with open(prefab_path, 'w') as f:
            f.write(prefab_content)
            
        # Generate material
        self._generate_material(prefab)
        
    def _generate_material(self, prefab: PrefabDefinition):
        """Generate Unity material file"""
        material_content = f"""{{
  "Material": {{
    "name": "{prefab.prefab_id}_material",
    "shader": "{prefab.material_properties.get('shader', 'Universal Render Pipeline/Lit')}",
    "properties": {{
      "_MainTex": "{prefab.asset_path}",
      "_Color": [1, 1, 1, 1],
      "_Metallic": 0,
      "_Smoothness": 0.5
    }}
  }}
}}"""
        
        material_path = self.materials_path / f"{prefab.prefab_id}_material.mat"
        with open(material_path, 'w') as f:
            f.write(material_content)
            
    def get_prefab_for_tile(self, biome: str, tile_id: int) -> Optional[PrefabDefinition]:
        """Get prefab for a specific tile"""
        tile_key = (biome, tile_id)
        
        if tile_key in self.tile_prefab_map:
            prefab_id = self.tile_prefab_map[tile_key]
            return self.prefab_registry.get(prefab_id)
            
        return None
        
    def generate_tile_placement_data(self, wfc_result: np.ndarray, 
                                   biome: str,
                                   origin: Tuple[float, float, float] = (0, 0, 0),
                                   tile_size: float = 1.0) -> List[Dict[str, Any]]:
        """Generate tile placement data for Unity"""
        placements = []
        
        height, width = wfc_result.shape
        
        for y in range(height):
            for x in range(width):
                tile_id = int(wfc_result[y, x])
                prefab = self.get_prefab_for_tile(biome, tile_id)
                
                if prefab:
                    placement = {
                        'prefab_id': prefab.prefab_id,
                        'prefab_name': prefab.prefab_name,
                        'position': [
                            origin[0] + x * tile_size,
                            origin[1],
                            origin[2] + y * tile_size
                        ],
                        'rotation': list(prefab.rotation_offset),
                        'scale': list(prefab.scale),
                        'tile_coords': [x, y],
                        'tile_id': tile_id
                    }
                    placements.append(placement)
                    
        return placements
        
    def optimize_placements(self, placements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Optimize tile placements for batching"""
        # Group by prefab type for instancing
        grouped = {}
        
        for placement in placements:
            prefab_id = placement['prefab_id']
            if prefab_id not in grouped:
                grouped[prefab_id] = []
            grouped[prefab_id].append(placement)
            
        # Create batched placement data
        optimized = []
        
        for prefab_id, group in grouped.items():
            batch = {
                'prefab_id': prefab_id,
                'instances': group,
                'instance_count': len(group),
                'use_instancing': len(group) > 10  # Use GPU instancing for many instances
            }
            optimized.append(batch)
            
        return optimized


class AssetLoadingPipeline:
    """Pipeline for loading assets from Python to Unity"""
    
    def __init__(self, unity_bridge, prefab_manager: PrefabManager):
        self.unity_bridge = unity_bridge
        self.prefab_manager = prefab_manager
        
        # Asset queue
        self.loading_queue = []
        self.loaded_assets = {}
        
        # Batch settings
        self.batch_size = 10
        self.load_timeout = 5.0
        
    def queue_asset(self, asset_path: Path, asset_type: str, metadata: Dict[str, Any]):
        """Queue asset for loading"""
        asset_info = {
            'path': str(asset_path),
            'type': asset_type,
            'metadata': metadata,
            'queued_time': time.time()
        }
        self.loading_queue.append(asset_info)
        
    def process_queue(self):
        """Process asset loading queue"""
        if not self.loading_queue:
            return
            
        # Take batch
        batch = self.loading_queue[:self.batch_size]
        self.loading_queue = self.loading_queue[self.batch_size:]
        
        # Send batch to Unity
        # UnityBridge.send_message takes a plain dict with a 'type' key
        self.unity_bridge.send_message({
            'type': 'load_assets',
            'data': {
                'assets': batch,
                'batch_id': str(time.time())
            }
        })
        
    def generate_wfc_scene(self, wfc_result: np.ndarray, biome: str) -> Dict[str, Any]:
        """Generate complete scene from WFC result"""
        # Generate placement data
        placements = self.prefab_manager.generate_tile_placement_data(
            wfc_result, biome
        )
        
        # Optimize for batching
        optimized = self.prefab_manager.optimize_placements(placements)
        
        # Create scene data
        scene_data = {
            'scene_name': f"{biome}_generated_{int(time.time())}",
            'biome': biome,
            'grid_size': list(wfc_result.shape),
            'tile_placements': optimized,
            'lighting': self._get_biome_lighting(biome),
            'post_processing': self._get_biome_post_processing(biome)
        }
        
        return scene_data
        
    def _get_biome_lighting(self, biome: str) -> Dict[str, Any]:
        """Get lighting settings for biome"""
        lighting_presets = {
            'forest': {
                'ambient_color': [0.4, 0.5, 0.3, 1.0],
                'directional_light_color': [1.0, 0.95, 0.8, 1.0],
                'directional_light_intensity': 1.2,
                'fog_enabled': True,
                'fog_color': [0.5, 0.6, 0.7, 1.0],
                'fog_density': 0.02
            },
            'desert': {
                'ambient_color': [0.6, 0.5, 0.4, 1.0],
                'directional_light_color': [1.0, 0.9, 0.7, 1.0],
                'directional_light_intensity': 1.5,
                'fog_enabled': False
            },
            'snow': {
                'ambient_color': [0.7, 0.8, 0.9, 1.0],
                'directional_light_color': [0.9, 0.95, 1.0, 1.0],
                'directional_light_intensity': 1.0,
                'fog_enabled': True,
                'fog_color': [0.8, 0.85, 0.9, 1.0],
                'fog_density': 0.05
            }
        }
        
        return lighting_presets.get(biome, lighting_presets['forest'])
        
    def _get_biome_post_processing(self, biome: str) -> Dict[str, Any]:
        """Get post-processing settings for biome"""
        post_processing_presets = {
            'forest': {
                'color_grading': {
                    'temperature': 5,
                    'tint': -5,
                    'saturation': 10
                },
                'bloom': {
                    'enabled': True,
                    'intensity': 0.5
                },
                'vignette': {
                    'enabled': True,
                    'intensity': 0.3
                }
            },
            'desert': {
                'color_grading': {
                    'temperature': 15,
                    'tint': 5,
                    'saturation': -10
                },
                'bloom': {
                    'enabled': True,
                    'intensity': 0.8
                }
            },
            'snow': {
                'color_grading': {
                    'temperature': -10,
                    'tint': -5,
                    'saturation': -20
                },
                'bloom': {
                    'enabled': True,
                    'intensity': 0.6
                }
            }
        }
        
        return post_processing_presets.get(biome, post_processing_presets['forest'])


# Example usage
if __name__ == "__main__":
    import time
    from pathlib import Path
    
    # Create managers
    prefab_manager = PrefabManager(
        project_path=Path("./unity_project"),
        asset_cache_path=Path("./data/prefab_cache")
    )
    
    # Create test prefab
    test_asset = Path("./data/raw/textures/forest/grass_0001.png")
    if test_asset.exists():
        prefab = prefab_manager.create_prefab_from_asset(
            test_asset,
            tile_type="grass",
            biome="forest"
        )
        print(f"Created prefab: {prefab.prefab_name}")
        
    # Generate test WFC result
    test_wfc = np.random.randint(0, 5, size=(10, 10))
    
    # Generate placement data
    placements = prefab_manager.generate_tile_placement_data(
        test_wfc,
        biome="forest"
    )
    
    print(f"Generated {len(placements)} tile placements")