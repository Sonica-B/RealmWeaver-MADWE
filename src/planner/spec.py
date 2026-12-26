"""The constraint spec the planner LLM must produce.

Every field is either enforced by construction or measured by the checker in
planner/world.py, so "did the level do what the request asked" has an answer.
"""
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

Biome = Literal["forest", "desert", "cyberpunk"]
BIOMES = ("forest", "desert", "cyberpunk")
REGION_TILES = 128  # one region is 128x128 tiles, 4x4 chunks of 32x32


class LevelSpec(BaseModel):
    """A level the generator can build and the checker can verify"""
    model_config = ConfigDict(extra="forbid")

    width_regions: int = Field(ge=1, le=4, description=f"World width in regions of {REGION_TILES} tiles, 1 to 4")
    height_regions: int = Field(ge=1, le=4, description=f"World height in regions of {REGION_TILES} tiles, 1 to 4")
    biomes: List[Biome] = Field(min_length=1, max_length=3, description="Biomes allowed in the world")
    dominant_biome: Optional[Biome] = Field(
        description="Biome that must cover at least half of the regions, or null for no preference")
    lakes: Literal["none", "few", "many"] = Field(
        description="Lakes in forest areas: none, few (water on up to 15% of forest tiles) or many (water on 35% or more)")
    paths: bool = Field(description="Whether forest areas contain paths")

    @model_validator(mode="after")
    def _consistent(self) -> "LevelSpec":
        if len(set(self.biomes)) != len(self.biomes):
            raise ValueError("biomes must not repeat")
        if self.dominant_biome is not None and self.dominant_biome not in self.biomes:
            raise ValueError("dominant_biome must be one of biomes")
        if "forest" not in self.biomes and (self.lakes != "none" or self.paths):
            raise ValueError("lakes and paths exist only in forest: use lakes 'none' and paths false without forest")
        return self


def llm_json_schema() -> Dict[str, Any]:
    """JSON Schema for strict structured output: every property required, no extras"""
    schema = LevelSpec.model_json_schema()
    schema["required"] = list(schema["properties"])
    schema["additionalProperties"] = False
    for prop in schema["properties"].values():
        prop.pop("default", None)
    return schema
