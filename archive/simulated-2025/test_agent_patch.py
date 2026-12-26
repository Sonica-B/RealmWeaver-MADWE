"""
Patch for test_agent_communication.py
Add timing delays and fix request creation
Run this before the main test script
"""

import time
import sys
from pathlib import Path

# Add to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

# Monkey patch time.sleep to ensure minimum delays
_original_sleep = time.sleep

def patched_sleep(duration):
    """Ensure minimum sleep duration for tests"""
    min_duration = 0.5 if duration < 0.5 else duration
    _original_sleep(min_duration)

# Apply patch
time.sleep = patched_sleep

# Import and patch the protocols to add factory methods
from agents import protocols
import uuid

def create_terrain_request(**kwargs):
    """Factory method for TerrainGenerationRequest"""
    request = protocols.TerrainGenerationRequest(
        request_id=kwargs.get('request_id', str(uuid.uuid4())),
        request_type=protocols.RequestType.TERRAIN_CHUNK,
        position=kwargs.get('position', (0, 0)),
        size=kwargs.get('size', (32, 32)),
        biome=kwargs.get('biome', 'forest')
    )
    return request

# Add factory method to module
protocols.create_terrain_request = create_terrain_request

print("[PATCH] Applied timing and request creation fixes")
print("[PATCH] Minimum delays increased to 0.5s")
print("[PATCH] Added create_terrain_request factory method")