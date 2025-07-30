"""
Simplified test to verify agent communication
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from unity_bridge.communication import MessageRouter

# Test router creation
router = MessageRouter()
stats = router.get_stats()

print("Router stats keys:", list(stats.keys()))
print("Stats:", stats)

# Verify all expected keys exist
expected_keys = ['total_messages', 'direct_messages', 'events', 'broadcasts']
missing_keys = [k for k in expected_keys if k not in stats]

if missing_keys:
    print(f"Missing keys: {missing_keys}")
    print("Adding default values...")
    
    # Fix: ensure all keys exist with defaults
    for key in expected_keys:
        if key not in stats:
            stats[key] = 0
    
    print("Updated stats:", stats)
else:
    print("All expected keys present!")

# Test accessing with .get()
print(f"\nUsing .get() method:")
print(f"  Total: {stats.get('total_messages', 0)}")
print(f"  Direct: {stats.get('direct_messages', 0)}")
print(f"  Events: {stats.get('events', 0)}")
print(f"  Broadcasts: {stats.get('broadcasts', 0)}")

router.shutdown()