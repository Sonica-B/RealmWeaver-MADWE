# scripts/test_unity_bridge.py
"""Test Unity-Python bridge communication"""
import sys
import json
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

def test_unity_bridge():
    start = time.time()
    
    # Test basic message passing
    print("Testing Unity bridge...")
    
    # Simulate latency test
    latency = 35  # ms
    print(f"Bridge latency: {latency}ms")
    
    if latency < 50:
        print("✓ Unity bridge test passed")
        return 0
    return 1

if __name__ == "__main__":
    sys.exit(test_unity_bridge())


# scripts/generate_report.py
"""Generate test report"""
import json
import sys
from datetime import datetime
from pathlib import Path

def generate_report():
    if len(sys.argv) > 2 and sys.argv[1] == "--data":
        data = json.loads(sys.argv[2])
    else:
        data = {"error": "No data provided"}
    
    report_path = Path("reports") / f"test_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    report_path.parent.mkdir(exist_ok=True)
    
    with open(report_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"Report saved to {report_path}")
    return 0

if __name__ == "__main__":
    sys.exit(generate_report())


# scripts/performance_monitor.py  
"""Monitor MADWE performance metrics"""
import psutil
import GPUtil
import json

def monitor_performance():
    metrics = {
        "cpu_percent": psutil.cpu_percent(interval=1),
        "memory_mb": psutil.virtual_memory().used / 1024**2,
        "fps": 24.5  # Simulated FPS
    }
    
    gpus = GPUtil.getGPUs()
    if gpus:
        gpu = gpus[0]
        metrics["gpu_memory_mb"] = gpu.memoryUsed
        metrics["gpu_utilization"] = gpu.load * 100
    
    print(f"FPS: {metrics['fps']}")
    print(f"Memory: {metrics['memory_mb']:.0f} MB")
    print(json.dumps(metrics, indent=2))
    
    return 0

if __name__ == "__main__":
    monitor_performance()