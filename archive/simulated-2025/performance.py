"""
Real-time Performance Monitoring for MADWE
Collects and visualizes evaluation metrics
"""

import time
import psutil
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Tuple
import json
from datetime import datetime
import threading

@dataclass
class PerformanceMetrics:
    timestamp: float
    fps: float
    frame_time_ms: float
    cpu_usage: float
    memory_usage_mb: float
    gpu_memory_mb: float
    agent_messages_per_sec: float
    wfc_generation_ms: float
    nwsg_query_ms: float
    hcs_score: float
    idi_score: float
    coherence_score: float


class MADWEPerformanceMonitor:
    """Monitors MADWE system performance in real-time"""
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.metrics_history = deque(maxlen=window_size)
        
        # Performance targets
        self.targets = {
            'fps': 30,
            'frame_time_ms': 33.3,
            'memory_usage_mb': 8192,
            'agent_messages_per_sec': 200,
            'wfc_generation_ms': 100,
            'nwsg_query_ms': 1.0
        }
        
        # Quality baselines
        self.quality_baselines = {
            'hcs_score': 0.7,
            'idi_score': 0.5,
            'coherence_score': 0.8
        }
        
        # Initialize plot
        self.fig, self.axes = plt.subplots(3, 2, figsize=(12, 10))
        self.fig.suptitle('MADWE Performance Monitor')
        
        self.running = False
        self.lock = threading.Lock()
        
    def record_metrics(self, metrics: PerformanceMetrics):
        """Record new performance metrics"""
        with self.lock:
            self.metrics_history.append(metrics)
    
    def calculate_averages(self) -> Dict[str, float]:
        """Calculate average metrics over window"""
        if not self.metrics_history:
            return {}
            
        metrics_list = list(self.metrics_history)
        return {
            'avg_fps': np.mean([m.fps for m in metrics_list]),
            'avg_frame_time': np.mean([m.frame_time_ms for m in metrics_list]),
            'avg_cpu': np.mean([m.cpu_usage for m in metrics_list]),
            'avg_memory': np.mean([m.memory_usage_mb for m in metrics_list]),
            'avg_messages': np.mean([m.agent_messages_per_sec for m in metrics_list]),
            'avg_wfc_time': np.mean([m.wfc_generation_ms for m in metrics_list]),
            'avg_hcs': np.mean([m.hcs_score for m in metrics_list]),
            'avg_idi': np.mean([m.idi_score for m in metrics_list])
        }
    
    def evaluate_performance(self) -> Dict[str, str]:
        """Evaluate current performance against targets"""
        averages = self.calculate_averages()
        if not averages:
            return {}
            
        results = {}
        
        # FPS evaluation
        fps_ratio = averages['avg_fps'] / self.targets['fps']
        if fps_ratio >= 1.0:
            results['fps'] = "✅ Pass"
        elif fps_ratio >= 0.8:
            results['fps'] = "🟡 Warning"
        else:
            results['fps'] = "❌ Fail"
            
        # Memory evaluation
        if averages['avg_memory'] <= self.targets['memory_usage_mb']:
            results['memory'] = "✅ Pass"
        else:
            results['memory'] = "❌ Exceeds limit"
            
        # Message throughput
        if averages['avg_messages'] >= self.targets['agent_messages_per_sec']:
            results['messages'] = "✅ Pass"
        else:
            results['messages'] = "🟡 Below target"
            
        # Quality metrics
        if averages['avg_hcs'] >= self.quality_baselines['hcs_score']:
            results['hcs'] = "✅ Good"
        else:
            results['hcs'] = "🟡 Needs improvement"
            
        return results
    
    def plot_metrics(self):
        """Update performance plots"""
        if len(self.metrics_history) < 2:
            return
            
        metrics_list = list(self.metrics_history)
        timestamps = [m.timestamp for m in metrics_list]
        
        # Normalize timestamps
        start_time = timestamps[0]
        timestamps = [(t - start_time) for t in timestamps]
        
        # Clear axes
        for ax_row in self.axes:
            for ax in ax_row:
                ax.clear()
        
        # Plot 1: FPS
        ax = self.axes[0, 0]
        fps_values = [m.fps for m in metrics_list]
        ax.plot(timestamps, fps_values, 'b-', label='FPS')
        ax.axhline(y=self.targets['fps'], color='g', linestyle='--', label='Target')
        ax.set_title('Frames Per Second')
        ax.set_ylabel('FPS')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Frame Time
        ax = self.axes[0, 1]
        frame_times = [m.frame_time_ms for m in metrics_list]
        ax.plot(timestamps, frame_times, 'r-', label='Frame Time')
        ax.axhline(y=self.targets['frame_time_ms'], color='g', linestyle='--', label='Target')
        ax.set_title('Frame Time')
        ax.set_ylabel('ms')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 3: CPU & Memory
        ax = self.axes[1, 0]
        cpu_values = [m.cpu_usage for m in metrics_list]
        ax.plot(timestamps, cpu_values, 'orange', label='CPU %')
        ax.set_title('CPU Usage')
        ax.set_ylabel('Percentage')
        ax.set_ylim(0, 100)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Memory Usage
        ax = self.axes[1, 1]
        memory_values = [m.memory_usage_mb for m in metrics_list]
        ax.plot(timestamps, memory_values, 'purple', label='Memory')
        ax.axhline(y=self.targets['memory_usage_mb'], color='r', linestyle='--', label='Limit')
        ax.set_title('Memory Usage')
        ax.set_ylabel('MB')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 5: Agent Messages
        ax = self.axes[2, 0]
        message_rates = [m.agent_messages_per_sec for m in metrics_list]
        ax.plot(timestamps, message_rates, 'green', label='Messages/sec')
        ax.axhline(y=self.targets['agent_messages_per_sec'], color='g', linestyle='--', label='Target')
        ax.set_title('Agent Communication')
        ax.set_ylabel('Messages/sec')
        ax.set_xlabel('Time (s)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 6: Quality Metrics
        ax = self.axes[2, 1]
        hcs_values = [m.hcs_score for m in metrics_list]
        idi_values = [m.idi_score for m in metrics_list]
        coherence_values = [m.coherence_score for m in metrics_list]
        
        ax.plot(timestamps, hcs_values, 'b-', label='HCS', alpha=0.7)
        ax.plot(timestamps, idi_values, 'g-', label='IDI', alpha=0.7)
        ax.plot(timestamps, coherence_values, 'r-', label='Coherence', alpha=0.7)
        ax.set_title('Quality Metrics')
        ax.set_ylabel('Score')
        ax.set_xlabel('Time (s)')
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.pause(0.1)
    
    def generate_report(self) -> str:
        """Generate performance report"""
        averages = self.calculate_averages()
        evaluation = self.evaluate_performance()
        
        report = f"""
MADWE Performance Report - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*60}

PERFORMANCE METRICS:
- Average FPS: {averages.get('avg_fps', 0):.1f} {evaluation.get('fps', '')}
- Frame Time: {averages.get('avg_frame_time', 0):.1f}ms
- CPU Usage: {averages.get('avg_cpu', 0):.1f}%
- Memory: {averages.get('avg_memory', 0):.0f}MB {evaluation.get('memory', '')}
- Agent Messages: {averages.get('avg_messages', 0):.0f}/sec {evaluation.get('messages', '')}
- WFC Generation: {averages.get('avg_wfc_time', 0):.1f}ms

QUALITY METRICS:
- HCS Score: {averages.get('avg_hcs', 0):.2f} {evaluation.get('hcs', '')}
- IDI Score: {averages.get('avg_idi', 0):.2f}
- Coherence: {averages.get('avg_coherence', 0):.2f}

PERFORMANCE vs TARGET:
- FPS: {averages.get('avg_fps', 0):.1f} / {self.targets['fps']} ({averages.get('avg_fps', 0)/self.targets['fps']*100:.0f}%)
- Messages: {averages.get('avg_messages', 0):.0f} / {self.targets['agent_messages_per_sec']} ({averages.get('avg_messages', 0)/self.targets['agent_messages_per_sec']*100:.0f}%)
"""
        return report
    
    def save_metrics(self, filename: str = "performance_log.json"):
        """Save metrics history to file"""
        data = []
        for metric in self.metrics_history:
            data.append({
                'timestamp': metric.timestamp,
                'fps': metric.fps,
                'frame_time_ms': metric.frame_time_ms,
                'cpu_usage': metric.cpu_usage,
                'memory_usage_mb': metric.memory_usage_mb,
                'agent_messages_per_sec': metric.agent_messages_per_sec,
                'hcs_score': metric.hcs_score,
                'idi_score': metric.idi_score,
                'coherence_score': metric.coherence_score
            })
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)


# Example usage for testing
def simulate_metrics():
    """Simulate performance metrics for testing"""
    monitor = MADWEPerformanceMonitor()
    
    plt.ion()
    
    # Simulate 60 seconds of performance data
    start_time = time.time()
    
    for i in range(120):  # 2 data points per second
        current_time = time.time()
        
        # Simulate performance with some variation
        metrics = PerformanceMetrics(
            timestamp=current_time,
            fps=23 + np.random.normal(0, 2),  # Current: 23 FPS
            frame_time_ms=43.5 + np.random.normal(0, 3),
            cpu_usage=45 + np.random.normal(0, 5),
            memory_usage_mb=6200 + np.random.normal(0, 100),
            gpu_memory_mb=6200,
            agent_messages_per_sec=230 + np.random.normal(0, 20),
            wfc_generation_ms=95 + np.random.normal(0, 10),
            nwsg_query_ms=0.8 + np.random.normal(0, 0.1),
            hcs_score=0.72 + np.random.normal(0, 0.05),
            idi_score=0.45 + np.random.normal(0, 0.05),
            coherence_score=0.81 + np.random.normal(0, 0.03)
        )
        
        monitor.record_metrics(metrics)
        
        if i % 10 == 0:  # Update plot every 5 seconds
            monitor.plot_metrics()
            
        if i % 20 == 0:  # Print report every 10 seconds
            print(monitor.generate_report())
        
        time.sleep(0.5)
    
    # Save final metrics
    monitor.save_metrics()
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    simulate_metrics()