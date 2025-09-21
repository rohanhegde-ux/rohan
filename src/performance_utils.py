# src/performance_utils.py
import time
import psutil
import os
from contextlib import contextmanager
from typing import Dict, Any

class PerformanceMonitor:
    """Simple performance monitoring utility."""
    
    def __init__(self):
        self.metrics = {}
        self.start_time = None
        self.start_memory = None
    
    @contextmanager
    def monitor(self, operation_name: str):
        """Context manager to monitor an operation."""
        print(f"⏳ Starting {operation_name}...")
        
        start_time = time.time()
        start_memory = self._get_memory_usage()
        
        try:
            yield self
        finally:
            end_time = time.time()
            end_memory = self._get_memory_usage()
            
            duration = end_time - start_time
            memory_delta = end_memory - start_memory
            
            self.metrics[operation_name] = {
                'duration': duration,
                'memory_delta': memory_delta,
                'start_memory': start_memory,
                'end_memory': end_memory
            }
            
            print(f"✅ {operation_name} completed in {duration:.2f}s")
            print(f"📊 Memory usage: {memory_delta:+.1f}MB (now {end_memory:.1f}MB)")
    
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB."""
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / 1024 / 1024
    
    def print_summary(self):
        """Print performance summary."""
        if not self.metrics:
            print("No performance metrics available.")
            return
        
        print("\n" + "="*50)
        print("📈 PERFORMANCE SUMMARY")
        print("="*50)
        
        total_time = sum(m['duration'] for m in self.metrics.values())
        
        for operation, metrics in self.metrics.items():
            duration = metrics['duration']
            memory_delta = metrics['memory_delta']
            
            print(f"\n🔧 {operation}:")
            print(f"  ⏱️  Duration: {duration:.2f}s ({duration/total_time*100:.1f}% of total)")
            print(f"  🧠 Memory:   {memory_delta:+.1f}MB")
        
        print(f"\n⏱️  Total Time: {total_time:.2f}s")
        print(f"🏁 Peak Memory: {max(m['end_memory'] for m in self.metrics.values()):.1f}MB")

def optimize_ollama_settings():
    """Print recommendations for Ollama optimization."""
    print("\n🚀 OLLAMA OPTIMIZATION TIPS:")
    print("-" * 40)
    print("1. Use smaller models for faster inference:")
    print("   • llama3.2:1b (fastest, good quality)")
    print("   • llama3.2:3b (balanced)")
    print("   • qwen2.5:0.5b (very fast, basic quality)")
    
    print("\n2. Optimize Ollama settings:")
    print("   • Set OLLAMA_NUM_PARALLEL=2-4")
    print("   • Set OLLAMA_MAX_LOADED_MODELS=2")
    print("   • Ensure adequate GPU memory if using GPU")
    
    print("\n3. System optimizations:")
    print("   • Close unnecessary applications")
    print("   • Ensure sufficient RAM (8GB+ recommended)")
    print("   • Use SSD storage for better I/O performance")

def estimate_processing_time(text_length: int, model_size: str = "1b") -> Dict[str, float]:
    """Estimate processing time based on text length and model size."""
    
    # Rough estimates based on typical performance (words per minute)
    model_speeds = {
        "0.5b": 2000,  # words per minute
        "1b": 1500,
        "3b": 800,
        "7b": 400,
        "13b": 200
    }
    
    # Estimate words (rough: 1 word = 5 characters)
    estimated_words = text_length / 5
    
    speed = model_speeds.get(model_size, 1000)
    
    # Time for each summary type (including processing overhead)
    base_time = (estimated_words / speed) * 60  # Convert to seconds
    
    estimates = {
        "short_summary": base_time * 0.3,
        "medium_summary": base_time * 0.6,
        "long_summary": base_time * 1.0,
        "total_time": base_time * 2.0  # Including parallel processing benefits
    }
    
    return estimates

if __name__ == "__main__":
    # Demo usage
    monitor = PerformanceMonitor()
    
    with monitor.monitor("Demo Operation"):
        time.sleep(1)  # Simulate work
    
    monitor.print_summary()
    optimize_ollama_settings()
    
    # Test estimation
    print("\n" + "="*50)
    print("⏱️  TIME ESTIMATION EXAMPLE")
    print("="*50)
    
    test_length = 50000  # 50k characters
    estimates = estimate_processing_time(test_length, "1b")
    
    print(f"For a document with {test_length:,} characters:")
    for operation, time_est in estimates.items():
        print(f"  {operation.replace('_', ' ').title()}: ~{time_est:.1f} seconds")