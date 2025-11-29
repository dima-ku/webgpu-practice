import numpy as np
import time
from scipy.interpolate import griddata as scipy_griddata
from interpolate_2d import griddata


def benchmark_interpolation(points, values, xi, n_runs=5):
    scipy_times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        scipy_griddata(points, values, xi, method='linear')
        end = time.perf_counter()
        scipy_times.append(end - start)
    gpu_times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        griddata(points, values, xi)
        end = time.perf_counter()
        gpu_times.append(end - start)
    scipy_time = np.mean(scipy_times)
    gpu_time = np.mean(gpu_times)
    return scipy_time, gpu_time


def run_benchmarks():
    print("=" * 80)
    print("Бенчмарк: scipy.interpolate.griddata vs WebGPU реализация")
    configs = [
        (10, 20),
        (50, 50),
        (100, 100),
        (200, 150),
        (500, 200),
        (100, 500),
        (200, 800),
        (500, 1000),
        (50, 1500),
        (100, 2000),
        (100, 5000),
        (200, 10000),
    ]
    np.random.seed(42)
    for n_points, grid_size in configs:
        print(f"\n{n_points} точек, сетка {grid_size}x{grid_size}")
        print("-" * 80)
        points = np.random.rand(n_points, 2)
        values = np.random.rand(n_points)
        xi = np.mgrid[0:1:grid_size*1j, 0:1:grid_size*1j]
        xi_points = np.column_stack([xi[0].ravel(), xi[1].ravel()])
        try:
            scipy_time, gpu_time = benchmark_interpolation(points, values, xi_points, n_runs=5)
            speedup = scipy_time / gpu_time if gpu_time > 0 else 0
            print(f"  Scipy время: {scipy_time*1000:.2f} ms")
            print(f"  GPU время:   {gpu_time*1000:.2f} ms")
            print(f"  Ускорение:   {speedup:.2f}x")
            if speedup >= 1:
                print(f"  WebGPU быстрее в {speedup:.2f} раз")
            else:
                print(f"  Scipy быстрее в {1/speedup:.2f} раз")
        except Exception as e:
            print(f"  Ошибка: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    run_benchmarks()
    
