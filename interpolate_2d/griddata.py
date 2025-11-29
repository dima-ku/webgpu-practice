import numpy as np
from typing import Union, Tuple
from .triangulation import build_triangulation, find_triangles_for_points
from .gpu_kernel import interpolate_on_gpu


def griddata(points: np.ndarray, values: np.ndarray, xi: Union[np.ndarray, Tuple[np.ndarray, np.ndarray]], method: str = 'linear', fill_value: float = np.nan) -> np.ndarray:
    if method != 'linear':
        raise ValueError(f"Метод '{method}' не поддерживается. Используйте 'linear'.")
    points = np.asarray(points, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"points должен иметь форму (N, 2), получено {points.shape}")
    if values.ndim != 1:
        raise ValueError(f"values должен быть одномерным массивом, получено {values.shape}")
    if len(points) != len(values):
        raise ValueError(f"Количество точек ({len(points)}) должно совпадать с количеством значений ({len(values)})")
    if len(points) < 3:
        raise ValueError("минимум 3 точки")
    xi_is_tuple = isinstance(xi, tuple)
    if xi_is_tuple:
        if len(xi) != 2:
            raise ValueError("xi как кортеж должен содержать 2 массива (x, y)")
        x_coords, y_coords = xi[0], xi[1]
        x_coords = np.asarray(x_coords, dtype=np.float64)
        y_coords = np.asarray(y_coords, dtype=np.float64)
        if x_coords.ndim == 1 and y_coords.ndim == 1:
            if len(x_coords) != len(y_coords):
                raise ValueError("Одномерные массивы x и y должны иметь одинаковую длину")
            query_points = np.column_stack([x_coords, y_coords])
            output_shape = (len(x_coords),)
        elif x_coords.ndim == 2 and y_coords.ndim == 2:
            if x_coords.shape != y_coords.shape:
                raise ValueError("Двумерные массивы x и y должны иметь одинаковую форму")
            query_points = np.column_stack([x_coords.ravel(), y_coords.ravel()])
            output_shape = x_coords.shape
        else:
            X, Y = np.meshgrid(x_coords, y_coords, indexing='ij')
            query_points = np.column_stack([X.ravel(), Y.ravel()])
            output_shape = X.shape
    else:
        query_points = np.asarray(xi, dtype=np.float64)
        if query_points.ndim != 2 or query_points.shape[1] != 2:
            raise ValueError(f"xi должен иметь форму (M, 2) или быть кортежем (x, y), получено {query_points.shape}")
        output_shape = (len(query_points),)
    delaunay, triang_data = build_triangulation(points)
    triangle_indices = find_triangles_for_points(delaunay, query_points)
    result = interpolate_on_gpu(triang_data, triangle_indices, query_points, values)
    if not np.isnan(fill_value):
        mask = np.isnan(result)
        result[mask] = fill_value
    if xi_is_tuple:
        result = result.reshape(output_shape)
    return result
