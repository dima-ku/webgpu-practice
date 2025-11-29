import numpy as np
from scipy.spatial import Delaunay
from scipy.spatial._qhull import QhullError
from typing import Tuple


class TriangulationData:
    def __init__(self, points: np.ndarray, simplices: np.ndarray, vertices_coords: np.ndarray):
        self.points = points
        self.simplices = simplices
        self.vertices_coords = vertices_coords
        self.n_triangles = len(simplices)
        self.n_points = len(points)


def build_triangulation(points: np.ndarray) -> Tuple[Delaunay, TriangulationData]:
    if len(points) < 3:
        raise ValueError("минимум 3 точки")
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"points должен иметь форму (N, 2), получено {points.shape}")
    delaunay = Delaunay(points)
    simplices = delaunay.simplices
    n_triangles = len(simplices)
    vertices_coords = np.zeros((n_triangles, 3, 2), dtype=np.float64)
    for i, simplex in enumerate(simplices):
        vertices_coords[i] = points[simplex]
    triangulation_data = TriangulationData(points=points, simplices=simplices, vertices_coords=vertices_coords)
    return delaunay, triangulation_data


def find_triangles_for_points(delaunay: Delaunay, query_points: np.ndarray) -> np.ndarray:
    query_points = np.asarray(query_points, dtype=np.float64)
    if query_points.ndim != 2 or query_points.shape[1] != 2:
        raise ValueError(f"query_points должен иметь форму (K, 2), получено {query_points.shape}")
    return delaunay.find_simplex(query_points)
