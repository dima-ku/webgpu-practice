import numpy as np
import pytest
from scipy.interpolate import griddata as scipy_griddata
from scipy.spatial._qhull import QhullError
from interpolate_2d import griddata


class TestBasicFunctionality:
    def test_simple_interpolation(self):
        points = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]], dtype=np.float64)
        values = np.array([0.0, 1.0, 2.0, 3.0, 1.5], dtype=np.float64)
        xi = np.array([[0.3, 0.3], [0.7, 0.7], [0.5, 0.5]], dtype=np.float64)
        result = griddata(points, values, xi)
        result_scipy = scipy_griddata(points, values, xi, method='linear')
        np.testing.assert_allclose(result, result_scipy, rtol=1e-5)
    
    def test_array_format(self):
        points = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float64)
        values = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
        xi = np.array([[0.2, 0.3], [0.7, 0.8], [0.5, 0.5]], dtype=np.float64)
        result = griddata(points, values, xi)
        result_scipy = scipy_griddata(points, values, xi, method='linear')
        np.testing.assert_allclose(result, result_scipy, rtol=1e-5)
        assert result.shape == (3,)
    
    def test_tuple_format_1d(self):
        points = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float64)
        values = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
        xi = (np.linspace(0, 1, 5), np.linspace(0, 1, 5))
        result = griddata(points, values, xi)
        result_scipy = scipy_griddata(points, values, xi, method='linear')
        np.testing.assert_allclose(result, result_scipy, rtol=1e-5)
        assert result.shape == (5,)
    
    def test_tuple_format_2d(self):
        points = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float64)
        values = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
        xi_mgrid = np.mgrid[0:1:5j, 0:1:5j]
        xi = (xi_mgrid[0], xi_mgrid[1])
        result = griddata(points, values, xi)
        result_scipy = scipy_griddata(points, values, xi, method='linear')
        np.testing.assert_allclose(result, result_scipy, rtol=1e-5)
        assert result.shape == (5, 5)


class TestPointsOutsideTriangulation:
    def test_points_outside(self):
        points = np.array([[0, 0], [1, 0], [0.5, 0.866]], dtype=np.float64)
        values = np.array([0.0, 1.0, 2.0], dtype=np.float64)
        xi = np.array([[0.5, 0.3], [1.5, 0.5], [-0.5, 0.5], [0.5, 1.5]], dtype=np.float64)
        result = griddata(points, values, xi)
        result_scipy = scipy_griddata(points, values, xi, method='linear')
        assert np.array_equal(np.isnan(result), np.isnan(result_scipy))
        if np.any(mask := ~np.isnan(result)):
            np.testing.assert_allclose(result[mask], result_scipy[mask], rtol=1e-5)
    
    def test_fill_value(self):
        points = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float64)
        values = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
        xi = np.array([[0.5, 0.5], [1.5, 0.5]], dtype=np.float64)
        result = griddata(points, values, xi, fill_value=-999.0)
        assert not np.isnan(result[0])
        assert result[1] == -999.0


class TestKnownFunctions:
    @staticmethod
    def base_test(test_func):
        np.random.seed(42)
        points = np.random.rand(20, 2)
        values = test_func(points[:, 0], points[:, 1])
        xi = np.mgrid[0:1:10j, 0:1:10j]
        xi_points = np.column_stack([xi[0].ravel(), xi[1].ravel()])
        result = griddata(points, values, xi_points)
        result_scipy = scipy_griddata(points, values, xi_points, method='linear')
        if np.any(mask := ~np.isnan(result)):
            error = np.abs(result[mask] - result_scipy[mask])
            assert np.max(error) < 1e-5, f"Максимальная ошибка: {np.max(error)}"

    def test_linear_function(self):
        def test_func(x, y):
            return x + y
        self.base_test(test_func)
    
    def test_quadratic_function(self):
        def test_func(x, y):
            return x**2 + y**2
        self.base_test(test_func)

    def test_sinusoid_function(self):
        def test_func(x, y):
            return np.sin(x + y)
        self.base_test(test_func)

class TestEdgeCases:
    def test_minimum_points(self):
        points = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float64)
        values = np.array([0.0, 1.0, 2.0], dtype=np.float64)
        xi = np.array([[0.3, 0.3]], dtype=np.float64)
        result = griddata(points, values, xi)
        result_scipy = scipy_griddata(points, values, xi, method='linear')
        np.testing.assert_allclose(result, result_scipy, rtol=1e-5)
    
    def test_insufficient_points(self):
        points = np.array([[0, 0], [1, 0]], dtype=np.float64)
        values = np.array([0.0, 1.0], dtype=np.float64)
        xi = np.array([[0.5, 0.0]], dtype=np.float64)
        with pytest.raises(ValueError, match="минимум 3 точки"):
            griddata(points, values, xi)
    
    def test_collinear_points(self):
        points = np.array([[0, 0], [1, 0], [2, 0]], dtype=np.float64)
        values = np.array([0.0, 1.0, 2.0], dtype=np.float64)
        xi = np.array([[0.5, 0.0]], dtype=np.float64)
        with pytest.raises(QhullError):
            griddata(points, values, xi)
    
    def test_duplicate_points(self):
        points = np.array([[0, 0], [1, 0], [0, 1], [0, 0]], dtype=np.float64)
        values = np.array([0.0, 1.0, 2.0, 0.0], dtype=np.float64)
        xi = np.array([[0.3, 0.3]], dtype=np.float64)
        result = griddata(points, values, xi)
        assert not np.isnan(result[0])
    
    def test_wrong_method(self):
        points = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float64)
        values = np.array([0.0, 1.0, 2.0], dtype=np.float64)
        xi = np.array([[0.3, 0.3]], dtype=np.float64)
        with pytest.raises(ValueError, match="Метод"):
            griddata(points, values, xi, method='cubic')
    
    def test_shape_validation(self):
        with pytest.raises(ValueError, match="points должен иметь форму"):
            griddata(np.array([[0, 0, 0]]), np.array([0.0]), np.array([[0.5, 0.5]]))
        with pytest.raises(ValueError, match="values должен быть одномерным"):
            griddata(np.array([[0, 0], [1, 0], [0, 1]]), np.array([[0.0], [1.0], [2.0]]), np.array([[0.5, 0.5]]))
        with pytest.raises(ValueError, match="xi должен иметь форму"):
            griddata(np.array([[0, 0], [1, 0], [0, 1]]), np.array([0.0, 1.0, 2.0]), np.array([0.5, 0.5]))
    
    def test_length_mismatch(self):
        points = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float64)
        values = np.array([0.0, 1.0], dtype=np.float64)
        xi = np.array([[0.5, 0.5]], dtype=np.float64)
        with pytest.raises(ValueError, match="Количество точек"):
            griddata(points, values, xi)


class TestLargeDatasets:
    def test_large_point_set(self):
        np.random.seed(42)
        points = np.random.rand(100, 2)
        values = np.random.rand(100)
        xi = np.mgrid[0:1:20j, 0:1:20j]
        xi_points = np.column_stack([xi[0].ravel(), xi[1].ravel()])
        result = griddata(points, values, xi_points)
        result_scipy = scipy_griddata(points, values, xi_points, method='linear')
        if np.any(mask := ~np.isnan(result)):
            np.testing.assert_allclose(result[mask], result_scipy[mask], rtol=1e-5)
    
    def test_large_query_set(self):
        points = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]], dtype=np.float64)
        values = np.array([0.0, 1.0, 2.0, 3.0, 1.5], dtype=np.float64)
        xi = np.mgrid[0:1:50j, 0:1:50j]
        xi_points = np.column_stack([xi[0].ravel(), xi[1].ravel()])
        result = griddata(points, values, xi_points)
        result_scipy = scipy_griddata(points, values, xi_points, method='linear')
        if np.any(mask := ~np.isnan(result)):
            np.testing.assert_allclose(result[mask], result_scipy[mask], rtol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
