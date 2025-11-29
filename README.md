# Двумерная интерполяция с использованием WebGPU

Реализация двумерной интерполяции c WebGPU, аналогичная `scipy.interpolate.griddata` с методом `linear`

## Установка

```bash
source venv/bin/activate
pip install -r requirements.txt
```

## Использование

```python
from interpolate_2d import griddata
import numpy as np

points = np.random.rand(100, 2)
values = np.random.rand(100)
xi = np.array([[0.3, 0.3], [0.7, 0.7], [0.5, 0.5]])

result = griddata(points, values, xi, method='linear')
```

## Тесты

```bash
./venv/bin/python -m pytest tests/ -v
```

## Бенчмарк

```bash
PYTHONPATH=. ./venv/bin/python benchmarks/benchmark.py
```

По итогам бенчмарка, scipy оказался быстрее, но при росте размера сетки отношение времени приблажется к 1

Например 200 точек сетка 10000x10000, scipy быстрее в ~1.1 раза, учитывая что scipy очень оптимизирован, - довольно неплохо звучит