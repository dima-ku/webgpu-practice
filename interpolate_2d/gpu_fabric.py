import wgpu
import numpy as np
from typing import Tuple, Optional, Dict

_device = None
_shader_module = None
_bind_group_layout = None
_compute_pipeline = None
_staging_buffer = None
_staging_buffer_size = 0
_offset_buffer = None
_triangulation_buffers: Optional[Tuple[wgpu.GPUBuffer, wgpu.GPUBuffer]] = None
_triangulation_data_hash: Optional[Tuple] = None
_query_points_buffer_cache: Dict[int, wgpu.GPUBuffer] = {}
_triangle_indices_buffer_cache: Dict[int, wgpu.GPUBuffer] = {}
_result_buffer_cache: Dict[int, wgpu.GPUBuffer] = {}


def get_device():
    global _device
    if _device is None:
        _device = wgpu.utils.get_default_device()
    return _device


def get_bind_group_layout_and_pipeline(shader_code: str) -> Tuple:
    global _shader_module, _bind_group_layout, _compute_pipeline
    if _compute_pipeline is None:
        device = get_device()
        _shader_module = device.create_shader_module(code=shader_code)
        _bind_group_layout = device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage}},
            {"binding": 1, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage}},
            {"binding": 2, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage}},
            {"binding": 3, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage}},
            {"binding": 4, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.storage}},
            {"binding": 5, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.uniform}},
        ])
        pipeline_layout = device.create_pipeline_layout(bind_group_layouts=[_bind_group_layout])
        _compute_pipeline = device.create_compute_pipeline(layout=pipeline_layout, compute={"module": _shader_module, "entry_point": "main"})
    return _bind_group_layout, _compute_pipeline


def get_or_create_staging_buffer(size: int):
    global _staging_buffer, _staging_buffer_size
    if _staging_buffer is None or _staging_buffer_size < size or _staging_buffer_size >= size * 2:
        device = get_device()
        if _staging_buffer is not None:
            try:
                _staging_buffer.destroy()
            except:
                pass
        _staging_buffer = device.create_buffer(size=size, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)
        _staging_buffer_size = size
    return _staging_buffer


def get_or_create_offset_buffer():
    global _offset_buffer
    if _offset_buffer is None:
        _offset_buffer = get_device().create_buffer(size=4, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
    return _offset_buffer


def get_or_create_triangulation_buffers(triangle_vertices_flat: np.ndarray, triangle_values_flat: np.ndarray) -> Tuple[wgpu.GPUBuffer, wgpu.GPUBuffer]:
    global _triangulation_buffers, _triangulation_data_hash
    data_hash = (triangle_vertices_flat.shape[0], triangle_values_flat.shape[0], float(np.sum(triangle_vertices_flat)), float(np.sum(triangle_values_flat)))
    if _triangulation_buffers is not None and _triangulation_data_hash == data_hash:
        return _triangulation_buffers
    device = get_device()
    if _triangulation_buffers is not None:
        try:
            _triangulation_buffers[0].destroy()
            _triangulation_buffers[1].destroy()
        except:
            pass
    vertices_buffer = device.create_buffer_with_data(data=triangle_vertices_flat, usage=wgpu.BufferUsage.STORAGE)
    values_buffer = device.create_buffer_with_data(data=triangle_values_flat, usage=wgpu.BufferUsage.STORAGE)
    _triangulation_buffers = (vertices_buffer, values_buffer)
    _triangulation_data_hash = data_hash
    return _triangulation_buffers


def _get_or_create_buffer(data: np.ndarray, cache: Dict[int, wgpu.GPUBuffer], usage_flags) -> wgpu.GPUBuffer:
    size = data.nbytes
    if size not in cache:
        cache[size] = get_device().create_buffer(size=size, usage=usage_flags)
    get_device().queue.write_buffer(cache[size], 0, data)
    return cache[size]


def get_or_create_query_points_buffer(data: np.ndarray) -> wgpu.GPUBuffer:
    return _get_or_create_buffer(data, _query_points_buffer_cache, wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST)


def get_or_create_triangle_indices_buffer(data: np.ndarray) -> wgpu.GPUBuffer:
    return _get_or_create_buffer(data, _triangle_indices_buffer_cache, wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST)


def get_or_create_result_buffer(size: int) -> wgpu.GPUBuffer:
    global _result_buffer_cache
    if size not in _result_buffer_cache:
        _result_buffer_cache[size] = get_device().create_buffer(size=size, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
    return _result_buffer_cache[size]


def get_or_create_bind_group(bind_group_layout: wgpu.BindGroupLayout, triangle_vertices_buffer: wgpu.GPUBuffer,
                              triangle_values_buffer: wgpu.GPUBuffer, triangle_indices_buffer: wgpu.GPUBuffer,
                              query_points_buffer: wgpu.GPUBuffer, result_buffer: wgpu.GPUBuffer, offset_buffer: wgpu.GPUBuffer) -> wgpu.BindGroup:
    return get_device().create_bind_group(
        layout=bind_group_layout,
        entries=[
            {"binding": 0, "resource": {"buffer": triangle_vertices_buffer}},
            {"binding": 1, "resource": {"buffer": triangle_values_buffer}},
            {"binding": 2, "resource": {"buffer": triangle_indices_buffer}},
            {"binding": 3, "resource": {"buffer": query_points_buffer}},
            {"binding": 4, "resource": {"buffer": result_buffer}},
            {"binding": 5, "resource": {"buffer": offset_buffer}},
        ]
    )


def clear_buffer_cache():
    global _query_points_buffer_cache, _triangle_indices_buffer_cache, _result_buffer_cache
    for cache in [_query_points_buffer_cache, _triangle_indices_buffer_cache, _result_buffer_cache]:
        for buffer in cache.values():
            try:
                buffer.destroy()
            except:
                pass
        cache.clear()
