import numpy as np
import wgpu
from .gpu_fabric import get_device, get_bind_group_layout_and_pipeline

INTERPOLATION_SHADER = """
@group(0) @binding(0) var<storage, read> triangle_vertices: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> triangle_values: array<f32>;
@group(0) @binding(2) var<storage, read> triangle_indices: array<i32>;
@group(0) @binding(3) var<storage, read> query_points: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> result: array<f32>;
@group(0) @binding(5) var<uniform> offset: u32;

fn barycentric_coords(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> vec3<f32> {
    let v0 = c - a;
    let v1 = b - a;
    let v2 = p - a;
    let dot00 = dot(v0, v0);
    let dot01 = dot(v0, v1);
    let dot02 = dot(v0, v2);
    let dot11 = dot(v1, v1);
    let dot12 = dot(v1, v2);
    let denom = dot00 * dot11 - dot01 * dot01;
    if (abs(denom) < 1e-10) {
        return vec3<f32>(-1.0, -1.0, -1.0);
    }
    let inv_denom = 1.0 / denom;
    let u = (dot11 * dot02 - dot01 * dot12) * inv_denom;
    let v = (dot00 * dot12 - dot01 * dot02) * inv_denom;
    let w = 1.0 - u - v;
    return vec3<f32>(w, v, u);
}

fn make_nan() -> f32 {
    let zero: f32 = 0.0;
    return zero / zero;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = i32(offset) + i32(global_id.x);
    let triangle_idx = triangle_indices[index];
    if (triangle_idx < 0) {
        result[index] = make_nan();
        return;
    }
    let base_idx = u32(triangle_idx) * 3u;
    let v0 = triangle_vertices[base_idx];
    let v1 = triangle_vertices[base_idx + 1u];
    let v2 = triangle_vertices[base_idx + 2u];
    let query_point = query_points[index];
    let z0 = triangle_values[base_idx];
    let z1 = triangle_values[base_idx + 1u];
    let z2 = triangle_values[base_idx + 2u];
    let coords = barycentric_coords(query_point, v0, v1, v2);
    if (coords.x >= -1e-4 && coords.y >= -1e-4 && coords.z >= -1e-4) {
        result[index] = coords.x * z0 + coords.y * z1 + coords.z * z2;
    } else {
        result[index] = make_nan();
    }
}
"""


def interpolate_on_gpu(triangulation_data, triangle_indices: np.ndarray, query_points: np.ndarray, values: np.ndarray) -> np.ndarray:
    n_points = len(query_points)
    triangle_vertices_flat = triangulation_data.vertices_coords.reshape(-1, 2).astype(np.float32)
    simplices_flat = triangulation_data.simplices.flatten()
    triangle_values_flat = values[simplices_flat].astype(np.float32)
    MAX_DISPATCH_SIZE = 65535
    result_array = np.zeros(n_points, dtype=np.float64)
    from .gpu_fabric import (
        get_or_create_triangulation_buffers, get_or_create_query_points_buffer,
        get_or_create_triangle_indices_buffer, get_or_create_result_buffer,
        get_or_create_staging_buffer, get_or_create_offset_buffer, get_or_create_bind_group
    )
    triangle_vertices_buffer, triangle_values_buffer = get_or_create_triangulation_buffers(triangle_vertices_flat, triangle_values_flat)
    device = get_device()
    triangle_indices_gpu = triangle_indices.astype(np.int32)
    query_points_gpu = query_points.astype(np.float32)
    triangle_indices_buffer = get_or_create_triangle_indices_buffer(triangle_indices_gpu)
    query_points_buffer = get_or_create_query_points_buffer(query_points_gpu)
    result_buffer = get_or_create_result_buffer(n_points * 4)
    staging_buffer = get_or_create_staging_buffer(n_points * 4)
    bind_group_layout, compute_pipeline = get_bind_group_layout_and_pipeline(INTERPOLATION_SHADER)
    offset_buffer = get_or_create_offset_buffer()
    bind_group = get_or_create_bind_group(bind_group_layout, triangle_vertices_buffer, triangle_values_buffer,
                                         triangle_indices_buffer, query_points_buffer, result_buffer, offset_buffer)
    command_encoder = device.create_command_encoder()
    compute_pass = command_encoder.begin_compute_pass()
    compute_pass.set_pipeline(compute_pipeline)
    compute_pass.set_bind_group(0, bind_group)
    if n_points <= MAX_DISPATCH_SIZE:
        device.queue.write_buffer(offset_buffer, 0, np.array([0], dtype=np.uint32))
        n_workgroups = (n_points + 255) // 256
        compute_pass.dispatch_workgroups(n_workgroups, 1, 1)
    else:
        offset_array = np.zeros(1, dtype=np.uint32)
        batches = list(range(0, n_points, MAX_DISPATCH_SIZE))
        for batch_start in batches:
            batch_end = min(batch_start + MAX_DISPATCH_SIZE, n_points)
            batch_size = batch_end - batch_start
            offset_array[0] = batch_start
            device.queue.write_buffer(offset_buffer, 0, offset_array)
            batch_workgroups = (batch_size + 255) // 256
            compute_pass.dispatch_workgroups(batch_workgroups, 1, 1)
    compute_pass.end()
    command_encoder.copy_buffer_to_buffer(source=result_buffer, source_offset=0, destination=staging_buffer, destination_offset=0, size=n_points * 4)
    device.queue.submit([command_encoder.finish()])
    staging_buffer.map_sync(wgpu.MapMode.READ)
    mapped = staging_buffer.read_mapped()
    result_array = np.frombuffer(mapped, dtype=np.float32, count=n_points).astype(np.float64, copy=False)
    staging_buffer.unmap()
    return result_array
