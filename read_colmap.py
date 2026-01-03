'''
COLMAP 데이터 파싱 및 로드 클래스
'''
import pycolmap
import numpy as np
import open3d as o3d
from gaussian import GaussianModel


def load_from_colmap(colmap_model_path="../new_datasets/Garden"):
    # Reconstruction 모델 로드
    # reconstruction : num_rigs=1, num_cameras=1, num_frames=185, num_reg_frames=185, num_images=185, num_points3D=145992
    reconstruction = pycolmap.Reconstruction(colmap_model_path)

    xyz, color = extract_xyz_color(reconstruction)
    xyz = normalize_points(xyz)

    gaussian = GaussianModel()
    gaussian.init_from_points(xyz, color)
    return gaussian

# 3D 포인트 데이터 접근
# XYZ 좌표 및 RGB 색상 추출
# Point3D : xyz, color, error, track
# track_len : SfM 과정에서 해당 점이 관측된 횟수
def extract_xyz_color(reconstruction):
    xyz = np.array([p.xyz for _, p in reconstruction.points3D.items()])
    color = np.array([p.color for _, p in reconstruction.points3D.items()])
    return (xyz, color)

# 좌표계 정규화 및 중심화
def normalize_points(xyz):
    m = np.mean(xyz, axis = 0)
    xyz_center = xyz - m
    s = np.max(np.linalg.norm(xyz_center, axis = 1))
    xyz_normalized = xyz_center / s
    return xyz_normalized

'''
활동 별 시각화
'''

def visualize_gaussians(gaussian_model):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(gaussian_model.xyz)
    sh0 = gaussian_model.color.reshape(-1, 3)
    C0 = 0.28209
    rgb_vis = (sh0 * C0) + 0.5
    rgb_vis = np.clip(rgb_vis, 0, 1)
    pcd.colors = o3d.utility.Vector3dVector(rgb_vis)
    o3d.io.write_point_cloud("init.ply", pcd)

def visualize_ellipsoid(gaussian_model, num_samples=500):
    total_points = len(gaussian_model.xyz)
    num_samples = min(total_points, num_samples)
    indices = np.random.choice(total_points, num_samples, replace=False)
    
    all_rots = gaussian_model.quat2rot()
    combined_mesh = o3d.geometry.TriangleMesh()
    base_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=10)

    for i in indices:
        pos = gaussian_model.xyz[i]
        scale = gaussian_model.scale[i]
        rot = all_rots[i]
        
        # 1. SH 계수를 RGB로 변환
        sh0 = gaussian_model.color[i]
        C0 = 0.28209
        rgb = np.clip((sh0 * C0) + 0.5, 0, 1)

        # 2. 변환 행렬(4x4) 구성
        # Scaling -> Rotation -> Translation
        T = np.eye(4)
        # S (Scale)를 적용한 뒤 R (Rotation) 적용
        T[:3, :3] = rot @ np.diag(scale) 
        T[:3, 3] = pos
        
        # 3. 구체 메쉬 복사 및 변환 적용
        ellipsoid = o3d.geometry.TriangleMesh(base_sphere)
        ellipsoid.transform(T)
        ellipsoid.paint_uniform_color(rgb)
        
        # 4. 전체 메쉬에 추가
        combined_mesh += ellipsoid

    # 5. 파일 저장
    o3d.io.write_triangle_mesh("ellipsoid.ply", combined_mesh)

def visualize_projection(gaussian_model, camera, renderer):
    """
    3D 가우시안을 2D로 투영하여 시각화
    
    투영된 2D 가우시안들을 타원 메쉬로 표현하여 PLY 파일로 저장
    Z=0 평면에 2D 타원들을 배치하고, depth 값을 색상 intensity로 표현
    """
    projected_pos, depths = renderer.point_projection(gaussian_model, camera)
    cov_2d = renderer.cov_projection(gaussian_model, camera)
    
    width, height = camera.get_wh()
    N = len(projected_pos)
    
    # 유효한 가우시안 필터링 (화면 내부 + 카메라 앞쪽)
    valid_mask = (
        (projected_pos[:, 0] >= 0) & (projected_pos[:, 0] < width) &
        (projected_pos[:, 1] >= 0) & (projected_pos[:, 1] < height) &
        (depths > 0)  # 카메라 앞쪽에 있는 것만
    )
    
    valid_indices = np.where(valid_mask)[0]
    
    # 샘플링
    max_samples = min(len(valid_indices), 2000)
    if len(valid_indices) > max_samples:
        sampled_indices = np.random.choice(valid_indices, max_samples, replace=False)
    else:
        sampled_indices = valid_indices
    
    # Depth 기준 정렬 (뒤에서 앞으로 - alpha blending 순서)
    sorted_order = np.argsort(-depths[sampled_indices])
    sampled_indices = sampled_indices[sorted_order]
    
    combined_mesh = o3d.geometry.TriangleMesh()
    
    base_circle = o3d.geometry.TriangleMesh.create_cylinder(
        radius=1.0, height=0.01, resolution=20, split=1
    )
    
    C0 = 0.28209
    
    for idx in sampled_indices:
        px, py = projected_pos[idx]
        depth = depths[idx]
        
        # 2D 공분산 행렬에서 타원 파라미터 추출
        cov = cov_2d[idx]  # (2, 2)
        
        # 고유값 분해로 타원의 축 길이와 회전각 계산
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
        except:
            continue
        eigenvalues = np.maximum(eigenvalues, 1e-6)
        axis_lengths = 2.0 * np.sqrt(eigenvalues)
        
        # 너무 크거나 작은 타원 필터링
        if np.any(axis_lengths > 50) or np.any(axis_lengths < 0.1):
            continue
        
        angle = np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0])
        
        sh0 = gaussian_model.sh[idx]
        rgb = np.clip((sh0 * C0) + 0.5, 0, 1)
        
        opacity = gaussian_model.opacity[idx, 0]
        opacity = 1.0 / (1.0 + np.exp(-opacity))  # sigmoid
        
        # 변환 행렬 구성
        T = np.eye(4)
        
        scale_matrix = np.diag([axis_lengths[0], axis_lengths[1], 1.0])
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot_matrix = np.array([
            [cos_a, -sin_a, 0],
            [sin_a,  cos_a, 0],
            [0,      0,     1]
        ])
        
        T[:3, :3] = rot_matrix @ scale_matrix
        T[0, 3] = px
        T[1, 3] = height - py
        T[2, 3] = -depth * 10
        
        ellipse = o3d.geometry.TriangleMesh(base_circle)
        ellipse.transform(T)
        
        final_color = rgb * opacity + (1 - opacity) * np.array([1, 1, 1])
        ellipse.paint_uniform_color(final_color)
        
        combined_mesh += ellipse
    
    o3d.io.write_triangle_mesh("projection.ply", combined_mesh)


def visualize_projection_image(gaussian_model, camera, renderer):
    """
    3D 가우시안을 2D 이미지로 렌더링하여 저장
    
    실제 Gaussian Splatting 렌더링 방식을 따라
    각 픽셀에 대해 가우시안 기여도를 계산하고 알파 블렌딩 수행
    """
    import cv2
    
    projected_pos, depths = renderer.point_projection(gaussian_model, camera)
    cov_2d = renderer.cov_projection(gaussian_model, camera)
    
    width, height = int(camera.width), int(camera.height)
    N = len(projected_pos)
    
    image = np.ones((height, width, 3), dtype=np.float32)
    alpha_acc = np.zeros((height, width), dtype=np.float32)
    
    # 유효한 가우시안 필터링
    valid_mask = (depths > 0)  # 카메라 앞쪽
    valid_indices = np.where(valid_mask)[0]
    
    sorted_order = np.argsort(-depths[valid_indices])
    sorted_indices = valid_indices[sorted_order]
    
    C0 = 0.28209
    
    for count, idx in enumerate(sorted_indices):
        
        px, py = projected_pos[idx]
        cov = cov_2d[idx]
    
        det = cov[0, 0] * cov[1, 1] - cov[0, 1] * cov[1, 0]
        if det <= 1e-6:
            continue
            
        cov_inv = np.array([
            [cov[1, 1], -cov[0, 1]],
            [-cov[1, 0], cov[0, 0]]
        ]) / det
        
        # 타원 반경 계산 (3 시그마)
        eigenvalues = np.linalg.eigvalsh(cov)
        eigenvalues = np.maximum(eigenvalues, 1e-6)
        radius = 3.0 * np.sqrt(np.max(eigenvalues))
        
        # 너무 큰 가우시안 스킵
        if radius > 100:
            continue
        
        # 영향 범위 계산
        x_min = max(0, int(px - radius))
        x_max = min(width, int(px + radius) + 1)
        y_min = max(0, int(py - radius))
        y_max = min(height, int(py + radius) + 1)
        
        if x_min >= x_max or y_min >= y_max:
            continue
        
        sh0 = gaussian_model.sh[idx]
        rgb = np.clip((sh0 * C0) + 0.5, 0, 1)
        
        opacity = gaussian_model.opacity[idx, 0]
        opacity = 1.0 / (1.0 + np.exp(-opacity))
        
        xs = np.arange(x_min, x_max)
        ys = np.arange(y_min, y_max)
        xx, yy = np.meshgrid(xs, ys)
        
        # 가우시안 거리 계산
        dx = xx - px
        dy = yy - py
        
        # Mahalanobis 거리 계산
        mahal = (dx * dx * cov_inv[0, 0] + 
                 2 * dx * dy * cov_inv[0, 1] + 
                 dy * dy * cov_inv[1, 1])
        
        # 가우시안 가중치
        gaussian_weight = np.exp(-0.5 * mahal)
        
        # 알파 값
        alpha = opacity * gaussian_weight
        
        # 알파 블렌딩
        for dy_idx, y in enumerate(range(y_min, y_max)):
            for dx_idx, x in enumerate(range(x_min, x_max)):
                a = alpha[dy_idx, dx_idx]
                if a > 0.01:  # 임계값 이상만 처리
                    remaining = 1.0 - alpha_acc[y, x]
                    contribution = a * remaining
                    image[y, x] = image[y, x] * (1 - contribution) + rgb * contribution
                    alpha_acc[y, x] += contribution
    
    image_uint8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    image_bgr = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR)
    cv2.imwrite("projection.png", image_bgr)
