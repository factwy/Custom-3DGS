import pycolmap
import numpy as np
import open3d as o3d
from gaussian import GaussianModel

# pycolmap 데이터 경로 설정
colmap_model_path = "../new_datasets/Garden"

# Reconstruction 모델 로드
# reconstruction : num_rigs=1, num_cameras=1, num_frames=185, num_reg_frames=185, num_images=185, num_points3D=145992
reconstruction = pycolmap.Reconstruction(colmap_model_path)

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


xyz, color = extract_xyz_color(reconstruction)
xyz = normalize_points(xyz)

gaussian = GaussianModel()
gaussian.init_from_points(xyz, color)

def visualize_gaussians(gaussian_model):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(gaussian_model.xyz)
    sh0 = gaussian_model.color.reshape(-1, 3)
    C0 = 0.28209
    rgb_vis = (sh0 * C0) + 0.5
    rgb_vis = np.clip(rgb_vis, 0, 1)
    pcd.colors = o3d.utility.Vector3dVector(rgb_vis)
    o3d.io.write_point_cloud("init.ply", pcd)

visualize_gaussians(gaussian)