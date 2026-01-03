'''
연산 관리 클래스
'''

import numpy as np
from gaussian import GaussianModel
from camera import Camera

class Renderer:

    def point_projection(self, gaussians, camera):
        N = gaussians.get_xyz().shape[0]
        gaussians_pos = np.ones((N, 4))
        gaussians_pos[:, :3] = gaussians.get_xyz()
        full_proj_matrix = camera.full_proj_matrix

        clip_pos = gaussians_pos @ full_proj_matrix
        X = clip_pos[:, 3].reshape(-1, 1)
        clip_pos[:, :] /= (X + 1e-7)

        width, height = camera.get_wh()
        projected_pos = np.zeros((N, 2))
        projected_pos[:, 0] = (clip_pos[:, 0] + 1.0) * width / 2.0
        projected_pos[:, 1] = (clip_pos[:, 1] + 1.0) * height / 2.0

        # 투영된 2D 좌표와 alpha-blending을 위한 Z값 리턴
        return projected_pos, clip_pos[:, 2]

    def cov_projection(self, gaussians, camera):
        cov_3d = gaussians.cal_cov()
        W = camera.R
        J = self.cal_jacobian(gaussians, camera)
        M = J @ W
        MT = M.transpose(0, 2, 1)
        cov_2d = M @ cov_3d @ MT

        # low-pass antialiasing
        cov_2d[:, 0, 0] += 0.3
        cov_2d[:, 1, 1] += 0.3

        return cov_2d

    def cal_jacobian(self, gaussians, camera):
        _, height = camera.get_wh()
        fovy = camera.fovy
        aspect = camera.aspect

        fy = (height/2) / (np.tan(fovy/2))
        fx = fy * aspect

        w2v = camera.view_matrix
        pos = gaussians.xyz
        N = pos.shape[0]
        view_pos = np.ones((N, 4))
        view_pos[:, :3] = pos
        view_pos = view_pos @ w2v.T

        J = np.zeros((N, 2, 3))
        z = view_pos[:, 2]
        J[:, 0, 0] = fx / z
        J[:, 0, 2] = -fx * view_pos[:, 0] / (z * z)
        J[:, 1, 1] = fy / z
        J[:, 1, 2] = -fy * view_pos[:, 1] / (z * z)
        
        return J