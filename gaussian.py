'''
Gaussian Class
'''

import numpy as np
from sklearn.neighbors import NearestNeighbors


class GaussianModel:
    """
    Attributes:
        xyz: 3D 위치 좌표      (N, 3)
        sh: SH 계수           (N, 3)
        scale: 스케일 파라미터  (N, 3)
        quat: 회전 파라미터     (N, 4) - [x, y, z, w]
        opacity: 불투명도      (N, 1)
    """

    def __init__(self, xyz=None, sh=None, scale=None, quat=None, opacity=None):
        self.xyz = xyz
        self.sh = sh
        self.scale = scale
        self.quat = quat
        self.opacity = opacity

    def get_xyz(self):
        return self.xyz

    def init_from_points(self, xyz, color):
        N = len(xyz)
        self.xyz = xyz
        self.sh = self.cal_color(color)
        self.scale = self.cal_scale(xyz)
        self.quat = np.zeros((N, 4))
        self.quat[:, -1] = 1
        self.opacity = np.ones((N, 1)) - 0.9

    def cal_scale(self, xyz):
        NN = NearestNeighbors(n_neighbors=4, algorithm='kd_tree')
        NN.fit(xyz)
        dist, _ = NN.kneighbors(xyz, n_neighbors=4)
        nn_dist = np.mean(dist[:, 1:], axis=1, keepdims=True)
        scale = np.tile(nn_dist, (1, 3))
        return scale

    def cal_color(self, color):
        color = color.astype(np.float64)
        color = (color / 255.0) - 0.5
        C0 = 0.28209
        color = color / C0
        return color

    def quat2rot(self):
        # rot : N X 3 X 3 형태
        # 정규화
        self.quat = self.quat / np.linalg.norm(self.quat, axis=1, keepdims=True)
        qx, qy, qz, qw = self.quat[:, 0], self.quat[:, 1], self.quat[:, 2], self.quat[:, 3]
        R = np.array([
            [1-2*(qy*qy+qz*qz), 2*(qx*qy-qw*qz), 2*(qx*qz+qw*qy)],
            [2*(qx*qy+qw*qz), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qw*qx)],
            [2*(qx*qz-qw*qy), 2*(qy*qz+qw*qx), 1-2*(qx*qx+qy*qy)]
        ])
        R = R.transpose(2, 0, 1)
        return R

    def cal_scale_matrix(self):
        sx, sy, sz = self.scale[:, 0], self.scale[:, 1], self.scale[:, 2]
        zeros = np.zeros(sx.shape)
        S = np.array([
            [sx, zeros, zeros],
            [zeros, sy, zeros],
            [zeros, zeros, sz]
        ])
        S = S.transpose(2, 0, 1)
        return S

    def cal_cov(self):
        R = self.quat2rot()
        S = self.cal_scale_matrix()
        M = R@S
        MT = M.transpose(0, 2, 1)
        C = M@MT
        return C
