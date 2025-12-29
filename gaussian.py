import numpy as np
from sklearn.neighbors import NearestNeighbors


class GaussianModel:
    """
    Attributes:
        xyz: 3D 위치 좌표      (N, 3)
        color: SH 계수        (N, 3)
        scale: 스케일 파라미터  (N, 3)
        rotation: 회전 파라미터 (N, 4)
        opacity: 불투명도      (N, 1)
    """

    def __init__(self, xyz=None, color=None, scale=None, rotation=None, opacity=None):
        self.xyz = xyz
        self.color = color
        self.scale = scale
        self.rotation = rotation
        self.opacity = opacity

    def init_from_points(self, xyz, color):
        N = len(xyz)
        self.xyz = xyz
        self.color = self.cal_color(color)
        self.scale = self.cal_scale(xyz)
        self.rotation = np.zeros((N, 4))
        self.rotation[:, 0] = 1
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