'''
시점 관리 클래스
'''

import numpy as np

class Camera:
    """
    Attributes:
        R: 카메라의 회전 행렬 정보 (3, 3)
        T: 카메라의 이동 행렬 정보 (3)
        fovy: 시야각
        aspect: 화면 비율
        width: 화면 가로 길이
        height: 화면 세로 길이
        view_matrix: view transform           (4, 4)
        proj_matrix: projection transform     (4, 4)
        full_proj_matrix: proj@view transform (4, 4)
        camera_center: 카메라의 world 좌표  (3)
    """

    def __init__(self, R=None, T=None, fovy=None, aspect=None, width=None, height=None):
        self.R = R
        self.T = T
        self.fovy = fovy
        self.aspect = aspect
        self.width = width
        self.height = height

        self.view_matrix = self.world2view(R, T)
        self.proj_matrix = self.view2projection(fovy, aspect)
        self.full_proj_matrix = self.proj_matrix @ self.view_matrix

        self.camera_center = -(np.transpose(R) @ T)
    
    def get_xyz(self):
        return self.camera_center

    def get_wh(self):
        return (self.width, self.height)

    def world2view(self, R, T):
        V = np.eye(4, dtype=np.float32)
        V[:3, :3] = R
        V[:3,  3] = T
        return V

    def view2projection(self, fovy, aspect, znear=0.01, zfar=100.0):
        cot_fovy_half = 1.0 / np.tan(fovy/2.0)

        P = np.zeros((4, 4))
        P[0, 0] = cot_fovy_half / aspect
        P[1, 1] = cot_fovy_half
        P[2, 2] = (zfar+znear) / (zfar-znear)
        P[2, 3] = (2*znear*zfar) / (zfar-znear)
        P[3, 2] = -1

        return P