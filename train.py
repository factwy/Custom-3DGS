'''
전체 흐름 제어 및 추후 학습을 위함
'''

import numpy as np
from read_colmap import load_from_colmap, visualize_projection, visualize_projection_image
from camera import Camera
from renderer import Renderer

gaussians = load_from_colmap()
R = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
T = np.array([1, 1, 1])
camera = Camera(R, T, 1.047, 1.0, 800, 800)
renderer = Renderer()

visualize_projection(gaussians, camera, renderer)
visualize_projection_image(gaussians, camera, renderer)