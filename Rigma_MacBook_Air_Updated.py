"""Rigma - MacBook Air Edition

Custom Rat Player + Sandbox Game Engine + Cross-Platform Online Multiplayer

+ Bigger open world (3200 x 3200 units) with hills, mountains, caves and cabins
+ Faster drivable cars with drifting (top speed 105 MPH)
+ Flyable planes with takeoff and landing

INSTALL:

    python3 -m pip install pygame trimesh numpy pillow websocket-client certifi

CONTROLS:

    WASD / Arrows = Move
    SPACE = Jump
    SHIFT = Run
    Q / E = Turn camera
    R / F = Camera up/down
    Mouse drag = Rotate camera
    Mouse wheel = Zoom
    M = Show / hide the minimap
    B = Spawn / enter a plane
    G = Exit a landed plane or car
    COMMAND + L = Graphics quality (lower = faster)
    COMMAND + F = Toggle ENGINE mode
    H = Create online room
    J = Join online room using room code
    X = Disconnect
    ESC = Quit

CARS:

    Walk into a parked car and you climb in and start driving.
    W / Up = Gas            S / Down = Brake / reverse
    A / D = Steer           SPACE = Handbrake (hold it to drift)

PLANES:
    B = Spawn / enter a plane
    W / S = Throttle / brake
    A / D = Turn             UP / DOWN = Pitch
    G = Exit after landing and stopping
    G = Get out

ENGINE MODE:

    1-6 = Spawn props
    TAB = Select next object
    Arrows = Move selected object
    Page Up / Page Down = Move vertically
    Q / E = Rotate selected object
    DELETE = Delete selected object
    CTRL + D = Duplicate selected object
    P = Toggle physics
    F5 = Save scene
    F6 = Load scene

PLAYER ASSETS:

    rartdd.obj
    21057288.png
    gm_bigcity_material_136.png
    gm_bigcity_material_224.png

MULTIPLAYER:

    Mac-to-Mac, Mac-to-Windows and Windows-to-Windows are supported.
    Players share room codes, player positions, vehicles and visible
    sandbox prop transforms through the same cross-platform server.
"""
import math
import os
import random
import json
import queue
import threading
import uuid
import time
import numpy as np
import pygame
import trimesh
import websocket
import ssl
import certifi
from trimesh import transformations as tf

W, H = (1000, 620)
HW, HH = (W / 2, H / 2)
FOCAL = H * 0.9
NEAR = 0.5
FOG_COLOR = (172, 176, 182)
FOG_COL = np.array(FOG_COLOR, np.float32)
FOG_START, FOG_END = (18.0, 105.0)
SKY_TOP = (70, 135, 228)
SKY_HORIZON = FOG_COLOR
GRASS_FILE = 'gm_bigcity_material_136.png'
ROAD_FILE = 'gm_bigcity_material_224.png'
RAT_MODEL_FILE = 'rartdd.obj'
RAT_TEXTURE_FILE = '21057288.png'
GRASS_TILE = 16.0
ROAD_W = 8.0
ROAD_TILE_LEN = 10.0
ROAD_END_Z = 30.0
GROUND_SCALE = 2
SPEED, RUN_SPEED = (16.0, 26.0)
GRAVITY, JUMP_V = (196.0, 54.0)
PLAYER_R = 1.0
MAP_HALF = 1600.0
CHUNK = 80.0
CELL = 40.0
SIDEWALK_W = 1.5
CULL_DIST = FOG_END + 15.0
DETAIL_DIST = 70.0
MEADOW_CELL = 14.0
ROAD_CLEAR = 45.0
WATER_DEPTH = 1.1
WATER_TINT = np.array((70, 120, 170), float)

# Terrain: a heightfield made of hills, plateaus (cabin sites), mountains and cave pits
TERRAIN_CELL = 16.0
TERRAIN_N = int(round(2 * MAP_HALF / TERRAIN_CELL))
GRASS_RGB = np.array((88, 150, 68), float)
ROCK_RGB = np.array((122, 116, 110), float)
SNOW_RGB = np.array((238, 240, 246), float)
CAVE_RGB = np.array((46, 40, 44), float)

# Cars. One world unit is treated as one metre, so 50 MPH is about 22.35 units/s.
CAR_COLORS = [(190, 40, 40), (40, 80, 190), (230, 230, 232), (55, 58, 66), (235, 190, 45), (30, 125, 90), (120, 60, 150)]
MPH_PER_UNIT = 2.23694
CAR_TOP = 105.0 / MPH_PER_UNIT
CAR_ACCEL = 16.0
CAR_BRAKE = 26.0
CAR_REV_TOP = 11.0
CAR_COAST = 0.6
CAR_GRIP = 9.0
CAR_DRIFT_GRIP = 1.5
CAR_TURN = 2.2
CAR_SLOPE_PULL = 40.0
CAR_MAX_GRADE = 0.85
CAR_HALF_LEN = 2.1
CAR_HALF_W = 0.95
CAR_CIRCLE_R = 1.15

ROADS = [
    ('z', 0.0, -MAP_HALF, ROAD_END_Z, ROAD_W),
    ('x', -300.0, -MAP_HALF, MAP_HALF, ROAD_W),
    ('x', -640.0, -MAP_HALF, MAP_HALF, ROAD_W),
    ('z', 320.0, -MAP_HALF, 700.0, ROAD_W),
    ('x', 900.0, -MAP_HALF, MAP_HALF, ROAD_W),
    ('z', -1020.0, -MAP_HALF, 480.0, ROAD_W),
]
PONDS = [
    (-210.0, -140.0, 75.0),
    (470.0, -470.0, 110.0),
    (-520.0, 320.0, 95.0),
    (180.0, 380.0, 60.0),
    (-700.0, -480.0, 90.0),
    (1100.0, 300.0, 90.0),
    (-1200.0, -900.0, 120.0),
]
SERVER_URL = 'wss://lero-multiplayer.onrender.com'
NETWORK_SEND_INTERVAL = 0.05


def unit(*v):
    a = np.array(v, float)
    return a / np.linalg.norm(a)


SUN_DIR = unit(0.5, 0.36, -0.6)


def shade(normals, base, sun_dir=None, ambient=1.0):
    direction = SUN_DIR if sun_dir is None else sun_dir
    h = np.clip(normals @ direction, -1, 1) * 0.5 + 0.5
    light = (0.55 + 0.62 * h ** 1.5) * float(ambient)
    return np.clip(base * light[:, None], 0, 255)


def rot_y(a):
    c, s = (math.cos(a), math.sin(a))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def to_world(x, z, yaw, lx, lz):
    """Turn a point given in a building's local frame into world x, z."""
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * lx + s * lz, z - s * lx + c * lz


def find_asset(name):
    here = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
    folders = [here, os.getcwd(), os.path.join(os.path.expanduser('~'), 'Downloads'), os.path.join(os.path.expanduser('~'), 'Desktop')]
    for folder in folders:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    return None


def mesh_tris(mesh):
    v = np.asarray(mesh.vertices, float)
    f = np.asarray(mesh.faces)
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-09
    tri, n, ln = (tri[ok], n[ok], ln[ok])
    n = n / ln[:, None]
    mid = v.mean(axis=0)
    flip = ((tri.mean(axis=1) - mid) * n).sum(axis=1) < 0
    n[flip] *= -1
    return (tri, n)


def box(cx, base_y, cz, w, h, d):
    m = trimesh.creation.box(extents=(w, h, d))
    m.apply_translation((cx, base_y + h / 2, cz))
    return m


def cylinder(cx, base_y, cz, r, h, sections=8):
    m = trimesh.creation.cylinder(radius=r, height=h, sections=sections)
    m.apply_transform(tf.rotation_matrix(-math.pi / 2, [1, 0, 0]))
    m.apply_translation((cx, base_y + h / 2, cz))
    return m


def cone(cx, base_y, cz, r, h, sections=8):
    m = trimesh.creation.cone(radius=r, height=h, sections=sections)
    m.apply_transform(tf.rotation_matrix(-math.pi / 2, [1, 0, 0]))
    m.apply_translation((cx, base_y, cz))
    return m


def wheel(x, y, z, r=0.38, w=0.3):
    """A tyre whose axle runs along x, so it sits on the side of a car that drives along +z."""
    m = trimesh.creation.cylinder(radius=r, height=w, sections=7)
    m.apply_transform(tf.rotation_matrix(math.pi / 2, [0, 1, 0]))
    m.apply_translation((x, y, z))
    return m


def sphere(cx, cy, cz, r, squash=1.0, sub=1):
    m = trimesh.creation.icosphere(subdivisions=sub, radius=r)
    m.apply_scale((1, squash, 1))
    m.apply_translation((cx, cy, cz))
    return m


def pyramid(cx, base_y, cz, half, h):
    v = [(cx - half, base_y, cz - half), (cx + half, base_y, cz - half), (cx + half, base_y, cz + half), (cx - half, base_y, cz + half), (cx, base_y + h, cz)]
    f = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (0, 1, 2), (0, 2, 3)]
    return trimesh.Trimesh(vertices=v, faces=f, process=False)


def gable_roof(x0, x1, zf, zb, y_eave, y_ridge):
    zc = (zf + zb) / 2
    v = [(x0, y_eave, zf), (x1, y_eave, zf), (x0, y_eave, zb), (x1, y_eave, zb), (x0, y_ridge, zc), (x1, y_ridge, zc)]
    f = [(0, 1, 5), (0, 5, 4), (2, 3, 5), (2, 5, 4), (0, 2, 4), (1, 3, 5), (0, 1, 3), (0, 3, 2)]
    return trimesh.Trimesh(vertices=v, faces=f, process=False)


def water_depth_at(x, z):
    """0 on dry land, rising to WATER_DEPTH in the middle of a pond."""
    best = 0.0
    for cx, cz, r in PONDS:
        d = math.hypot(x - cx, z - cz)
        if d < r:
            best = max(best, min(1.0, (r - d) / 7.0))
    return best * WATER_DEPTH


def submerge(tri, col):
    """Tint the parts of a model that sit below the water line."""
    below = tri.mean(axis=1)[:, 1] < 0.0
    if below.any():
        col = col.copy()
        col[below] = col[below] * 0.4 + WATER_TINT * 0.6
    return col


def car_parts(body):
    """A car that drives along +z. Its front is at +z."""
    parts = [
        (box(0, 0.35, 0, 1.9, 0.7, 4.2), body, 0.0),
        (box(0, 1.05, -0.25, 1.7, 0.6, 2.3), (150, 185, 210), 0.5),
        (box(0.62, 0.55, 2.12, 0.4, 0.22, 0.06), (255, 240, 185), 1.0),
        (box(-0.62, 0.55, 2.12, 0.4, 0.22, 0.06), (255, 240, 185), 1.0),
        (box(0.62, 0.55, -2.12, 0.4, 0.22, 0.06), (210, 30, 30), 1.0),
        (box(-0.62, 0.55, -2.12, 0.4, 0.22, 0.06), (210, 30, 30), 1.0),
    ]
    for sx in (-0.98, 0.98):
        for sz in (-1.3, 1.3):
            parts.append((wheel(sx, 0.38, sz), (28, 28, 30), 0.0))
    return parts


class Car:
    """A car that can be parked, driven by you, or driven by someone on the network."""

    def __init__(self, x, z, h, color):
        self.x = float(x)
        self.z = float(z)
        self.h = float(h)
        self.vx = 0.0
        self.vz = 0.0
        self.y = 0.0
        self.color = int(color)
        self.occupied = False
        self.remote_t = -1e9


class CustomRat:

    def __init__(self):
        self.tri = None
        self.nrm = None
        self.colors = None
        self.bias = None
        self.loaded = False
        self.load()

    def load(self):
        model_path = find_asset(RAT_MODEL_FILE)
        texture_path = find_asset(RAT_TEXTURE_FILE)
        if not model_path:
            print('ERROR: Could not find', RAT_MODEL_FILE)
            print('Using the built-in rat model instead.')
            return
        try:
            loaded = trimesh.load(model_path, force='mesh', process=False)
            if isinstance(loaded, trimesh.Scene):
                meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
                if not meshes:
                    raise ValueError('OBJ contains no mesh geometry.')
                mesh = trimesh.util.concatenate(meshes)
            else:
                mesh = loaded
            if not isinstance(mesh, trimesh.Trimesh):
                raise ValueError('OBJ did not load as a mesh.')
            if len(mesh.faces) == 0:
                raise ValueError('OBJ has no faces.')
            bounds = mesh.bounds
            center = (bounds[0] + bounds[1]) / 2
            mesh.apply_translation([-center[0], -bounds[0][1], -center[2]])
            bounds = mesh.bounds
            height = max(float(bounds[1][1] - bounds[0][1]), 0.001)
            scale = 3.0 / height
            mesh.apply_scale(scale)
            vertices = np.asarray(mesh.vertices, float)
            faces = np.asarray(mesh.faces, int)
            triangles = vertices[faces]
            normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            lengths = np.linalg.norm(normals, axis=1)
            valid = lengths > 1e-09
            triangles = triangles[valid]
            normals = normals[valid]
            normals = normals / lengths[valid, None]
            middle = vertices.mean(axis=0)
            flip = ((triangles.mean(axis=1) - middle) * normals).sum(axis=1) < 0
            normals[flip] *= -1
            colors = np.tile(np.array([145, 105, 78], float), (len(triangles), 1))
            if texture_path:
                try:
                    texture_surface = pygame.image.load(texture_path).convert_alpha()
                    texture = pygame.surfarray.array3d(texture_surface).swapaxes(0, 1)
                    uv = getattr(mesh.visual, 'uv', None)
                    if uv is not None and len(uv) == len(vertices):
                        uv = np.asarray(uv, float)
                        original_faces = faces[valid]
                        face_uv = uv[original_faces].mean(axis=1)
                        tex_h, tex_w = texture.shape[:2]
                        u = np.mod(face_uv[:, 0], 1.0)
                        v = np.mod(face_uv[:, 1], 1.0)
                        px = np.clip((u * (tex_w - 1)).astype(int), 0, tex_w - 1)
                        py = np.clip(((1.0 - v) * (tex_h - 1)).astype(int), 0, tex_h - 1)
                        colors = texture[py, px].astype(float)
                        print('Rat texture loaded:', RAT_TEXTURE_FILE)
                    else:
                        print('OBJ has no usable UV coordinates.')
                except Exception as exc:
                    print('Could not load rat texture:', exc)
            else:
                print('Texture not found:', RAT_TEXTURE_FILE)
            self.tri = triangles
            self.nrm = normals
            self.colors = colors.astype(float)
            self.bias = np.zeros(len(triangles), float)
            self.loaded = True
            print('Custom rat loaded:', RAT_MODEL_FILE)
            print('Rat triangles:', len(self.tri))
        except Exception as exc:
            print('Could not load custom rat:', exc)
            print('Using the built-in rat model instead.')

    def build(self, pos, yaw, swing):
        if not self.loaded:
            return None
        R = tf.rotation_matrix(yaw, [0, 1, 0])[:3, :3]
        world_tri = self.tri @ R.T + pos
        world_nrm = self.nrm @ R.T
        return (world_tri, world_nrm, self.colors, self.bias)


class Proto:
    """A trimesh model turned into arrays once, then stamped down many times."""

    def __init__(self, parts):
        tris, nrms, cols, biases = ([], [], [], [])
        for mesh, color, bias in parts:
            tri, n = mesh_tris(mesh)
            tris.append(tri)
            nrms.append(n)
            cols.append(np.tile(np.array(color, float), (len(tri), 1)))
            biases.append(np.full(len(tri), float(bias)))
        self.tri = np.concatenate(tris)
        self.nrm = np.concatenate(nrms)
        self.col = np.concatenate(cols)
        self.bias = np.concatenate(biases)

    def place(self, x, y, z, yaw=0.0, s=1.0, color=None):
        R = rot_y(yaw)
        tri = self.tri * s @ R.T + np.array([x, y, z])
        nrm = self.nrm @ R.T
        if color is None:
            col = self.col
        else:
            col = np.tile(np.array(color, float), (len(tri), 1))
        return (tri, nrm, col, self.bias)


class Plane:
    """A simple flyable single-engine plane. Forward is local +Z."""
    def __init__(self, x, y, z, yaw):
        parts = [
            (box(0, 0.72, 0.0, 0.9, 0.82, 6.2), (205, 210, 218), 0.0),
            (box(0, 1.12, 0.65, 0.72, 0.55, 1.45), (90, 155, 205), 1.0),
            (box(0, 0.78, 0.25, 12.0, 0.22, 2.0), (190, 35, 35), 0.0),
            (box(0, 0.88, -2.35, 4.0, 0.18, 1.05), (190, 35, 35), 0.0),
            (box(0, 1.48, -2.55, 0.2, 1.25, 0.95), (190, 35, 35), 0.0),
            (box(0, 0.35, 2.55, 0.55, 0.32, 0.65), (70, 75, 82), 0.0),
            (box(0, 0.35, -1.9, 0.45, 0.3, 0.55), (70, 75, 82), 0.0),
        ]
        self.proto = Proto(parts)
        self.x, self.y, self.z = float(x), float(y), float(z)
        self.yaw, self.pitch = float(yaw), 0.0
        self.speed, self.vy = 0.0, 0.0

    def render_data(self):
        rp = tf.rotation_matrix(-self.pitch, [1, 0, 0])[:3, :3]
        ry = rot_y(self.yaw)
        pos = np.array([self.x, self.y, self.z], float)
        tri = (self.proto.tri @ rp.T) @ ry.T + pos
        nrm = (self.proto.nrm @ rp.T) @ ry.T
        return (tri, nrm, self.proto.col, self.proto.bias)


WALLS = [(240, 226, 192), (222, 196, 160), (200, 215, 230), (235, 205, 205), (210, 230, 205), (245, 240, 220), (190, 170, 150), (225, 215, 235)]
ROOFS = [(150, 52, 46), (70, 80, 110), (60, 100, 70), (110, 80, 60), (90, 90, 95), (170, 100, 50)]
DOORS = [(122, 74, 42), (180, 50, 50), (40, 70, 140), (60, 110, 60)]
FLOWER_COLORS = [(235, 60, 70), (250, 220, 60), (240, 120, 200), (255, 255, 255)]
LOG_WALL = (150, 100, 62)
LOG_ROOF = (70, 50, 40)
LOG_DOOR = (92, 60, 36)


def make_house_parts():
    """The original house, centered on (0,0); its front faces -Z."""
    P = []

    def part(mesh, color, role=None, bias=0.0):
        P.append((Proto([(mesh, color, bias)]), role))
    part(box(0, 0, 6.8, 20, 10, 0.6), (240, 226, 192), 'wall')
    part(box(-9.7, 0, 0, 0.6, 10, 13.4), (240, 226, 192), 'wall')
    part(box(9.7, 0, 0, 0.6, 10, 13.4), (240, 226, 192), 'wall')
    part(box(-5.8, 0, -6.8, 8.4, 10, 0.6), (240, 226, 192), 'wall')
    part(box(5.8, 0, -6.8, 8.4, 10, 0.6), (240, 226, 192), 'wall')
    part(gable_roof(-11.5, 11.5, -8.5, 8.5, 10, 16.5), (150, 52, 46), 'roof', 1.5)
    part(box(6.5, 11, 3.5, 2, 8, 2), (160, 78, 60), None, 1.0)
    part(box(6.5, 19, 3.5, 2.6, 0.5, 2.6), (110, 110, 115), None, 1.5)
    part(box(-1.55, 0, -7.15, 0.3, 6.0, 0.35), (122, 74, 42), None, 2.0)
    part(box(1.55, 0, -7.15, 0.3, 6.0, 0.35), (122, 74, 42), None, 2.0)
    part(box(0, 5.85, -7.15, 3.4, 0.3, 0.35), (122, 74, 42), None, 2.0)
    for sx in (-6.5, 6.5):
        part(box(sx, 3.2, -7.1, 4.4, 4.4, 0.2), (250, 250, 250), None, 1.5)
        part(box(sx, 3.6, -7.2, 3.6, 3.6, 0.2), (150, 208, 248), None, 2.5)
        part(box(sx, 3.6, -7.3, 0.25, 3.6, 0.2), (250, 250, 250), None, 3.5)
        part(box(sx, 5.3, -7.3, 3.6, 0.25, 0.2), (250, 250, 250), None, 3.5)
    return P


def make_cabin_parts():
    """A small log cabin, centered on (0,0); its door faces -Z. Its walls sit at y=0."""
    P = []

    def part(mesh, color, role=None, bias=0.0):
        P.append((Proto([(mesh, color, bias)]), role))
    part(box(0, 0, 3.0, 8.4, 4.5, 0.4), LOG_WALL, 'wall')
    part(box(-4.0, 0, 0, 0.4, 4.5, 6.4), LOG_WALL, 'wall')
    part(box(4.0, 0, 0, 0.4, 4.5, 6.4), LOG_WALL, 'wall')
    part(box(-2.6, 0, -3.0, 2.8, 4.5, 0.4), LOG_WALL, 'wall')
    part(box(2.6, 0, -3.0, 2.8, 4.5, 0.4), LOG_WALL, 'wall')
    part(box(0, 3.4, -3.0, 2.4, 1.1, 0.4), LOG_WALL, 'wall')
    part(gable_roof(-4.7, 4.7, -3.6, 3.6, 4.5, 7.4), LOG_ROOF, 'roof', 1.5)
    part(box(0, 0, -3.1, 1.8, 3.1, 0.2), LOG_DOOR, 'door', 2.0)
    part(box(-4.25, 1.8, 0.4, 0.15, 1.3, 1.3), (170, 215, 245), None, 1.0)
    part(box(4.25, 1.8, 0.4, 0.15, 1.3, 1.3), (170, 215, 245), None, 1.0)
    part(box(0, 0, -4.4, 5.0, 0.3, 2.2), (120, 90, 60), None, 0.0)
    part(box(2.6, 4.2, 1.2, 0.9, 3.4, 0.9), (110, 110, 115), None, 0.5)
    return P


HOUSE_RECTS = [(-10.0, 10.0, 6.5, 7.1), (-10.0, -9.4, -6.7, 6.7), (9.4, 10.0, -6.7, 6.7), (-10.0, -1.6, -7.1, -6.5), (1.6, 10.0, -7.1, -6.5)]
CABIN_RECTS = [(-4.2, 4.2, 2.8, 3.2), (-4.2, -3.8, -3.2, 3.2), (3.8, 4.2, -3.2, 3.2), (-4.2, -1.2, -3.2, -2.8), (1.2, 4.2, -3.2, -2.8)]


def road_hit(x, z, m=0.0):
    for axis, c, a0, a1, w in ROADS:
        across = x - c if axis == 'z' else z - c
        along = z if axis == 'z' else x
        if abs(across) < w / 2 + SIDEWALK_W + m and a0 - m < along < a1 + m:
            return True
    return False


def rect_hits_road(x0, x1, z0, z1, m):
    for axis, c, a0, a1, w in ROADS:
        hw = w / 2 + SIDEWALK_W + m
        if axis == 'z':
            bx0, bx1, bz0, bz1 = (c - hw, c + hw, a0 - m, a1 + m)
        else:
            bx0, bx1, bz0, bz1 = (a0 - m, a1 + m, c - hw, c + hw)
        if x0 < bx1 and x1 > bx0 and (z0 < bz1) and (z1 > bz0):
            return True
    return False


def pond_hit(x, z, m):
    for cx, cz, r in PONDS:
        if math.hypot(x - cx, z - cz) < r + m:
            return True
    return False


def forest_density(x, z):
    a = math.sin(x * 0.0105 + 1.7) * math.sin(z * 0.0087 - 0.6)
    b = math.sin((x + z) * 0.0047 + 2.3)
    v = 0.5 + 0.35 * a + 0.25 * b
    return max(0.0, min(1.0, v * 1.3 - 0.25))
# =====================================================================
#  PART 2 of 4: terrain, mountains, caves, cabins and the World class
#  Paste this directly under Part 1.
#  Parts 3 and 4 add the renderer, the car driving, and the Game loop.
# =====================================================================

TERRAIN_CULL = 320.0
TREE_LINE = 75.0
ROCK_DARK = (96, 90, 88)

# Mountains: (x, z, radius, peak height)
MOUNTAINS = [
    (-900.0, 700.0, 300.0, 210.0),
    (700.0, 900.0, 280.0, 190.0),
    (-1300.0, -300.0, 250.0, 240.0),
    (1000.0, -900.0, 300.0, 180.0),
    (-200.0, 1200.0, 260.0, 220.0),
    (1300.0, 1000.0, 240.0, 150.0),
    (-1100.0, 1250.0, 200.0, 160.0),
]


def smoothstep01(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _seg_dist(x, z, axis, c, a0, a1):
    """Distance from (x, z) to a road segment."""
    if axis == 'z':
        dx = x - c
        dz = z - np.clip(z, a0, a1)
    else:
        dx = x - np.clip(x, a0, a1)
        dz = z - c
    return np.hypot(dx, dz)


def _find_cave_mouths():
    """Cave entrances sit on the far side of some mountains. Each entry is (x, z, into_dx, into_dz)."""
    mouths = []
    for i, (mx, mz, R, top) in enumerate(MOUNTAINS[:5]):
        a = math.atan2(-mz, -mx) + 0.8 * i
        px = mx + math.cos(a) * R * 1.5
        pz = mz + math.sin(a) * R * 1.5
        if abs(px) > MAP_HALF - 80 or abs(pz) > MAP_HALF - 80:
            continue
        if pond_hit(px, pz, 30.0) or road_hit(px, pz, 25.0):
            continue
        mouths.append((px, pz, -math.cos(a), -math.sin(a)))
    return mouths


CAVE_MOUTHS = _find_cave_mouths()


def ground_h(x, z):
    """Height of the ground at (x, z). It is flat near roads, ponds, cave mouths and the big house."""
    x = np.asarray(x, float)
    z = np.asarray(z, float)
    n = 0.55 * np.sin(x * 0.0041 + 1.0) * np.sin(z * 0.0037 - 0.4) + 0.35 * np.sin((x + z) * 0.0023 + 2.0)
    h = 45.0 * np.maximum(0.0, n - 0.1)
    for mx, mz, R, top in MOUNTAINS:
        t = np.maximum(0.0, 1.0 - np.hypot(x - mx, z - mz) / (R * 1.7))
        ridge = 1.0 + 0.12 * np.sin(x * 0.031) * np.cos(z * 0.027)
        h = np.maximum(h, top * t ** 1.3 * ridge)
    road_d = np.full_like(h, 1e9)
    for axis, c, a0, a1, w in ROADS:
        road_d = np.minimum(road_d, _seg_dist(x, z, axis, c, a0, a1))
    m = smoothstep01((road_d - ROAD_CLEAR) / 45.0)
    pond_d = np.full_like(h, 1e9)
    for cx, cz, r in PONDS:
        pond_d = np.minimum(pond_d, np.hypot(x - cx, z - cz) - r)
    m = m * smoothstep01((pond_d - 12.0) / 20.0)
    for px, pz, _dx, _dz in CAVE_MOUTHS:
        m = m * smoothstep01((np.hypot(x - px, z - pz) - 10.0) / 20.0)
    m = m * smoothstep01((np.hypot(x, z - 40.0) - 30.0) / 30.0)
    return np.maximum(h * m, 0.0)


class World:

    def __init__(self):
        rnd = random.Random(7)
        self._chunks = {}
        self._detail = {}
        self._terrain = {}
        self.grid = {}
        self.house_dots = []
        self.house_meta = []
        self.cabin_dots = []
        self.landmarks = []
        self.roof_data = []
        self.lamp_lights = []
        self.caves = []
        self.car_spots = []
        self.hero = (0.0, 40.0)
        self.tree_count = 0
        self.house_parts = make_house_parts()
        self.cabin_parts = make_cabin_parts()
        self.make_protos()
        self.build_terrain()
        self.add_house(0.0, 40.0, 0.0, 1.0, WALLS[0], ROOFS[0], DOORS[0])
        for bx in (-8.5, -3.8, 3.8, 8.5):
            self.put_at(self.bush_hi, bx, 30.6)
        for _ in range(24):
            fx = rnd.choice([-1, 1]) * rnd.uniform(5.5, 10.5)
            fz = rnd.uniform(27.0, 29.6)
            self.put_at(self.flower, fx, fz, color=rnd.choice(FLOWER_COLORS))
        mailbox = Proto([(box(0, 0, 0, 0.3, 3.4, 0.3), (110, 80, 50), 0.0), (box(0, 3.4, 0, 1.1, 1.1, 2.0), (40, 90, 200), 1.0)])
        self.put_at(mailbox, 7.6, 12.0)
        self.add_water_tower(338.0, -618.0)
        self.add_clock_tower(-26.0, -322.0)
        self.add_water_tower(-380.0, 120.0)
        self.add_fountain(30.0, -322.0)
        self.build_towns(rnd)
        self.build_town_details(rnd)
        self.build_cabins(rnd)
        self.build_caves()
        self.build_lamps()
        self.build_road_markings()
        self.build_forests(rnd)
        self.build_rocks(rnd)
        self.build_pond_life(rnd)
        self.build_meadows(rnd)
        self.finish()
        total = sum(len(c[0]) for c in self.chunk_data) + sum(len(c[0]) for c in self.detail_data) + sum(len(c[0]) for c in self.terrain_data)
        print('World built: %d chunks, %d detail, %d terrain, %d triangles, %d trees, %d houses, %d cabins, %d caves' % (
            len(self.chunk_data), len(self.detail_data), len(self.terrain_data), total, self.tree_count, len(self.house_dots), len(self.cabin_dots), len(self.caves)))

    # ------------------------------------------------------------ protos
    def make_protos(self):
        self.bush_lo = Proto([(sphere(0, 0.9, 0, 1.5, 0.8, sub=0), (52, 150, 62), 1.0)])
        self.bush_hi = Proto([(sphere(0, 1.3, 0, 1.7, 0.85, sub=1), (52, 150, 62), 1.0)])
        self.flower = Proto([(box(0, 0, 0, 0.5, 0.6, 0.5), (255, 255, 255), 0.0)])
        self.round_trunk = Proto([(cylinder(0, 0, 0, 0.9, 5, 6), (112, 76, 42), 0.0)])
        self.round_leaf = Proto([(sphere(0, 7.2, 0, 4.6, 0.95), (44, 142, 52), 1.0)])
        self.pine_trunk = Proto([(cylinder(0, 0, 0, 0.7, 4.5, 6), (100, 70, 40), 0.0)])
        self.pine_leaf = Proto([(cone(0, 3.0, 0, 4.2, 6.0, 7), (34, 112, 58), 1.0), (cone(0, 6.6, 0, 3.3, 5.5, 7), (34, 112, 58), 1.0), (cone(0, 10.0, 0, 2.3, 5.0, 7), (34, 112, 58), 1.0)])
        self.birch_trunk = Proto([(cylinder(0, 0, 0, 0.38, 6.0, 6), (232, 230, 220), 0.0)])
        self.birch_leaf = Proto([(sphere(0, 7.0, 0, 3.2, 1.2, sub=1), (150, 190, 60), 1.0)])
        self.lamp = Proto([(cylinder(0, 0, 0, 0.16, 7, 5), (60, 60, 65), 0.0), (box(0, 7, 0, 1.0, 0.5, 1.0), (255, 236, 165), 0.5)])
        self.rock = Proto([(sphere(0, 0.5, 0, 1.0, 0.7, sub=0), (125, 125, 130), 0.0)])
        self.grass_patch = Proto([(cone(-0.5, 0, 0.2, 0.32, 0.7, 4), (72, 150, 58), 0.0), (cone(0.45, 0, -0.3, 0.3, 0.6, 4), (88, 166, 66), 0.0), (cone(0.1, 0, 0.55, 0.26, 0.5, 4), (64, 140, 52), 0.0)])
        self.flower_patch = Proto([(box(-0.45, 0.1, 0.1, 0.3, 0.3, 0.3), (255, 255, 255), 0.0), (box(0.3, 0.1, -0.35, 0.3, 0.3, 0.3), (255, 255, 255), 0.0), (box(0.5, 0.1, 0.45, 0.3, 0.3, 0.3), (255, 255, 255), 0.0), (box(-0.15, 0.1, -0.5, 0.3, 0.3, 0.3), (255, 255, 255), 0.0)])
        self.reed = Proto([(cone(-0.15, 0, 0, 0.1, 1.8, 4), (118, 138, 70), 0.0), (cone(0.12, 0, 0.1, 0.09, 1.5, 4), (128, 146, 78), 0.0), (cone(0.0, 0, -0.12, 0.08, 1.2, 4), (110, 130, 66), 0.0)])
        self.lily = Proto([(cylinder(0, 0.02, 0, 0.62, 0.04, 8), (70, 150, 70), 0.0)])
        self.dock = Proto([(box(0, 0.55, 0, 2.4, 0.18, 9.0), (150, 110, 70), 0.5)] + [(box(sx, 0, sz, 0.25, 1.0, 0.25), (105, 78, 50), 0.0) for sx in (-1.0, 1.0) for sz in (-4.2, 4.2)])
        self.bench = Proto([(box(0, 0.45, 0, 2.0, 0.1, 0.6), (140, 95, 60), 0.5), (box(0, 0.7, -0.28, 2.0, 0.6, 0.08), (140, 95, 60), 0.5)] + [(box(sx, 0, sz, 0.1, 0.45, 0.1), (80, 60, 45), 0.0) for sx in (-0.85, 0.85) for sz in (-0.22, 0.22)])
        self.bin = Proto([(cylinder(0, 0, 0, 0.32, 1.0, 8), (50, 95, 62), 0.0), (cylinder(0, 1.0, 0, 0.36, 0.08, 8), (35, 65, 42), 0.5)])
        self.fence = Proto([(box(0, 0.35, 0, 20.0, 0.1, 0.08), (236, 230, 218), 0.5), (box(0, 0.75, 0, 20.0, 0.1, 0.08), (236, 230, 218), 0.5)] + [(box(sx, 0, 0, 0.18, 1.0, 0.18), (236, 230, 218), 0.5) for sx in (-10.0, -5.0, 0.0, 5.0, 10.0)])
        self.stone = Proto([(box(0, 0.03, 0, 1.1, 0.05, 0.8), (190, 186, 176), 0.0)])
        self.dash = Proto([(box(0, 0.03, 0, 0.22, 0.02, 3.0), (236, 236, 226), 0.0)])
        self.fountain = Proto([(cylinder(0, 0, 0, 3.4, 0.36, 12), (170, 165, 158), 0.0), (cylinder(0, 0.3, 0, 3.0, 0.2, 12), (70, 140, 200), 0.5), (cylinder(0, 0.5, 0, 0.45, 1.6, 8), (190, 185, 178), 0.0), (cylinder(0, 2.1, 0, 1.1, 0.22, 10), (190, 185, 178), 0.0), (cylinder(0, 2.3, 0, 0.4, 0.3, 8), (200, 195, 190), 0.0)])
        self.cars = [Proto(car_parts(c)) for c in CAR_COLORS]
        self.cave_facade = Proto([
            (box(-3.2, 0, 0, 1.6, 7.0, 1.6), ROCK_DARK, 0.5),
            (box(3.2, 0, 0, 1.6, 7.0, 1.6), ROCK_DARK, 0.5),
            (box(0, 6.0, 0, 8.0, 2.0, 1.6), ROCK_DARK, 0.5),
            (box(0, 0, 0.3, 4.8, 5.9, 0.2), (8, 8, 10), 1.0),
        ])
        stalag = (110, 102, 98)
        self.room = Proto([
            (box(0, -0.2, 0, 18.0, 0.2, 18.0), (58, 54, 56), 0.0),
            (box(-9.75, 0, 0, 1.5, 8.0, 19.5), (72, 66, 68), 0.0),
            (box(9.75, 0, 0, 1.5, 8.0, 19.5), (72, 66, 68), 0.0),
            (box(0, 0, 9.75, 21.0, 8.0, 1.5), (72, 66, 68), 0.0),
            (box(-6.0, 0, -9.75, 6.0, 8.0, 1.5), (72, 66, 68), 0.0),
            (box(6.0, 0, -9.75, 6.0, 8.0, 1.5), (72, 66, 68), 0.0),
            (cone(-5.0, 0, -4.0, 0.9, 2.6, 6), stalag, 0.0),
            (cone(4.5, 0, -5.0, 0.8, 2.2, 6), stalag, 0.0),
            (cone(-6.0, 0, 3.0, 1.0, 3.0, 6), stalag, 0.0),
            (cone(5.0, 0, 4.0, 0.7, 1.8, 6), stalag, 0.0),
            (sphere(0.0, 1.4, 6.0, 1.0, 1.2, sub=1), (110, 200, 255), 2.0),
        ])

    # ------------------------------------------------------------ storage
    def put(self, x, z, arrs):
        key = (int(math.floor(x / CHUNK)), int(math.floor(z / CHUNK)))
        self._chunks.setdefault(key, []).append(arrs)

    def put_detail(self, x, z, arrs):
        key = (int(math.floor(x / CHUNK)), int(math.floor(z / CHUNK)))
        self._detail.setdefault(key, []).append(arrs)

    def gy(self, x, z):
        return float(ground_h(x, z))

    def put_at(self, proto, x, z, yaw=0.0, s=1.0, color=None, detail=False):
        """Place a prototype so it sits on the ground at (x, z)."""
        arrs = proto.place(x, self.gy(x, z), z, yaw, s, color)
        if detail:
            self.put_detail(x, z, arrs)
        else:
            self.put(x, z, arrs)

    @staticmethod
    def _finish(chunks):
        data, mins, maxs = ([], [], [])
        for key in chunks:
            parts = chunks[key]
            tri = np.concatenate([p[0] for p in parts])
            nrm = np.concatenate([p[1] for p in parts])
            col = np.concatenate([p[2] for p in parts])
            bias = np.concatenate([p[3] for p in parts])
            data.append((tri, nrm, tri.mean(axis=1), col, bias))
            flat = tri.reshape(-1, 3)
            mins.append(flat.min(axis=0))
            maxs.append(flat.max(axis=0))
        if not data:
            return ([], np.zeros((0, 3)), np.zeros((0, 3)))
        return (data, np.array(mins), np.array(maxs))

    def finish(self):
        self.chunk_data, self.bmin, self.bmax = self._finish(self._chunks)
        self.detail_data, self.dmin, self.dmax = self._finish(self._detail)
        self.terrain_data, self.tmin, self.tmax = self._finish(self._terrain)
        self._chunks = None
        self._detail = None
        self._terrain = None

    # ------------------------------------------------------------ colliders
    def add_collider(self, x0, x1, z0, z1, top):
        for i in range(int(math.floor((x0 - 2) / CELL)), int(math.floor((x1 + 2) / CELL)) + 1):
            for j in range(int(math.floor((z0 - 2) / CELL)), int(math.floor((z1 + 2) / CELL)) + 1):
                self.grid.setdefault((i, j), []).append((x0, x1, z0, z1, top))

    def add_local_collider(self, x, z, yaw, lx0, lx1, lz0, lz1, top):
        pts = [to_world(x, z, yaw, lx, lz) for lx in (lx0, lx1) for lz in (lz0, lz1)]
        xs = [p[0] for p in pts]
        zs = [p[1] for p in pts]
        self.add_collider(min(xs), max(xs), min(zs), max(zs), top)

    def rect_world(self, x, z, yaw, lx0, lx1, lz0, lz1, s):
        pts = [to_world(x, z, yaw, lx * s, lz * s) for lx in (lx0, lx1) for lz in (lz0, lz1)]
        xs = [p[0] for p in pts]
        zs = [p[1] for p in pts]
        return (min(xs), max(xs), min(zs), max(zs))

    def near(self, px, pz):
        return self.grid.get((int(math.floor(px / CELL)), int(math.floor(pz / CELL))), ())

    def collider_hit(self, x, z, m):
        for x0, x1, z0, z1, top in self.near(x, z):
            if x0 - m < x < x1 + m and z0 - m < z < z1 + m:
                return True
        return False

    def near_cave(self, x, z, r):
        return any(math.hypot(x - cv['mx'], z - cv['mz']) < r for cv in self.caves)

    # ------------------------------------------------------------ terrain
    def build_terrain(self):
        """Hills and mountains as triangles. Flat ground is left to the ground shader."""
        n = TERRAIN_N
        xs = np.linspace(-MAP_HALF, MAP_HALF, n + 1)
        X, Z = np.meshgrid(xs, xs)
        Hg = ground_h(X, Z)
        ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
        ii = ii.ravel()
        jj = jj.ravel()

        def vert(a, b):
            return np.stack([X[a, b], Hg[a, b], Z[a, b]], axis=1)
        p00 = vert(ii, jj)
        p01 = vert(ii, jj + 1)
        p10 = vert(ii + 1, jj)
        p11 = vert(ii + 1, jj + 1)
        tris = np.concatenate([np.stack([p00, p01, p11], axis=1), np.stack([p00, p11, p10], axis=1)])
        tris = tris[tris[:, :, 1].max(axis=1) > 0.05]
        if len(tris) == 0:
            return
        nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        ln = np.linalg.norm(nrm, axis=1)
        ok = ln > 1e-9
        tris = tris[ok]
        nrm = nrm[ok] / ln[ok][:, None]
        nrm[nrm[:, 1] < 0] *= -1
        cent = tris.mean(axis=1)
        hm = tris[:, :, 1].mean(axis=1)
        rock = smoothstep01((0.9 - nrm[:, 1]) / 0.25)
        snow = smoothstep01((hm - 125.0) / 30.0)
        col = GRASS_RGB[None, :] * (1 - rock)[:, None] + ROCK_RGB[None, :] * rock[:, None]
        col = col * (1 - snow)[:, None] + SNOW_RGB[None, :] * snow[:, None]
        col = col * (0.93 + 0.12 * np.sin(cent[:, 0] * 0.05) * np.cos(cent[:, 2] * 0.04))[:, None]
        col = np.clip(col, 0, 255)
        kx = np.floor(cent[:, 0] / CHUNK).astype(int)
        kz = np.floor(cent[:, 2] / CHUNK).astype(int)
        code = kx * 4096 + kz
        order = np.argsort(code, kind='stable')
        uniq, starts = np.unique(code[order], return_index=True)
        bounds = list(starts) + [len(order)]
        for k in range(len(uniq)):
            idx = order[bounds[k]:bounds[k + 1]]
            key = (int(kx[idx[0]]), int(kz[idx[0]]))
            self._terrain.setdefault(key, []).append((tris[idx], nrm[idx], col[idx], np.zeros(len(idx))))

    # ------------------------------------------------------------ visibility
    @staticmethod
    def _pick(cam, data, bmin, bmax, limit):
        if len(data) == 0:
            return []
        d = np.maximum(np.maximum(bmin - cam, cam - bmax), 0)
        dist = np.hypot(d[:, 0], d[:, 2])
        return [data[i] for i in np.nonzero(dist < limit)[0]]

    def visible(self, cam, player_pos=None):
        picked = self._pick(cam, self.chunk_data, self.bmin, self.bmax, CULL_DIST)
        picked += self._pick(cam, self.detail_data, self.dmin, self.dmax, DETAIL_DIST)
        picked += self._pick(cam, self.terrain_data, self.tmin, self.tmax, TERRAIN_CULL)
        parts = [[p[j] for p in picked] for j in range(5)]
        for hx, hz, yaw, scale, tri, nrm, col, bias in self.roof_data:
            if math.hypot(hx - cam[0], hz - cam[2]) > CULL_DIST + 20:
                continue
            inside = False
            if player_pos is not None:
                dx, dz = (player_pos[0] - hx, player_pos[2] - hz)
                c, sn = (math.cos(yaw), math.sin(yaw))
                local_x = (c * dx - sn * dz) / max(scale, 1e-06)
                local_z = (sn * dx + c * dz) / max(scale, 1e-06)
                inside = abs(local_x) < 8.5 and abs(local_z) < 5.5
            if not inside:
                parts[0].append(tri)
                parts[1].append(nrm)
                parts[2].append(tri.mean(axis=1))
                parts[3].append(col)
                parts[4].append(bias)
        if len(parts[0]) == 0:
            return None
        return tuple((np.concatenate(group) for group in parts))

    # ------------------------------------------------------------ buildings
    def add_house(self, x, z, yaw, s, wall, roof, door):
        colors = {'wall': wall, 'roof': roof, 'door': door}
        base = self.gy(x, z)
        for proto, role in self.house_parts:
            placed = proto.place(x, base, z, yaw, s, colors.get(role))
            if role == 'roof':
                rt, rn, rc, rb = placed
                self.roof_data.append((x, z, yaw, s, rt, rn, rc, rb))
            else:
                self.put(x, z, placed)
        for lx0, lx1, lz0, lz1 in HOUSE_RECTS:
            self.add_local_collider(x, z, yaw, lx0 * s, lx1 * s, lz0 * s, lz1 * s, base + 10.0 * s)
        self.house_dots.append((x, z))

    def add_cabin(self, x, z, yaw, base):
        for proto, role in self.cabin_parts:
            self.put(x, z, proto.place(x, base, z, yaw))
        for lx0, lx1, lz0, lz1 in CABIN_RECTS:
            self.add_local_collider(x, z, yaw, lx0, lx1, lz0, lz1, base + 4.5)
        self.cabin_dots.append((x, z))

    def add_water_tower(self, x, z):
        parts = []
        for sx in (-3, 3):
            for sz in (-3, 3):
                parts.append((box(sx, 0, sz, 0.9, 15, 0.9), (90, 90, 96), 0.0))
        parts += [(box(0, 14.4, 0, 7.5, 0.6, 7.5), (80, 80, 86), 0.5), (cylinder(0, 15, 0, 5.2, 7, 10), (196, 70, 58), 0.0), (cone(0, 22, 0, 5.8, 3.5, 10), (90, 90, 96), 0.5)]
        base = self.gy(x, z)
        self.put(x, z, Proto(parts).place(x, base, z))
        self.add_collider(x - 3.6, x + 3.6, z - 3.6, z + 3.6, 99.0)
        self.landmarks.append((x, z))

    def add_clock_tower(self, x, z):
        # Hollow tower shell with a clear front entrance.
        parts = [
            (box(0, -0.05, 0, 5.55, 0.25, 5.55), (155, 145, 132), 0.0),
            (box(0, 0, 2.82, 6.0, 26.0, 0.36), (200, 180, 150), 0.0),
            (box(-2.82, 0, 0, 0.36, 26.0, 6.0), (200, 180, 150), 0.0),
            (box(2.82, 0, 0, 0.36, 26.0, 6.0), (200, 180, 150), 0.0),
            (box(-2.1, 0, -2.82, 1.8, 22.0, 0.36), (200, 180, 150), 0.0),
            (box(2.1, 0, -2.82, 1.8, 22.0, 0.36), (200, 180, 150), 0.0),
            (box(0, 22.0, -2.82, 2.4, 4.0, 0.36), (200, 180, 150), 0.0),
            (pyramid(0, 26, 0, 3.8, 8), (150, 52, 46), 0.5),
        ]
        # Clock faces and hands on all four sides.
        for side in (-1, 1):
            parts.extend([
                (box(0, 19.0, side * 3.04, 2.45, 2.45, 0.12), (245, 240, 220), 2.0),
                (box(0, 19.55, side * 3.12, 0.12, 1.0, 0.08), (45, 45, 48), 3.0),
                (box(0.35, 19.0, side * 3.12, 0.8, 0.12, 0.08), (45, 45, 48), 3.0),
                (box(side * 3.04, 19.0, 0, 0.12, 2.45, 2.45), (245, 240, 220), 2.0),
                (box(side * 3.12, 19.55, 0, 0.08, 1.0, 0.12), (45, 45, 48), 3.0),
                (box(side * 3.12, 19.0, 0.35, 0.08, 0.12, 0.8), (45, 45, 48), 3.0),
            ])
        # Decorative spiral staircase inside the tower.
        stairs = []
        for i in range(28):
            side, step = divmod(i, 7)
            offset = -1.65 + step * 0.55
            if side == 0: sx, sz = offset, -1.65
            elif side == 1: sx, sz = 1.65, offset
            elif side == 2: sx, sz = -offset, 1.65
            else: sx, sz = -1.65, -offset
            sy = i * 0.72
            parts.append((box(sx, sy, sz, 1.25, 0.22, 1.25), (165, 155, 142), 0.0))
            stairs.append((sx, sz, sy + 0.22))
        base = self.gy(x, z)
        self.put(x, z, Proto(parts).place(x, base, z))
        # Collision follows the walls and deliberately leaves the doorway open.
        self.add_collider(x - 3.0, x + 3.0, z + 2.64, z + 3.0, base + 26.0)
        self.add_collider(x - 3.0, x - 2.64, z - 3.0, z + 3.0, base + 26.0)
        self.add_collider(x + 2.64, x + 3.0, z - 3.0, z + 3.0, base + 26.0)
        self.add_collider(x - 3.0, x - 1.2, z - 3.0, z - 2.64, base + 22.0)
        self.add_collider(x + 1.2, x + 3.0, z - 3.0, z - 2.64, base + 22.0)
        for sx, sz, top in stairs:
            self.add_collider(x + sx - 0.62, x + sx + 0.62, z + sz - 0.62, z + sz + 0.62, base + top)
        self.landmarks.append((x, z))

    def add_fountain(self, x, z):
        base = self.gy(x, z)
        self.put(x, z, self.fountain.place(x, base, z))
        self.add_collider(x - 3.4, x + 3.4, z - 3.4, z + 3.4, base + 0.4)
        self.landmarks.append((x, z))

    def add_parked_car(self, axis, c, side, a, rnd):
        """Record a parked car. Cars are created in the Game part, so only the spot is stored here."""
        off = ROAD_W / 2 + SIDEWALK_W + 1.4
        lat = c + side * off
        if axis == 'z':
            x, z = lat, a
            heading = rnd.choice([0.0, math.pi])
        else:
            x, z = a, lat
            heading = rnd.choice([math.pi / 2, -math.pi / 2])
        if self.collider_hit(x, z, 2.5) or self.gy(x, z) > 1.0:
            return
        self.car_spots.append((x, z, heading, rnd.randrange(len(CAR_COLORS))))

    def build_towns(self, rnd):
        for axis, c, a0, a1, w in ROADS:
            along = a0 + 45.0
            while along < a1 - 45.0:
                for side in (-1, 1):
                    if rnd.random() < 0.3:
                        continue
                    s = rnd.uniform(0.8, 1.15)
                    off = w / 2 + SIDEWALK_W + 9.0 + 7.5 * s + rnd.uniform(0, 5)
                    jitter = rnd.uniform(-6, 6)
                    if axis == 'z':
                        x, z = (c + side * off, along + jitter)
                        yaw = math.pi / 2 if side > 0 else -math.pi / 2
                    else:
                        x, z = (along + jitter, c + side * off)
                        yaw = 0.0 if side > 0 else math.pi
                    if -34 < x < 34 and -75 < z < 90:
                        continue
                    x0, x1, z0, z1 = self.rect_world(x, z, yaw, -11, 11, -10, 8, s)
                    if rect_hits_road(x0, x1, z0, z1, 2.0):
                        continue
                    if pond_hit(x, z, 18.0) or self.collider_hit(x, z, 14.0):
                        continue
                    self.add_house(x, z, yaw, s, rnd.choice(WALLS), rnd.choice(ROOFS), rnd.choice(DOORS))
                    self.house_meta.append((x, z, yaw, s))
                    for lx in (-6.0, 6.0):
                        bx, bz = to_world(x, z, yaw, lx * s, -9.6 * s)
                        self.put_at(self.bush_lo, bx, bz, 0.0, s)
                    for _ in range(5):
                        lx = rnd.choice([-1, 1]) * rnd.uniform(3.0, 9.0)
                        lz = rnd.uniform(-12.0, -10.2)
                        fx, fz = to_world(x, z, yaw, lx * s, lz * s)
                        self.put_at(self.flower, fx, fz, color=rnd.choice(FLOWER_COLORS), detail=True)
                    if rnd.random() < 0.4:
                        self.add_parked_car(axis, c, side, along + jitter + rnd.uniform(-4, 4), rnd)
                along += rnd.uniform(42, 56)

    def build_town_details(self, rnd):
        for x, z, yaw, s in self.house_meta:
            def wp(lx, lz, x=x, z=z, yaw=yaw, s=s):
                return to_world(x, z, yaw, lx * s, lz * s)
            if rnd.random() < 0.5:
                fx, fz = wp(0.0, -12.6)
                self.put_at(self.fence, fx, fz, yaw, s, detail=True)
            for k in range(4):
                px, pz = wp(rnd.uniform(-0.6, 0.6), -10.8 - k * 1.5)
                self.put_at(self.stone, px, pz, yaw, s, detail=True)
            if rnd.random() < 0.3:
                bx, bz = wp(rnd.choice([-7.5, 7.5]), -15.0)
                self.put_at(self.bench, bx, bz, yaw, s, detail=True)
            if rnd.random() < 0.45:
                bx, bz = wp(rnd.choice([-9.2, 9.2]), -11.0)
                self.put_at(self.bin, bx, bz, yaw, s, detail=True)

    def build_cabins(self, rnd, count=8):
        """Log cabins on gentle, elevated ground (hills and mountain slopes)."""
        placed = 0
        tries = 0
        while placed < count and tries < 4000:
            tries += 1
            x = rnd.uniform(-MAP_HALF + 90.0, MAP_HALF - 90.0)
            z = rnd.uniform(-MAP_HALF + 90.0, MAP_HALF - 90.0)
            base = self.gy(x, z)
            if base < 6.0 or base > 110.0:
                continue
            if any(abs(self.gy(x + dx, z + dz) - base) > 1.2 for dx, dz in ((5, 0), (-5, 0), (0, 4), (0, -4))):
                continue
            if self.collider_hit(x, z, 6.0) or any(math.hypot(x - cx, z - cz) < 120.0 for cx, cz in self.cabin_dots):
                continue
            self.add_cabin(x, z, rnd.uniform(0.0, 2 * math.pi), base)
            placed += 1

    def build_caves(self):
        """Each cave is a dark mouth in a mountain. Walking in takes you to a small rock room."""
        for i, (px, pz, dx, dz) in enumerate(CAVE_MOUTHS):
            yaw = math.atan2(dx, dz)
            base = self.gy(px, pz)
            self.put(px, pz, self.cave_facade.place(px, base, pz, yaw))
            for lx0, lx1 in ((-4.0, -2.4), (2.4, 4.0)):
                self.add_local_collider(px, pz, yaw, lx0, lx1, -0.8, 0.8, base + 7.0)
            ix = 2400.0 + 200.0 * i
            iz = 2400.0
            self.put(ix, iz, self.room.place(ix, 0.0, iz))
            for x0, x1, z0, z1 in ((-10.5, -9.0, -10.5, 10.5), (9.0, 10.5, -10.5, 10.5), (-10.5, 10.5, 9.0, 10.5), (-9.0, -3.0, -10.5, -9.0), (3.0, 9.0, -10.5, -9.0)):
                self.add_collider(ix + x0, ix + x1, iz + z0, iz + z1, 8.0)
            self.caves.append({'mx': px, 'mz': pz, 'dx': dx, 'dz': dz, 'ix': ix, 'iz': iz})

    def build_lamps(self):
        for idx, (axis, c, a0, a1, w) in enumerate(ROADS):
            along = a0 + 35.0
            off = w / 2 + SIDEWALK_W + 0.8
            while along < a1 - 20.0:
                for side in (-1, 1):
                    x, z = (c + side * off, along) if axis == 'z' else (along, c + side * off)
                    if self._on_other_road(x, z, idx) or pond_hit(x, z, 3.0) or self.collider_hit(x, z, 2.0):
                        continue
                    self.put_at(self.lamp, x, z)
                    self.lamp_lights.append((x, self.gy(x, z) + 7.0, z))
                along += 60.0

    @staticmethod
    def _on_other_road(x, z, idx):
        for j, (ax2, c2, b0, b1, w2) in enumerate(ROADS):
            if j == idx:
                continue
            across = x - c2 if ax2 == 'z' else z - c2
            al = z if ax2 == 'z' else x
            if abs(across) < w2 / 2 + SIDEWALK_W + 4.0 and b0 - 4.0 < al < b1 + 4.0:
                return True
        return False

    def build_road_markings(self):
        for idx, (axis, c, a0, a1, w) in enumerate(ROADS):
            along = a0 + 12.0
            while along < a1 - 12.0:
                if axis == 'z':
                    x, z, yaw = c, along, 0.0
                else:
                    x, z, yaw = along, c, math.pi / 2
                if not (-34 < x < 34 and -80 < z < 90) and not self._on_other_road(x, z, idx) and not pond_hit(x, z, 2.0):
                    self.put_at(self.dash, x, z, yaw, detail=True)
                along += 8.0

    # ------------------------------------------------------------ nature
    def build_forests(self, rnd):
        n_chunks = int(MAP_HALF // CHUNK) + 1
        for i in range(-n_chunks, n_chunks):
            for j in range(-n_chunks, n_chunks):
                for _ in range(16):
                    x = (i + rnd.random()) * CHUNK
                    z = (j + rnd.random()) * CHUNK
                    if abs(x) > MAP_HALF - 6 or abs(z) > MAP_HALF - 6:
                        continue
                    if rnd.random() > forest_density(x, z):
                        continue
                    if -32 < x < 32 and -75 < z < 85:
                        continue
                    if road_hit(x, z, 4.0) or pond_hit(x, z, 6.0) or self.collider_hit(x, z, 3.5):
                        continue
                    if self.gy(x, z) > TREE_LINE or self.near_cave(x, z, 12.0):
                        continue
                    s = rnd.uniform(0.8, 1.4)
                    g = rnd.uniform(0.85, 1.15)
                    yaw = rnd.uniform(0, 6.28)
                    kind = rnd.random()
                    if kind < 0.45:
                        pick = rnd.random()
                        if pick < 0.12:
                            col = (200 * g, 150 * g, 45 * g)
                        elif pick < 0.2:
                            col = (205 * g, 95 * g, 40 * g)
                        else:
                            col = (44 * g, 142 * g, 52 * g)
                        self.put_at(self.round_trunk, x, z, yaw, s)
                        self.put_at(self.round_leaf, x, z, yaw, s, col)
                    elif kind < 0.75:
                        col = (34 * g, 112 * g, 58 * g)
                        self.put_at(self.pine_trunk, x, z, yaw, s)
                        self.put_at(self.pine_leaf, x, z, yaw, s, col)
                    else:
                        col = (140 * g, 185 * g, 70 * g)
                        self.put_at(self.birch_trunk, x, z, yaw, s)
                        self.put_at(self.birch_leaf, x, z, yaw, s, col)
                    self.add_collider(x - 1.0, x + 1.0, z - 1.0, z + 1.0, 99.0)
                    self.tree_count += 1

    def build_rocks(self, rnd):
        placed = 0
        tries = 0
        while placed < 600 and tries < 6000:
            tries += 1
            x = rnd.uniform(-MAP_HALF + 8, MAP_HALF - 8)
            z = rnd.uniform(-MAP_HALF + 8, MAP_HALF - 8)
            if -32 < x < 32 and -75 < z < 85:
                continue
            if road_hit(x, z, 3.0) or pond_hit(x, z, 0.0) or self.collider_hit(x, z, 3.0) or self.near_cave(x, z, 10.0):
                continue
            s = rnd.uniform(0.7, 2.8)
            g = rnd.uniform(0.8, 1.15)
            base = self.gy(x, z)
            self.put_at(self.rock, x, z, rnd.uniform(0, 6.28), s, (125 * g, 125 * g, 130 * g))
            if s > 1.4:
                r = s * 0.8
                self.add_collider(x - r, x + r, z - r, z + r, base + s)
            placed += 1

    def build_pond_life(self, rnd):
        for cx, cz, pr in PONDS:
            for _ in range(int(pr * 0.4)):
                a = rnd.uniform(0, 2 * math.pi)
                d = rnd.uniform(0, pr * 0.8)
                x = cx + math.cos(a) * d
                z = cz + math.sin(a) * d
                col = (rnd.uniform(50, 80), rnd.uniform(125, 160), rnd.uniform(55, 75))
                self.put_at(self.lily, x, z, rnd.uniform(0, 6.28), rnd.uniform(0.8, 1.3), col, detail=True)
            for _ in range(int(pr * 0.9)):
                a = rnd.uniform(0, 2 * math.pi)
                d = pr + rnd.uniform(0.5, 2.6)
                x = cx + math.cos(a) * d
                z = cz + math.sin(a) * d
                if road_hit(x, z, 1.0) or self.collider_hit(x, z, 1.0):
                    continue
                self.put_at(self.reed, x, z, rnd.uniform(0, 6.28), rnd.uniform(0.8, 1.25), detail=True)
            if rnd.random() < 0.7:
                a = rnd.uniform(0, 2 * math.pi)
                d = pr - 4.0
                x = cx + math.cos(a) * d
                z = cz + math.sin(a) * d
                self.put_at(self.dock, x, z, math.atan2(math.cos(a), math.sin(a)))

    def build_meadows(self, rnd):
        n = int(MAP_HALF // MEADOW_CELL)
        for i in range(-n, n):
            for j in range(-n, n):
                x = (i + rnd.random()) * MEADOW_CELL
                z = (j + rnd.random()) * MEADOW_CELL
                if abs(x) > MAP_HALF - 8 or abs(z) > MAP_HALF - 8:
                    continue
                if -40 < x < 40 and -85 < z < 95:
                    continue
                if road_hit(x, z, 3.0) or pond_hit(x, z, 2.5) or self.collider_hit(x, z, 2.5):
                    continue
                if self.gy(x, z) > TREE_LINE:
                    continue
                dens = forest_density(x, z)
                if rnd.random() > 0.6 - 0.3 * dens:
                    continue
                yaw = rnd.uniform(0, 6.28)
                if rnd.random() < 0.28:
                    self.put_at(self.flower_patch, x, z, yaw, 1.0, rnd.choice(FLOWER_COLORS), detail=True)
                else:
                    self.put_at(self.grass_patch, x, z, yaw, rnd.uniform(0.8, 1.3), detail=True)
                    # =====================================================================
#  PART 3 of 4: renderer, ground shading, rat model, engine mode,
#  multiplayer and minimap.
#  Paste this directly under Part 2.
#  Part 4 adds the car driving, the Game class and the main loop.
# =====================================================================


def load_texture(name, fallback_color, gain=1.0):
    path = find_asset(name)
    if path:
        try:
            surf = pygame.image.load(path).convert()
            small_surf = pygame.transform.smoothscale(surf, (max(1, surf.get_width() // 8), max(1, surf.get_height() // 8)))
            full = pygame.surfarray.array3d(surf).swapaxes(0, 1).astype(np.float32)
            small = pygame.surfarray.array3d(small_surf).swapaxes(0, 1).astype(np.float32)
        except Exception as exc:
            print('Could not load texture:', name, exc)
            full = None
            small = None
    else:
        full = None
        small = None
    if full is None:
        print('Texture not found:', name, '- using fallback color.')
        rng = np.random.default_rng(1)
        noise = rng.uniform(0.85, 1.15, (64, 64, 1))
        full = (np.array(fallback_color, np.float32) * noise).astype(np.float32)
        small = np.tile(np.array(fallback_color, np.float32), (8, 8, 1))
    return (np.clip(full * gain, 0, 255), np.clip(small * gain, 0, 255))


def sample(tex, u, v, dist):
    full, small = tex
    fh, fw = full.shape[:2]
    sh, sw = small.shape[:2]
    iu = np.floor(u * fw).astype(np.int64) % fw
    iv = np.floor(v * fh).astype(np.int64) % fh
    c0 = full[iv, iu]
    ju = np.floor(u * sw).astype(np.int64) % sw
    jv = np.floor(v * sh).astype(np.int64) % sh
    c1 = small[jv, ju]
    m = np.clip((dist - 12.0) / 35.0, 0, 1)[..., None].astype(np.float32)
    return c0 * (1 - m) + c1 * m


class Ground:
    """Paints the flat ground plane (y = 0) as a background. Hills and mountains are drawn on top as triangles."""

    def __init__(self):
        self.grass = load_texture(GRASS_FILE, (70, 120, 50), gain=1.3)
        self.road = load_texture(ROAD_FILE, (80, 80, 88), gain=1.15)
        self.sidewalk = np.array((196, 196, 190), np.float32)
        self.pad = np.array((150, 150, 155), np.float32)
        self.water = np.array((58, 112, 172), np.float32)
        self.sand = np.array((214, 198, 152), np.float32)
        self._grids = {}

    def grid(self, scale):
        if scale not in self._grids:
            gw, gh = (-(-W // scale), -(-H // scale))
            gx = (((np.arange(gw) + 0.5) * scale - HW) / FOCAL).astype(np.float32)
            gy = (-((np.arange(gh) + 0.5) * scale - HH) / FOCAL).astype(np.float32)
            self._grids[scale] = (gw, gh, gx, gy)
        return self._grids[scale]

    def render(self, screen, cam, M, horizon_y, scale=GROUND_SCALE, t=0.0):
        gw, gh, gxs, gys = self.grid(scale)
        row0 = int(max(0, min(gh, horizon_y / scale - 2)))
        if row0 >= gh:
            return
        n = gh - row0
        gx = gxs[None, :]
        gy = gys[row0:, None]
        r, u, f = M.astype(np.float32)
        dx = r[0] * gx + u[0] * gy + f[0]
        dy = r[1] * gx + u[1] * gy + f[1]
        dz = r[2] * gx + u[2] * gy + f[2]
        below = dy < -0.0001
        tt = np.where(below, -cam[1] / np.minimum(dy, -0.0001), 100000.0).astype(np.float32)
        X = cam[0] + dx * tt
        Z = cam[2] + dz * tt
        dist = tt * np.sqrt(1 + gx * gx + gy * gy)
        col = sample(self.grass, X / GRASS_TILE, Z / GRASS_TILE, dist)
        mott = (1.0 + 0.1 * np.sin(X * 0.021 + 1.3) * np.sin(Z * 0.017) + 0.07 * np.sin((X + Z) * 0.009 + 2.0)).astype(np.float32)
        col *= mott[..., None]
        reach = FOG_END + 20.0
        active = []
        for axis, c, a0, a1, w in ROADS:
            c_across = cam[0] - c if axis == 'z' else cam[2] - c
            c_along = cam[2] if axis == 'z' else cam[0]
            if abs(c_across) > reach + w / 2 + SIDEWALK_W:
                continue
            if c_along < a0 - reach or c_along > a1 + reach:
                continue
            active.append((axis, c, a0, a1, w))
        bands = []
        for axis, c, a0, a1, w in active:
            if axis == 'z':
                across, along = (X - c, Z)
            else:
                across, along = (Z - c, X)
            ok = (along > a0) & (along < a1)
            aa = np.abs(across)
            bands.append((across, along, aa, ok, w))
            col[ok & (aa >= w / 2) & (aa < w / 2 + SIDEWALK_W)] = self.sidewalk
        for across, along, aa, ok, w in bands:
            rm = ok & (aa < w / 2)
            if rm.any():
                col[rm] = sample(self.road, (across[rm] + w / 2) / w, along[rm] / ROAD_TILE_LEN, dist[rm])
        if abs(cam[0]) < reach and abs(cam[2] - 26) < reach:
            col[(np.abs(X) < 7) & (Z > 22) & (Z < ROAD_END_Z)] = self.pad
        for cx, cz, pr in PONDS:
            if math.hypot(cam[0] - cx, cam[2] - cz) > pr + reach:
                continue
            d2 = (X - cx) ** 2 + (Z - cz) ** 2
            shore = d2 < (pr + 4.0) ** 2
            if shore.any():
                col[shore] = self.sand
                lake = d2 < pr * pr
                ripple = (7.0 * np.sin(X * 0.45 + t * 1.6) * np.sin(Z * 0.38 + t * 1.1)).astype(np.float32)
                depth_t = np.clip(1.0 - d2 / (pr * pr), 0.0, 1.0).astype(np.float32)
                lake_col = self.water * (0.72 + 0.4 * depth_t)[..., None] + ripple[..., None]
                col[lake] = lake_col[lake]
        mix = np.clip((dist - FOG_START) / (FOG_END - FOG_START), 0, 1)[..., None]
        mix = np.where(below[..., None], mix, 1.0)
        col = col * (1 - mix) + FOG_COL * mix
        out = np.clip(col, 0, 255).astype(np.uint8)
        small = pygame.Surface((gw, n))
        pygame.surfarray.blit_array(small, np.ascontiguousarray(out.swapaxes(0, 1)))
        big = pygame.transform.smoothscale(small, (gw * scale, n * scale))
        screen.blit(big, (0, row0 * scale))


class PlayerModel:
    """The built-in rat, used if rartdd.obj can't be found."""

    def __init__(self):
        self.parts = []

        def add(mesh, color):
            tri, n = mesh_tris(mesh)
            self.parts.append((tri, n, np.array(color, float)))
        add(sphere(0, 0.85, 0, 0.85, 0.75), (125, 91, 66))
        add(sphere(0, 1.35, 0.62, 0.58), (145, 108, 79))
        add(sphere(-0.34, 1.18, 0.95, 0.28), (165, 125, 92))
        add(sphere(0.34, 1.18, 0.95, 0.28), (165, 125, 92))
        add(sphere(-0.38, 1.85, 0.48, 0.27, 1.3), (105, 70, 62))
        add(sphere(0.38, 1.85, 0.48, 0.27, 1.3), (105, 70, 62))
        add(sphere(-0.38, 1.87, 0.67, 0.16), (205, 125, 130))
        add(sphere(0.38, 1.87, 0.67, 0.16), (205, 125, 130))
        add(sphere(0, 1.12, 1.12, 0.27), (190, 150, 133))
        add(sphere(0, 1.17, 1.36, 0.105), (230, 120, 140))
        add(sphere(-0.25, 1.48, 1.03, 0.105), (20, 15, 15))
        add(sphere(0.25, 1.48, 1.03, 0.105), (20, 15, 15))
        add(sphere(-0.28, 1.52, 1.11, 0.035), (255, 255, 255))
        add(sphere(0.22, 1.52, 1.11, 0.035), (255, 255, 255))
        for x in (-0.48, 0.48):
            add(sphere(x, 0.18, 0.35, 0.25, 0.55), (95, 65, 53))
            add(sphere(x, 0.18, -0.35, 0.25, 0.55), (95, 65, 53))
        for i in range(8):
            z = -0.65 - i * 0.22
            x = math.sin(i * 0.45) * 0.12
            add(sphere(x, 0.55 - i * 0.025, z, 0.105 - i * 0.008), (165, 105, 105))

    def build(self, pos, yaw, swing):
        tris = []
        nrms = []
        cols = []
        biases = []
        R = tf.rotation_matrix(yaw, [0, 1, 0])[:3, :3]
        for tri, n, col in self.parts:
            tris.append(tri @ R.T + pos)
            nrms.append(n @ R.T)
            cols.append(np.tile(col, (len(tri), 1)))
            biases.append(np.zeros(len(tri)))
        return (np.concatenate(tris), np.concatenate(nrms), np.concatenate(cols), np.concatenate(biases))


class EngineScene:
    """Sandbox props you can spawn, push around and save. Props rest on the terrain."""
    COLORS = [(150, 150, 160), (180, 80, 60), (60, 130, 210), (70, 170, 90), (220, 180, 65), (120, 90, 160)]

    def __init__(self):
        self.objects = []
        self.selected = -1
        self.playing = True

    def spawn(self, kind, pos):
        color = self.COLORS[(kind - 1) % len(self.COLORS)]
        if kind == 1:
            mesh = trimesh.creation.box(extents=(2, 2, 2))
            name = 'Crate'
        elif kind == 2:
            mesh = trimesh.creation.cylinder(radius=0.8, height=2, sections=12)
            mesh.apply_transform(tf.rotation_matrix(-math.pi / 2, [1, 0, 0]))
            name = 'Barrel'
        elif kind == 3:
            mesh = trimesh.creation.icosphere(subdivisions=2, radius=1)
            name = 'Ball'
        elif kind == 4:
            mesh = trimesh.creation.cone(radius=0.9, height=2, sections=12)
            mesh.apply_transform(tf.rotation_matrix(-math.pi / 2, [1, 0, 0]))
            name = 'Cone'
        elif kind == 5:
            mesh = trimesh.creation.box(extents=(1, 4, 1))
            name = 'Pillar'
        else:
            mesh = trimesh.creation.box(extents=(3, 0.5, 3))
            name = 'Platform'
        self.objects.append({'name': name, 'mesh': mesh, 'pos': np.array(pos, float), 'color': color, 'yaw': 0.0, 'velocity': np.zeros(3, float), 'physics': True})
        self.selected = len(self.objects) - 1

    def select_next(self):
        if not self.objects:
            self.selected = -1
            return
        self.selected = (self.selected + 1) % len(self.objects)

    def delete_selected(self):
        if 0 <= self.selected < len(self.objects):
            self.objects.pop(self.selected)
            if self.objects:
                self.selected = min(self.selected, len(self.objects) - 1)
            else:
                self.selected = -1

    def duplicate_selected(self):
        if not 0 <= self.selected < len(self.objects):
            return
        old = self.objects[self.selected]
        new = {'name': old['name'] + ' Copy', 'mesh': old['mesh'].copy(), 'pos': old['pos'].copy() + np.array([2.0, 0, 0]), 'color': old['color'], 'yaw': old['yaw'], 'velocity': np.zeros(3, float), 'physics': old.get('physics', True)}
        self.objects.append(new)
        self.selected = len(self.objects) - 1

    def save(self):
        data = []
        for obj in self.objects:
            data.append({'name': obj['name'], 'pos': obj['pos'].tolist(), 'color': list(obj['color']), 'yaw': obj['yaw'], 'extents': obj['mesh'].extents.tolist(), 'physics': obj.get('physics', True)})
        with open('lero_scene.json', 'w') as f:
            json.dump(data, f, indent=2)
        print('Saved scene to lero_scene.json')

    def load(self):
        if not os.path.isfile('lero_scene.json'):
            print('No lero_scene.json found.')
            return
        with open('lero_scene.json', 'r') as f:
            data = json.load(f)
        self.objects.clear()
        for item in data:
            ext = item.get('extents', [2, 2, 2])
            mesh = trimesh.creation.box(extents=ext)
            self.objects.append({'name': item.get('name', 'Object'), 'mesh': mesh, 'pos': np.array(item['pos'], float), 'color': tuple(item['color']), 'yaw': float(item.get('yaw', 0)), 'velocity': np.zeros(3, float), 'physics': bool(item.get('physics', True))})
        self.selected = len(self.objects) - 1
        print('Loaded scene.')

    def update(self, dt, keys):
        if self.playing:
            gravity = 22.0
            for obj in self.objects:
                if not obj.get('physics', True):
                    continue
                velocity = obj['velocity']
                velocity[1] -= gravity * dt
                obj['pos'] += velocity * dt
                half_y = float(obj['mesh'].extents[1]) * 0.5
                floor = float(ground_h(obj['pos'][0], obj['pos'][2]))
                if obj['pos'][1] < floor + half_y:
                    obj['pos'][1] = floor + half_y
                    velocity[1] = -velocity[1] * 0.16 if abs(velocity[1]) > 1.2 else 0.0
                    velocity[0] *= 0.88
                    velocity[2] *= 0.88
            for i, a in enumerate(self.objects):
                ea = np.asarray(a['mesh'].extents, float)
                ca, sa = (abs(math.cos(a['yaw'])), abs(math.sin(a['yaw'])))
                ahx = (ea[0] * ca + ea[2] * sa) * 0.5
                ahz = (ea[2] * ca + ea[0] * sa) * 0.5
                for b in self.objects[i + 1:]:
                    eb = np.asarray(b['mesh'].extents, float)
                    cb, sb = (abs(math.cos(b['yaw'])), abs(math.sin(b['yaw'])))
                    bhx = (eb[0] * cb + eb[2] * sb) * 0.5
                    bhz = (eb[2] * cb + eb[0] * sb) * 0.5
                    delta = b['pos'] - a['pos']
                    overlap = np.array([ahx + bhx - abs(delta[0]), (ea[1] + eb[1]) * 0.5 - abs(delta[1]), ahz + bhz - abs(delta[2])])
                    if np.all(overlap > 0):
                        ga = float(ground_h(a['pos'][0], a['pos'][2])) + ea[1] * 0.5 + 0.03
                        gb = float(ground_h(b['pos'][0], b['pos'][2])) + eb[1] * 0.5 + 0.03
                        both_grounded = a['pos'][1] <= ga and b['pos'][1] <= gb
                        if both_grounded:
                            axis = 0 if overlap[0] <= overlap[2] else 2
                        else:
                            axis = int(np.argmin(overlap))
                        sign = 1.0 if delta[axis] >= 0 else -1.0
                        correction = overlap[axis] * 0.5 + 0.001
                        a['pos'][axis] -= sign * correction
                        b['pos'][axis] += sign * correction
                        if axis == 1:
                            a['velocity'][1] = 0.0
                            b['velocity'][1] = 0.0
                        else:
                            a['velocity'][axis] *= 0.55
                            b['velocity'][axis] *= 0.55
            return
        if not 0 <= self.selected < len(self.objects):
            return
        obj = self.objects[self.selected]
        move = 10.0 * dt
        if keys[pygame.K_LEFT]:
            obj['pos'][0] -= move
        if keys[pygame.K_RIGHT]:
            obj['pos'][0] += move
        if keys[pygame.K_UP]:
            obj['pos'][2] += move
        if keys[pygame.K_DOWN]:
            obj['pos'][2] -= move
        if keys[pygame.K_PAGEUP]:
            obj['pos'][1] += move
        if keys[pygame.K_PAGEDOWN]:
            obj['pos'][1] = max(obj['mesh'].extents[1] / 2, obj['pos'][1] - move)
        if keys[pygame.K_q]:
            obj['yaw'] -= 1.8 * dt
        if keys[pygame.K_e]:
            obj['yaw'] += 1.8 * dt

    def render_data(self):
        if not self.objects:
            return None
        tris = []
        nrms = []
        cols = []
        biases = []
        for i, obj in enumerate(self.objects):
            mesh = obj['mesh'].copy()
            mesh.apply_transform(tf.rotation_matrix(obj['yaw'], [0, 1, 0]))
            mesh.apply_translation(obj['pos'])
            tri, n = mesh_tris(mesh)
            color = (255, 220, 55) if i == self.selected else obj['color']
            tris.append(tri)
            nrms.append(n)
            cols.append(np.tile(np.array(color, float), (len(tri), 1)))
            biases.append(np.zeros(len(tri)))
        tri = np.concatenate(tris)
        nrm = np.concatenate(nrms)
        col = np.concatenate(cols)
        bias = np.concatenate(biases)
        return (tri, nrm, tri.mean(axis=1), col, bias)


def _read_pos(packet):
    """Server sends position=None until a player has sent their first update."""
    pos = packet.get('position') or packet.get('state') or {}
    if not isinstance(pos, dict):
        pos = {}
    return {
        'x': float(pos.get('x', 0)),
        'y': float(pos.get('y', 0)),
        'z': float(pos.get('z', 0)),
        'yaw': float(pos.get('yaw', 0)),
        'name': 'Player',
        'vehicle': pos.get('vehicle') if isinstance(pos.get('vehicle'), dict) else None,
        'engine_objects': pos.get('engine_objects', []) if isinstance(pos.get('engine_objects', []), list) else []
    }


class LEROMultiplayer:
    """Cross-platform WebSocket room-code multiplayer."""

    def __init__(self):
        self.running = False
        self.is_host = False
        self.local_id = str(uuid.uuid4())
        self.local_state = {'x': 0.0, 'y': 0.0, 'z': 0.0, 'yaw': 0.0}
        self.remote_players = {}
        self.events = queue.Queue()
        self.ws = None
        self.ws_thread = None
        self.send_lock = threading.Lock()
        self.last_send = 0.0
        self.status = 'OFFLINE'
        self.room_code = ''
        self._intentional_close = False
        self._pending_action = None

    def _start_connection(self, action, is_host):
        if self.running or self.ws is not None:
            self.disconnect()
        self.is_host = is_host
        self.room_code = ''
        self.remote_players.clear()
        self._intentional_close = False
        self._pending_action = action
        self.status = 'CONNECTING'
        self.running = True
        self.ws = websocket.WebSocketApp(SERVER_URL, on_open=self._on_open, on_message=self._on_message, on_error=self._on_error, on_close=self._on_close)
        self.ws_thread = threading.Thread(target=self.ws.run_forever, kwargs={'ping_interval': 25, 'ping_timeout': 10, 'sslopt': {'cert_reqs': ssl.CERT_REQUIRED, 'ca_certs': certifi.where()}}, daemon=True)
        self.ws_thread.start()

    def create_room(self):
        self.local_id = str(uuid.uuid4())
        self._start_connection({'type': 'create', 'id': self.local_id}, True)

    def join_room(self, room_code):
        code = str(room_code).strip().upper()
        if not code:
            raise ValueError('No room code was entered.')
        self.local_id = str(uuid.uuid4())
        self._start_connection({'type': 'join', 'room': code, 'id': self.local_id}, False)

    def _on_open(self, ws):
        action = self._pending_action
        if action:
            try:
                ws.send(json.dumps(action))
            except Exception as exc:
                self.events.put({'type': 'error', 'message': str(exc)})

    def _on_message(self, ws, message):
        try:
            self.events.put(json.loads(message))
        except (ValueError, TypeError):
            pass

    def _on_error(self, ws, error):
        self.events.put({'type': 'error', 'message': str(error)})

    def _on_close(self, ws, close_status_code, close_msg):
        self.events.put({'type': 'closed'})

    def _send(self, packet):
        ws = self.ws
        if ws is None:
            return False
        try:
            with self.send_lock:
                if ws.sock and ws.sock.connected:
                    ws.send(json.dumps(packet, separators=(',', ':')))
                    return True
        except Exception as exc:
            self.events.put({'type': 'error', 'message': str(exc)})
        return False

    def process_events(self):
        while True:
            try:
                packet = self.events.get_nowait()
            except queue.Empty:
                break
            kind = packet.get('type')
            if kind == 'created':
                self.room_code = str(packet.get('room', ''))
                self.status = 'HOSTING'
                self.is_host = True
                print('LERO room created:', self.room_code)
            elif kind == 'joined':
                self.room_code = str(packet.get('room', ''))
                self.status = 'CONNECTED'
                self.is_host = False
                updated = {}
                for player in packet.get('players', []):
                    pid = str(player.get('id', ''))
                    if not pid or pid == self.local_id:
                        continue
                    updated[pid] = _read_pos(player)
                self.remote_players = updated
                print('Joined LERO room:', self.room_code)
            elif kind == 'player_joined':
                pid = str(packet.get('id', ''))
                if pid and pid != self.local_id:
                    self.remote_players.setdefault(pid, _read_pos({}))
            elif kind == 'state':
                pid = str(packet.get('id', ''))
                if pid and pid != self.local_id:
                    self.remote_players[pid] = _read_pos(packet)
            elif kind == 'left':
                self.remote_players.pop(str(packet.get('id', '')), None)
            elif kind == 'error':
                self.status = 'CONNECTION FAILED'
                print('Multiplayer error:', packet.get('message', 'Unknown error'))
            elif kind == 'closed':
                if not self._intentional_close and self.running:
                    self.status = 'DISCONNECTED'
                    self.running = False
                    self.remote_players.clear()

    def update_local(self, x, y, z, yaw, extra_state=None):
        self.process_events()
        self.local_state = {'x': float(x), 'y': float(y), 'z': float(z), 'yaw': float(yaw)}
        if isinstance(extra_state, dict):
            self.local_state.update(extra_state)
        now = time.monotonic()
        if self.running and (now - self.last_send >= NETWORK_SEND_INTERVAL):
            self.last_send = now
            self._send({'type': 'state', 'position': dict(self.local_state)})

    def get_remote_players(self):
        self.process_events()
        return {pid: dict(state) for pid, state in self.remote_players.items()}

    def disconnect(self):
        self._intentional_close = True
        self.running = False
        ws = self.ws
        self.ws = None
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        self.remote_players.clear()
        self.room_code = ''
        self.is_host = False
        self.status = 'OFFLINE'
        print('Multiplayer disconnected.')

    def close(self):
        self.disconnect()


def emit(surf, pts, color):
    """Draw a polygon that may cross the near plane by clipping it first."""
    n = len(pts)
    inside = [p[2] >= NEAR for p in pts]
    if all(inside):
        poly = pts
    elif not any(inside):
        return
    else:
        poly = []
        for k in range(n):
            a = pts[k]
            b = pts[(k + 1) % n]
            ia = inside[k]
            ib = inside[(k + 1) % n]
            if ia:
                poly.append(a)
            if ia != ib:
                t = (NEAR - a[2]) / (b[2] - a[2])
                poly.append([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, NEAR])
        if len(poly) < 3:
            return
    pygame.draw.polygon(surf, color, [(HW + p[0] / p[2] * FOCAL, HH - p[1] / p[2] * FOCAL) for p in poly])


def fog_mix(dist):
    return np.clip((dist - FOG_START) / (FOG_END - FOG_START), 0, 1)[:, None]


def render_objects(surf, tri, nrm, cen, lit, bias, cam, M, lamp_lights=()):
    """Painter's-algorithm renderer for every triangle in the scene."""
    to_cam = cam - cen
    dist = np.linalg.norm(to_cam, axis=1)
    keep = ((nrm * to_cam).sum(axis=1) > 0) & (dist < CULL_DIST)
    idx = np.nonzero(keep)[0]
    if len(idx) == 0:
        return
    P = (tri[idx] - cam) @ M.T
    ok = P[:, :, 2].max(axis=1) > NEAR
    idx = idx[ok]
    P = P[ok]
    if len(idx) == 0:
        return
    depth = P.mean(axis=1)[:, 2] - bias[idx]
    mix = fog_mix(dist[idx])
    col = lit[idx] * (1 - mix) + FOG_COL * mix
    for light_pos in lamp_lights:
        lp = np.asarray(light_pos, float)
        light_dist = np.linalg.norm(cen[idx] - lp[None, :], axis=1)
        influence = np.clip(1.0 - light_dist / 24.0, 0.0, 1.0) ** 2
        col += influence[:, None] * np.array([245.0, 178.0, 92.0])[None, :] * 1.15
    col = np.clip(col, 0, 255).astype(int)
    full = P[:, :, 2].min(axis=1) >= NEAR
    z = np.where(P[:, :, 2] < NEAR, NEAR, P[:, :, 2])
    sx = HW + P[:, :, 0] / z * FOCAL
    sy = HH - P[:, :, 1] / z * FOCAL
    off = (sx.max(axis=1) < 0) | (sx.min(axis=1) > W) | (sy.max(axis=1) < 0) | (sy.min(axis=1) > H)
    show = ~(off & full)
    order = np.argsort(-depth)
    order = order[show[order]]
    sp = np.stack([sx, sy], axis=2)[order].tolist()
    cols = col[order].tolist()
    fulls = full[order].tolist()
    Pl = P[order]
    draw = pygame.draw.polygon
    for i in range(len(order)):
        if fulls[i]:
            draw(surf, cols[i], sp[i])
        else:
            emit(surf, Pl[i].tolist(), cols[i])


def build_minimap(world):
    """A pre-drawn map. Mountains are darker, cabins and caves get their own dots."""
    size = 150
    sc = size / (2 * MAP_HALF)
    surf = pygame.Surface((size, size))
    surf.fill((74, 132, 62))

    def P(x, z):
        return (int((x + MAP_HALF) * sc), int((MAP_HALF - z) * sc))
    for mx, mz, R, top in MOUNTAINS:
        pygame.draw.circle(surf, (110, 104, 100), P(mx, mz), max(2, int(R * 1.0 * sc)))
    for cx, cz, r in PONDS:
        pygame.draw.circle(surf, (70, 120, 190), P(cx, cz), max(2, int(r * sc)))
    for axis, c, a0, a1, w in ROADS:
        if axis == 'z':
            pygame.draw.line(surf, (125, 125, 132), P(c, a0), P(c, a1), 2)
        else:
            pygame.draw.line(surf, (125, 125, 132), P(a0, c), P(a1, c), 2)
    for x, z in world.house_dots:
        px, py = P(x, z)
        if 0 <= px < size and 0 <= py < size:
            surf.set_at((px, py), (240, 230, 200))
    for x, z in world.cabin_dots:
        px, py = P(x, z)
        if 0 <= px < size and 0 <= py < size:
            surf.set_at((px, py), (170, 110, 60))
    for cv in world.caves:
        px, py = P(cv['mx'], cv['mz'])
        if 0 <= px < size and 0 <= py < size:
            pygame.draw.circle(surf, (20, 18, 20), (px, py), 2)
    for x, z in world.landmarks:
        pygame.draw.circle(surf, (225, 70, 60), P(x, z), 2)
    pygame.draw.circle(surf, (255, 215, 60), P(*world.hero), 3)
    pygame.draw.rect(surf, (255, 255, 255), surf.get_rect(), 1)
    return (surf, sc)
# =====================================================================
#  PART 4 of 4: cars, caves, the Game class and the main loop.
#  Paste this directly under Part 3.
# =====================================================================

SMOKE_LIFE = 1.1
CAVE_ENTER_DIST = 1.8
CAR_ENTER_EXTRA = 0.4
CAR_EXIT_GAP = 2.6
EXIT_COOLDOWN = 0.8


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def angle_diff(a, b):
    """Smallest signed difference a - b, in radians."""
    return (a - b + math.pi) % (2 * math.pi) - math.pi


def car_centers(x, z, h):
    """Two collision circles, one near the nose and one near the tail."""
    fx, fz = math.sin(h), math.cos(h)
    return ((x + fx, z + fz), (x - fx, z - fz))


def push_out_of_rect(px, pz, radius, x0, x1, z0, z1):
    """If a circle overlaps a box, return (dx, dz, nx, nz) that moves it clear. Otherwise None."""
    qx = _clamp(px, x0, x1)
    qz = _clamp(pz, z0, z1)
    dx = px - qx
    dz = pz - qz
    d = math.hypot(dx, dz)
    if d >= radius:
        return None
    if d > 1e-6:
        nx, nz = dx / d, dz / d
        push = radius - d
        return (nx * push, nz * push, nx, nz)
    # The centre is inside the box, so push out through the nearest side.
    left = px - x0
    right = x1 - px
    down = pz - z0
    up = z1 - pz
    m = min(left, right, down, up)
    if m == left:
        nx, nz = -1.0, 0.0
    elif m == right:
        nx, nz = 1.0, 0.0
    elif m == down:
        nx, nz = 0.0, -1.0
    else:
        nx, nz = 0.0, 1.0
    push = m + radius
    return (nx * push, nz * push, nx, nz)


def draw_text(surf, font, text, pos, color):
    """Text with a dark shadow so it reads on any background."""
    x, y = pos
    surf.blit(font.render(text, True, (20, 26, 36)), (x + 2, y + 2))
    surf.blit(font.render(text, True, color), (x, y))


class Game:

    def __init__(self):
        pygame.init()
        pygame.display.set_caption('LERO')
        self.screen = pygame.display.set_mode((W, H))
        self.clock = pygame.time.Clock()
        self.big = pygame.font.Font(None, 84)
        self.mid = pygame.font.Font(None, 48)
        self.small = pygame.font.Font(None, 26)
        t0 = time.time()
        self.world = World()
        self.caves = self.world.caves
        print('World generated in %.1fs' % (time.time() - t0))
        self.cars = [Car(x, z, h, c) for x, z, h, c in self.world.car_spots]
        for car in self.cars:
            car.y = float(ground_h(car.x, car.z))
        self.driving = None
        self.drifting = False
        self.exit_cooldown = 0.0
        self.in_cave = None
        self.smoke = []
        self.ground = Ground()
        self.minimap, self.minimap_scale = build_minimap(self.world)
        self.show_map = True
        self.fallback_model = PlayerModel()
        self.custom_rat = CustomRat()
        self.model = self.custom_rat if self.custom_rat.loaded else self.fallback_model
        self.model_yaw_offset = math.pi if self.custom_rat.loaded else 0.0
        self.engine = EngineScene()
        self.mode = 'LERO'
        self.px = 0.0
        self.py = 0.0
        self.pz = -20.0
        self.vy = 0.0
        self.grounded = True
        self.floor = 0.0
        self.pyaw = 0.0
        self.walk_t = 0.0
        self.amp = 0.0
        self.swing = 0.0
        self.hy = HH
        self.time = 0.0
        self.day_phase = 0.25
        self.daylight = 1.0
        self.sun_dir = SUN_DIR.copy()
        self.lamp_glow_layer = pygame.Surface((W, H), pygame.SRCALPHA)
        self.smoke_layer = pygame.Surface((W, H), pygame.SRCALPHA)
        self.quality = GROUND_SCALE
        self._fps_timer = 0.0
        self.cyaw = 0.0
        self.cpitch = 0.32
        self.cdist = 15.0
        self.network = LEROMultiplayer()
        self.remote_players = {}
        self.remote_planes = {}
        self.glow = pygame.Surface((320, 320), pygame.SRCALPHA)
        for r in range(160, 0, -4):
            a = int(120 * (1 - r / 160) ** 2.2)
            pygame.draw.circle(self.glow, (255, 245, 200, a), (160, 160), r)
        rnd = random.Random(3)
        self.clouds = [[rnd.uniform(-math.pi, math.pi), rnd.uniform(0.2, 0.6), rnd.uniform(0.07, 0.14)] for _ in range(13)]

    # ------------------------------------------------------------ network
    def disconnect_lan(self):
        self.network.disconnect()
        self.remote_players.clear()

    def start_host(self):
        try:
            self.network.create_room()
            print('--------------------------------')
            print('CONNECTING TO LERO MULTIPLAYER')
            print('Server:', SERVER_URL)
            print('Your room code will appear on screen.')
            print('--------------------------------')
        except Exception as exc:
            self.network.status = 'CONNECTION FAILED'
            print('Could not create LERO room:', exc)

    def prompt_room_code(self):
        entered = ''
        active = True
        pygame.key.start_text_input()
        while active:
            self.screen.fill((18, 22, 32))
            title = self.big.render('JOIN LERO ROOM', True, (255, 255, 255))
            self.screen.blit(title, (30, 40))
            instructions = ['Enter the room code from the host computer.', 'Room codes are not IP addresses.', 'ENTER = Join     ESC = Cancel']
            for i, line in enumerate(instructions):
                text = self.small.render(line, True, (210, 220, 235))
                self.screen.blit(text, (35, 150 + i * 35))
            pygame.draw.rect(self.screen, (35, 45, 62), (35, 290, 650, 55), border_radius=8)
            pygame.draw.rect(self.screen, (90, 180, 230), (35, 290, 650, 55), 2, border_radius=8)
            address_text = self.big.render(entered.upper(), True, (255, 255, 255))
            self.screen.blit(address_text, (48, 292))
            pygame.display.flip()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    active = False
                    entered = ''
                elif event.type == pygame.TEXTINPUT:
                    if len(entered) < 20:
                        entered += event.text
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        active = False
                        entered = ''
                    elif event.key == pygame.K_RETURN:
                        active = False
                    elif event.key == pygame.K_BACKSPACE:
                        entered = entered[:-1]
            self.clock.tick(30)
        pygame.key.stop_text_input()
        return entered.strip().upper()

    def join_lan(self):
        room_code = self.prompt_room_code()
        if not room_code:
            return
        try:
            self.network.join_room(room_code)
            print('Connecting to LERO room:', room_code)
        except Exception as exc:
            self.network.status = 'CONNECTION FAILED'
            print('Could not join LERO room:', exc)

    def update_network(self, dt):
        vehicle = None
        if self.driving is not None:
            car = self.driving
            vehicle = {
                'type': 'car', 'x': float(car.x), 'y': float(car.y),
                'z': float(car.z), 'yaw': float(car.h),
                'color': int(car.color)
            }
        elif self.flying and self.plane is not None:
            plane = self.plane
            vehicle = {
                'type': 'plane', 'x': float(plane.x), 'y': float(plane.y),
                'z': float(plane.z), 'yaw': float(plane.yaw),
                'pitch': float(plane.pitch)
            }

        engine_objects = []
        for obj in self.engine.objects[:64]:
            engine_objects.append({
                'name': str(obj.get('name', 'Object'))[:40],
                'pos': [float(v) for v in obj['pos']],
                'color': [int(_clamp(int(c), 0, 255)) for c in obj['color']],
                'yaw': float(obj.get('yaw', 0.0)),
                'extents': [max(0.1, float(v)) for v in obj['mesh'].extents],
                'physics': bool(obj.get('physics', True))
            })

        self.network.update_local(
            self.px, self.py, self.pz, self.pyaw,
            {'vehicle': vehicle, 'engine_objects': engine_objects}
        )
        self.remote_players = self.network.get_remote_players()

    # ------------------------------------------------------------ caves
    def enter_cave(self, cv):
        self.in_cave = cv
        self.px = cv['ix']
        self.pz = cv['iz'] + 2.0
        self.py = 0.0
        self.vy = 0.0
        self.grounded = True
        self.floor = 0.0
        self.pyaw = math.pi
        self.cyaw = math.pi

    def exit_cave(self):
        cv = self.in_cave
        self.in_cave = None
        self.px = cv['mx'] - cv['dx'] * 3.5
        self.pz = cv['mz'] - cv['dz'] * 3.5
        self.py = float(ground_h(self.px, self.pz))
        self.floor = self.py
        self.vy = 0.0
        self.grounded = True
        self.pyaw = math.atan2(cv['dx'], cv['dz'])
        self.cyaw = self.pyaw

    # ------------------------------------------------------------ cars
    def enter_car(self, car):
        car.occupied = True
        self.driving = car
        self.drifting = False
        self.px, self.pz = car.x, car.z
        self.py = car.y
        self.floor = car.y
        self.pyaw = car.h
        self.cyaw = car.h
        self.amp = 0.0

    def exit_car(self):
        car = self.driving
        if car is None:
            return
        rx, rz = math.cos(car.h), -math.sin(car.h)
        ex, ez = car.x + rx * CAR_EXIT_GAP, car.z + rz * CAR_EXIT_GAP
        side = 1.0
        if self.world.collider_hit(ex, ez, 1.0) or water_depth_at(ex, ez) > 0.2:
            ex, ez = car.x - rx * CAR_EXIT_GAP, car.z - rz * CAR_EXIT_GAP
            side = -1.0
        self.px, self.pz = ex, ez
        self.py = float(ground_h(ex, ez))
        self.floor = self.py
        self.vy = 0.0
        self.grounded = True
        self.pyaw = math.atan2(rx * side, rz * side)
        car.occupied = False
        car.vx = 0.0
        car.vz = 0.0
        self.driving = None
        self.drifting = False
        self.exit_cooldown = EXIT_COOLDOWN

    def try_enter_car(self):
        if self.exit_cooldown > 0.0:
            return
        for car in self.cars:
            if car.occupied:
                continue
            for cx, cz in car_centers(car.x, car.z, car.h):
                if math.hypot(self.px - cx, self.pz - cz) < CAR_CIRCLE_R + PLAYER_R + CAR_ENTER_EXTRA:
                    self.enter_car(car)
                    return

    def resolve_car(self, car, nx, nz):
        """Keep a car out of buildings, trees, rocks, ponds, other cars and off the map edge."""
        hit = None
        ground = float(ground_h(nx, nz))
        h = car.h
        fx, fz = math.sin(h), math.cos(h)
        for _ in range(2):
            for side in (1.0, -1.0):
                cx = nx + fx * side
                cz = nz + fz * side
                for x0, x1, z0, z1, top in self.world.near(cx, cz):
                    if top < ground + 0.3:
                        continue
                    r = push_out_of_rect(cx, cz, CAR_CIRCLE_R, x0, x1, z0, z1)
                    if r is not None:
                        nx += r[0]
                        nz += r[1]
                        cx += r[0]
                        cz += r[1]
                        hit = (r[2], r[3])
            for pcx, pcz, pr in PONDS:
                dx = nx - pcx
                dz = nz - pcz
                d = math.hypot(dx, dz)
                lim = pr + CAR_CIRCLE_R
                if 1e-6 < d < lim:
                    push = lim - d
                    nx += dx / d * push
                    nz += dz / d * push
                    hit = (dx / d, dz / d)
            for other in self.cars:
                if other is car:
                    continue
                ofx, ofz = math.sin(other.h), math.cos(other.h)
                for oside in (1.0, -1.0):
                    ox = other.x + ofx * oside
                    oz = other.z + ofz * oside
                    for side in (1.0, -1.0):
                        cx = nx + fx * side
                        cz = nz + fz * side
                        dx = cx - ox
                        dz = cz - oz
                        d = math.hypot(dx, dz)
                        if 1e-6 < d < 2 * CAR_CIRCLE_R:
                            push = 2 * CAR_CIRCLE_R - d
                            nx += dx / d * push
                            nz += dz / d * push
                            hit = (dx / d, dz / d)
            edge = MAP_HALF - 8.0
            if nx > edge:
                nx = edge
                hit = (-1.0, 0.0)
            elif nx < -edge:
                nx = -edge
                hit = (1.0, 0.0)
            if nz > edge:
                nz = edge
                hit = (0.0, -1.0)
            elif nz < -edge:
                nz = -edge
                hit = (0.0, 1.0)
        return nx, nz, hit

    def update_car(self, car, dt, keys):
        K = pygame
        gas = keys[K.K_w] or keys[K.K_UP]
        brake = keys[K.K_s] or keys[K.K_DOWN]
        steer = (1.0 if (keys[K.K_d] or keys[K.K_RIGHT]) else 0.0) - (1.0 if (keys[K.K_a] or keys[K.K_LEFT]) else 0.0)
        hb = bool(keys[K.K_SPACE])
        h = car.h
        fx, fz = math.sin(h), math.cos(h)
        rx, rz = math.cos(h), -math.sin(h)
        vf = car.vx * fx + car.vz * fz
        vl = car.vx * rx + car.vz * rz

        # Slope along the direction of travel. Uphill pulls back, downhill pushes forward.
        ahead = float(ground_h(car.x + fx * 1.5, car.z + fz * 1.5))
        behind = float(ground_h(car.x - fx * 1.5, car.z - fz * 1.5))
        grade = (ahead - behind) / 3.0
        vf -= grade * CAR_SLOPE_PULL * dt

        if gas:
            if vf < -0.5:
                vf += CAR_BRAKE * dt
            else:
                climb = max(0.0, 1.0 - max(0.0, grade) / CAR_MAX_GRADE)
                taper = max(0.12, 1.0 - max(vf, 0.0) / CAR_TOP)
                vf += CAR_ACCEL * climb * taper * dt
        elif brake:
            if vf > 0.5:
                vf -= CAR_BRAKE * dt
            else:
                vf -= CAR_ACCEL * 0.5 * dt
        elif abs(vf) < 0.8 and abs(grade) < 0.2:
            vf = 0.0
        else:
            vf -= vf * CAR_COAST * dt

        if hb:
            vf -= vf * 0.25 * dt
        vf = _clamp(vf, -CAR_REV_TOP, CAR_TOP)

        # Tyre grip. The handbrake drops grip, which makes the back end slide.
        grip = CAR_DRIFT_GRIP if hb else CAR_GRIP
        vl *= math.exp(-grip * dt)
        if hb:
            cap = 0.8 * abs(vf) + 1.0
            vl = _clamp(vl, -cap, cap)
        drifting = hb and abs(vf) > 6.0 and abs(vl) > 2.5

        # Steering. Turning only works when the car is moving, and it reverses when reversing.
        speed_factor = min(1.0, abs(vf) / 7.0)
        direction = 1.0 if vf >= 0 else -1.0
        turn = CAR_TURN * steer * speed_factor * direction
        if hb:
            turn *= 1.35

        car.vx = fx * vf + rx * vl
        car.vz = fz * vf + rz * vl
        car.h += turn * dt

        nx = car.x + car.vx * dt
        nz = car.z + car.vz * dt
        nx, nz, hit = self.resolve_car(car, nx, nz)
        if hit is not None:
            nxn, nzn = hit
            vn = car.vx * nxn + car.vz * nzn
            if vn < 0:
                car.vx -= 1.2 * vn * nxn
                car.vz -= 1.2 * vn * nzn
                car.vx *= 0.75
                car.vz *= 0.75
        car.x, car.z = nx, nz
        car.y = float(ground_h(nx, nz))

        self.drifting = drifting
        if drifting and random.random() < 0.7:
            side = 1.0 if random.random() < 0.5 else -1.0
            self.smoke.append([car.x - fx * 1.6 + rx * side * 0.9, car.y + 0.25, car.z - fz * 1.6 + rz * side * 0.9, SMOKE_LIFE])

    def update_driving(self, dt, keys):
        car = self.driving
        self.update_car(car, dt, keys)
        self.px = car.x
        self.pz = car.z
        self.py = car.y
        self.floor = car.y
        self.grounded = True
        self.vy = 0.0
        self.amp = 0.0
        self.swing = 0.0
        self.pyaw = car.h
        if not (keys[pygame.K_q] or keys[pygame.K_e]):
            self.cyaw += angle_diff(car.h, self.cyaw) * min(1.0, 2.0 * dt)

    def update_smoke(self, dt):
        alive = []
        for p in self.smoke:
            p[3] -= dt
            p[1] += 0.5 * dt
            if p[3] > 0:
                alive.append(p)
        self.smoke = alive[-160:]

    # ------------------------------------------------------------ walking
    def update_walking(self, dt, keys):
        K = pygame
        ix = int(bool(keys[K.K_d] or keys[K.K_RIGHT])) - int(bool(keys[K.K_a] or keys[K.K_LEFT]))
        iz = int(bool(keys[K.K_w] or keys[K.K_UP])) - int(bool(keys[K.K_s] or keys[K.K_DOWN]))
        running = keys[K.K_LSHIFT] or keys[K.K_RSHIFT]
        wade = water_depth_at(self.px, self.pz) / WATER_DEPTH if self.in_cave is None else 0.0
        speed = (RUN_SPEED if running else SPEED) * (1.0 - 0.45 * wade)
        moving = ix != 0 or iz != 0
        if moving:
            fx = math.sin(self.cyaw)
            fz = math.cos(self.cyaw)
            rx = math.cos(self.cyaw)
            rz = -math.sin(self.cyaw)
            dx = fx * iz + rx * ix
            dz = fz * iz + rz * ix
            ln = math.hypot(dx, dz)
            dx /= ln
            dz /= ln
            self.px += dx * speed * dt
            self.pz += dz * speed * dt
            target = math.atan2(dx, dz)
            self.pyaw += angle_diff(target, self.pyaw) * min(1.0, 14 * dt)

        cv = self.in_cave
        if cv is not None:
            if self.pz < cv['iz'] - 9.0 and abs(self.px - cv['ix']) < 3.0:
                self.exit_cave()
                return
            self.px = _clamp(self.px, cv['ix'] - 9.2, cv['ix'] + 9.2)
            self.pz = _clamp(self.pz, cv['iz'] - 9.2, cv['iz'] + 9.2)
        else:
            edge = MAP_HALF - 8
            self.px = _clamp(self.px, -edge, edge)
            self.pz = _clamp(self.pz, -edge, edge)
            if moving:
                for cave in self.caves:
                    if math.hypot(self.px - cave['mx'], self.pz - cave['mz']) < CAVE_ENTER_DIST:
                        self.enter_cave(cave)
                        break

        r = PLAYER_R
        for x0, x1, z0, z1, top in self.world.near(self.px, self.pz):
            if self.py < top - 0.05 and x0 - r < self.px < x1 + r and z0 - r < self.pz < z1 + r:
                pen = (self.px - (x0 - r), x1 + r - self.px, self.pz - (z0 - r), z1 + r - self.pz)
                k = pen.index(min(pen))
                if k == 0:
                    self.px = x0 - r
                elif k == 1:
                    self.px = x1 + r
                elif k == 2:
                    self.pz = z0 - r
                else:
                    self.pz = z1 + r

        if self.in_cave is None:
            floor = float(ground_h(self.px, self.pz)) - water_depth_at(self.px, self.pz)
        else:
            floor = 0.0
        for x0, x1, z0, z1, top in self.world.near(self.px, self.pz):
            if x0 - r * 0.6 < self.px < x1 + r * 0.6 and z0 - r * 0.6 < self.pz < z1 + r * 0.6 and self.py >= top - 0.1 and top < 50:
                floor = max(floor, top)
        self.floor = floor
        if self.grounded and self.py < floor:
            self.py = min(floor, self.py + 5.0 * dt)
        if keys[K.K_SPACE] and self.grounded:
            self.vy = JUMP_V
            self.grounded = False
        self.vy -= GRAVITY * dt
        ny = self.py + self.vy * dt
        if ny <= floor:
            ny = floor
            self.vy = 0.0
            self.grounded = True
        else:
            self.grounded = False
        self.py = ny

        self.amp += ((1.0 if moving else 0.0) - self.amp) * min(1.0, 12 * dt)
        if moving and self.grounded:
            self.walk_t += dt * speed * 0.55
        self.swing = math.sin(self.walk_t) * 0.9 * self.amp
        if not self.grounded:
            self.swing = 0.7
        if moving:
            self.try_enter_car()

    # ------------------------------------------------------------ update
    def update_camera_keys(self, dt, keys):
        if self.mode != 'LERO':
            return
        K = pygame
        if keys[K.K_q]:
            self.cyaw -= 1.8 * dt
        if keys[K.K_e]:
            self.cyaw += 1.8 * dt
        if keys[K.K_r]:
            self.cpitch += 1.0 * dt
        if keys[K.K_f]:
            self.cpitch -= 1.0 * dt
        self.cpitch = _clamp(self.cpitch, -0.25, 1.3)

    def update(self, dt, keys):
        self.exit_cooldown = max(0.0, self.exit_cooldown - dt)
        self.update_camera_keys(dt, keys)
        if self.mode == 'ENGINE':
            self.engine.update(dt, keys)
        else:
            if self.engine.playing:
                self.engine.update(dt, keys)
            if self.driving is not None:
                self.update_driving(dt, keys)
            else:
                self.update_walking(dt, keys)
            self.update_smoke(dt)
        self.update_network(dt)

    # ------------------------------------------------------------ camera
    def camera(self):
        riding = self.driving is not None
        lift = 1.5 if riding else 2.8
        dist = min(self.cdist, 5.5) if self.in_cave is not None else self.cdist
        target = np.array([self.px, self.py + lift, self.pz])
        cp = math.cos(self.cpitch)
        off = np.array([-math.sin(self.cyaw) * cp, math.sin(self.cpitch), -math.cos(self.cyaw) * cp])
        cam = target + off * dist
        cam[1] = max(cam[1], float(ground_h(cam[0], cam[2])) + 0.8)
        f = target - cam
        f /= np.linalg.norm(f)
        r = np.cross([0, 1, 0], f)
        r /= np.linalg.norm(r)
        u = np.cross(f, r)
        return (cam, np.stack([r, u, f]), f)

    # ------------------------------------------------------------ drawing
    def draw_sky(self, M, f, dt):
        s = self.screen
        angle = self.day_phase % 1.0 * 2.0 * math.pi
        sun_y = math.sin(angle)
        self.sun_dir = unit(math.cos(angle) * 0.55, sun_y, -0.45)
        self.daylight = 0.12 + 0.88 * max(0.0, sun_y) ** 0.62
        top_day = np.array(SKY_TOP, float)
        horizon_day = np.array(SKY_HORIZON, float)
        night_top = np.array((7, 12, 32), float)
        night_horizon = np.array((30, 38, 58), float)
        night_mix = 1.0 - self.daylight
        top = top_day * (1.0 - night_mix) + night_top * night_mix
        horizon = horizon_day * (1.0 - night_mix) + night_horizon * night_mix
        self.hy = HH + FOCAL * f[1] / math.sqrt(max(1e-06, 1 - f[1] ** 2))
        horizon_screen = max(0, min(H, int(self.hy)))
        s.fill(tuple(np.clip(top, 0, 255).astype(int)))
        for band in range(48):
            y0 = int(horizon_screen * band / 48)
            y1 = int(horizon_screen * (band + 1) / 48) + 1
            t = (band / 47.0) ** 1.7
            color = np.clip(top * (1.0 - t) + horizon * t, 0, 255).astype(int)
            pygame.draw.rect(s, tuple(color), (0, y0, W, max(1, y1 - y0)))
        sc = M @ self.sun_dir
        if sc[2] > 0.1 and sun_y > -0.08:
            sx = HW + sc[0] / sc[2] * FOCAL
            sy = HH - sc[1] / sc[2] * FOCAL
            if -100 < sx < W + 100 and -100 < sy < H + 100:
                s.blit(self.glow, (sx - 160, sy - 160))
                sun_color = (255, 244, 170) if self.daylight > 0.45 else (255, 150, 105)
                pygame.draw.circle(s, sun_color, (int(sx), int(sy)), 34)
                pygame.draw.circle(s, (255, 252, 225), (int(sx), int(sy)), 24)
        if self.daylight < 0.55:
            mc = M @ -self.sun_dir
            if mc[2] > 0.15:
                mx = HW + mc[0] / mc[2] * FOCAL
                my = HH - mc[1] / mc[2] * FOCAL
                pygame.draw.circle(s, (190, 205, 225), (int(mx), int(my)), 15)
                pygame.draw.circle(s, (225, 232, 245), (int(mx - 4), int(my - 3)), 11)
        cloud_color = tuple(np.clip(np.array((244, 246, 249)) * (0.3 + 0.7 * self.daylight), 0, 255).astype(int))
        for c in self.clouds:
            c[0] += 0.004 * dt
            az, el, size = c
            d = np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
            cc = M @ d
            if cc[2] < 0.15:
                continue
            cx = HW + cc[0] / cc[2] * FOCAL
            cy = HH - cc[1] / cc[2] * FOCAL
            k = size * FOCAL / cc[2]
            for dx, dy, sz in ((-1.0, 0.1, 0.8), (0.0, -0.25, 1.1), (1.0, 0.1, 0.85), (0.4, 0.2, 0.9), (-0.45, 0.2, 0.8)):
                w, h = (k * sz * 1.1, k * sz * 0.6)
                pygame.draw.ellipse(s, cloud_color, (cx + dx * k - w / 2, cy + dy * k * 0.6 - h / 2, w, h))

    def draw_lamp_glows(self, cam, M):
        layer = self.lamp_glow_layer
        layer.fill((0, 0, 0, 0))
        if self.daylight > 0.72:
            return
        strength = max(0.0, min(1.0, (0.82 - self.daylight) / 0.7))
        for lx, ly, lz in self.world.lamp_lights:
            if (lx - cam[0]) ** 2 + (lz - cam[2]) ** 2 > 75.0 ** 2:
                continue
            view = (np.array([lx, ly, lz], float) - cam) @ M.T
            if view[2] <= NEAR:
                continue
            sx = int(HW + view[0] / view[2] * FOCAL)
            sy = int(HH - view[1] / view[2] * FOCAL)
            if not (-80 <= sx <= W + 80 and -80 <= sy <= H + 80):
                continue
            radius = max(7, min(46, int(22.0 * FOCAL / view[2])))
            for scale, alpha in ((2.0, 10), (1.45, 17), (1.0, 35)):
                pygame.draw.circle(layer, (255, 183, 92, int(alpha * strength)), (sx, sy), max(2, int(radius * scale)))
            pygame.draw.circle(layer, (255, 226, 155, int(220 * strength)), (sx, sy), max(2, int(radius * 0.2)))
        self.screen.blit(layer, (0, 0))

    def draw_shadow(self, cam, M):
        sh = max(0.35, 1 - (self.py - self.floor) / 14)
        ang = np.linspace(0, 2 * math.pi, 10, endpoint=False)
        pts = np.stack([self.px + np.cos(ang) * 1.7 * sh, np.full(10, self.floor + 0.04), self.pz + np.sin(ang) * 1.7 * sh], axis=1)
        P = (pts - cam) @ M.T
        if (P[:, 2] < NEAR).any():
            return
        sp = [(HW + p[0] / p[2] * FOCAL, HH - p[1] / p[2] * FOCAL) for p in P]
        x0 = max(0, int(min(p[0] for p in sp)) - 1)
        x1 = min(W, int(max(p[0] for p in sp)) + 2)
        y0 = max(0, int(min(p[1] for p in sp)) - 1)
        y1 = min(H, int(max(p[1] for p in sp)) + 2)
        if x1 <= x0 or y1 <= y0:
            return
        layer = pygame.Surface((x1 - x0, y1 - y0), pygame.SRCALPHA)
        pygame.draw.polygon(layer, (0, 0, 0, 90), [(x - x0, y - y0) for x, y in sp])
        self.screen.blit(layer, (x0, y0))

    def draw_ripples(self, cam, M):
        if self.amp < 0.15 or not self.grounded or water_depth_at(self.px, self.pz) < 0.2:
            return
        center = np.array([self.px, 0.04, self.pz])
        view = (center - cam) @ M.T
        if view[2] <= NEAR:
            return
        sx = HW + view[0] / view[2] * FOCAL
        sy = HH - view[1] / view[2] * FOCAL
        size = 80
        layer = pygame.Surface((size * 2, size), pygame.SRCALPHA)
        for k in range(3):
            p = (self.time * 0.8 + k / 3.0) % 1.0
            world_r = 0.5 + 1.8 * p
            rw = world_r * FOCAL / view[2]
            alpha = int(130 * (1.0 - p) * min(1.0, self.amp))
            if alpha <= 0 or rw < 1:
                continue
            rect = (int(size - rw), int(size / 2 - rw * 0.3), int(rw * 2), max(2, int(rw * 0.6)))
            pygame.draw.ellipse(layer, (225, 240, 255, alpha), rect, 2)
        self.screen.blit(layer, (int(sx - size), int(sy - size / 2)))

    def draw_smoke(self, cam, M):
        if not self.smoke:
            return
        layer = self.smoke_layer
        layer.fill((0, 0, 0, 0))
        for x, y, z, life in self.smoke:
            view = (np.array([x, y, z], float) - cam) @ M.T
            if view[2] <= NEAR:
                continue
            sx = HW + view[0] / view[2] * FOCAL
            sy = HH - view[1] / view[2] * FOCAL
            age = 1.0 - life / SMOKE_LIFE
            rad = int(min(60.0, (0.5 + 1.4 * age) * FOCAL / view[2]))
            alpha = int(150 * (1.0 - age))
            if rad < 2 or alpha <= 0:
                continue
            pygame.draw.circle(layer, (225, 225, 228, alpha), (int(sx), int(sy)), rad)
        self.screen.blit(layer, (0, 0))

    def draw(self, dt=0.016):
        self.time += dt
        self.day_phase = (self.day_phase + dt / 240.0) % 1.0
        cam, M, f = self.camera()
        self.draw_sky(M, f, dt)
        s = self.screen
        self.ground.render(s, cam, M, self.hy, self.quality, self.time)
        if self.daylight < 0.98:
            tint = pygame.Surface((W, H), pygame.SRCALPHA)
            alpha = int((1.0 - self.daylight) * 105)
            pygame.draw.rect(tint, (8, 13, 35, alpha), (0, max(0, int(self.hy)), W, H))
            s.blit(tint, (0, 0))

        riding = self.driving is not None
        self.draw_lamp_glows(cam, M)
        if not riding:
            self.draw_shadow(cam, M)
            self.draw_ripples(cam, M)

        tri_parts, nrm_parts, cen_parts, lit_parts, bias_parts = ([], [], [], [], [])

        def add(tri, nrm, col, bias):
            tri_parts.append(tri)
            nrm_parts.append(nrm)
            cen_parts.append(tri.mean(axis=1))
            lit_parts.append(shade(nrm, col, self.sun_dir, self.daylight))
            bias_parts.append(bias)

        static = self.world.visible(cam, (self.px, self.py, self.pz))
        if static is not None:
            tri_parts.append(static[0])
            nrm_parts.append(static[1])
            cen_parts.append(static[2])
            lit_parts.append(shade(static[1], static[3], self.sun_dir, self.daylight))
            bias_parts.append(static[4])

        for car in self.cars:
            if math.hypot(car.x - cam[0], car.z - cam[2]) > CULL_DIST + 12.0:
                continue
            tri, nrm, col, bias = self.world.cars[car.color].place(car.x, car.y, car.z, car.h)
            add(tri, nrm, col, bias)

        if not riding:
            result = self.model.build(np.array([self.px, self.py, self.pz]), self.pyaw + self.model_yaw_offset, self.swing)
            if result is not None:
                pt, pn, pc, pb = result
                add(pt, pn, submerge(pt, pc), pb)

        active_remote_ids = set()
        for peer_id, peer in self.remote_players.items():
            vehicle = peer.get('vehicle')
            if isinstance(vehicle, dict) and vehicle.get('type') == 'car':
                color_id = int(_clamp(int(vehicle.get('color', 0)), 0, len(self.world.cars) - 1))
                tri, nrm, col, bias = self.world.cars[color_id].place(
                    float(vehicle.get('x', peer['x'])),
                    float(vehicle.get('y', peer['y'])),
                    float(vehicle.get('z', peer['z'])),
                    float(vehicle.get('yaw', peer['yaw']))
                )
                add(tri, nrm, col, bias)
            elif isinstance(vehicle, dict) and vehicle.get('type') == 'plane':
                active_remote_ids.add(peer_id)
                remote_plane = self.remote_planes.get(peer_id)
                if remote_plane is None:
                    remote_plane = Plane(0.0, 0.0, 0.0, 0.0)
                    self.remote_planes[peer_id] = remote_plane
                remote_plane.x = float(vehicle.get('x', peer['x']))
                remote_plane.y = float(vehicle.get('y', peer['y']))
                remote_plane.z = float(vehicle.get('z', peer['z']))
                remote_plane.yaw = float(vehicle.get('yaw', peer['yaw']))
                remote_plane.pitch = float(vehicle.get('pitch', 0.0))
                pt, pn, pc, pb = remote_plane.render_data()
                add(pt, pn, pc, pb)
            else:
                peer_result = self.model.build(
                    np.array([peer['x'], peer['y'], peer['z']]),
                    peer['yaw'] + self.model_yaw_offset, 0.0
                )
                if peer_result is not None:
                    rt, rn, rc, rb = peer_result
                    add(rt, rn, submerge(rt, rc), rb)

            for remote_obj in peer.get('engine_objects', [])[:64]:
                try:
                    ext = np.asarray(remote_obj.get('extents', [2, 2, 2]), float)
                    pos = np.asarray(remote_obj.get('pos', [0, 0, 0]), float)
                    color = tuple(int(_clamp(int(c), 0, 255)) for c in remote_obj.get('color', [160, 160, 160]))
                    if ext.shape != (3,) or pos.shape != (3,) or not np.isfinite(ext).all() or not np.isfinite(pos).all():
                        continue
                    mesh = trimesh.creation.box(extents=np.maximum(ext, 0.1))
                    mesh.apply_transform(tf.rotation_matrix(float(remote_obj.get('yaw', 0.0)), [0, 1, 0]))
                    mesh.apply_translation(pos)
                    rt, rn = mesh_tris(mesh)
                    add(rt, rn, np.tile(np.asarray(color, float), (len(rt), 1)), np.zeros(len(rt)))
                except (TypeError, ValueError, OverflowError):
                    continue

        for peer_id in list(self.remote_planes):
            if peer_id not in active_remote_ids:
                self.remote_planes.pop(peer_id, None)

        engine_data = self.engine.render_data()
        if engine_data is not None:
            et, en, ec, el, eb = engine_data
            add(et, en, el, eb)

        if tri_parts:
            lamps = [light for light in self.world.lamp_lights if self.daylight < 0.82 and (light[0] - cam[0]) ** 2 + (light[2] - cam[2]) ** 2 < 42.0 ** 2]
            render_objects(s, np.concatenate(tri_parts), np.concatenate(nrm_parts), np.concatenate(cen_parts), np.concatenate(lit_parts), np.concatenate(bias_parts), cam, M, lamps)
        self.draw_smoke(cam, M)
        self.draw_hud()

    def draw_minimap(self):
        s = self.screen
        size = self.minimap.get_width()
        ox, oy = (W - size - 12, H - size - 12)
        s.blit(self.minimap, (ox, oy))
        sc = self.minimap_scale

        def P(x, z):
            return (int(ox + (x + MAP_HALF) * sc), int(oy + (MAP_HALF - z) * sc))

        for peer in self.remote_players.values():
            pygame.draw.circle(s, (255, 80, 80), P(peer['x'], peer['z']), 3)
        if self.driving is not None:
            pygame.draw.circle(s, (255, 150, 40), P(self.driving.x, self.driving.z), 3)
        if self.in_cave is not None:
            map_x, map_z = self.in_cave['mx'], self.in_cave['mz']
        else:
            map_x, map_z = self.px, self.pz
        mx_, my_ = P(map_x, map_z)
        tip = (mx_ + math.sin(self.pyaw) * 8, my_ - math.cos(self.pyaw) * 8)
        pygame.draw.line(s, (255, 255, 255), (mx_, my_), tip, 2)
        pygame.draw.circle(s, (40, 120, 255), (mx_, my_), 4)
        pygame.draw.circle(s, (255, 255, 255), (mx_, my_), 4, 1)
        label = self.small.render('MAP', True, (255, 255, 255))
        s.blit(label, (ox + 4, oy - 20))

    def draw_hud(self):
        s = self.screen
        if self.mode == 'ENGINE':
            draw_text(s, self.big, 'LERO ENGINE', (18, 10), (255, 255, 255))
            count = self.small.render('Objects: ' + str(len(self.engine.objects)), True, (255, 230, 100))
            s.blit(count, (W - 180, 12))
            status_text = 'PHYSICS: ON' if self.engine.playing else 'PHYSICS: OFF'
            status_color = (100, 255, 120) if self.engine.playing else (255, 255, 255)
            s.blit(self.small.render(status_text, True, status_color), (W - 180, 40))
            if 0 <= self.engine.selected < len(self.engine.objects):
                selected = self.engine.objects[self.engine.selected]
                s.blit(self.small.render('Selected: ' + selected['name'], True, (255, 230, 100)), (20, 45))
            return

        if self.driving is not None:
            mph = math.hypot(self.driving.vx, self.driving.vz) * MPH_PER_UNIT
            draw_text(s, self.mid, '%d MPH' % round(mph), (20, 12), (255, 255, 255))
            if self.drifting:
                draw_text(s, self.mid, 'DRIFT', (20, 56), (255, 180, 60))

        fps = self.small.render('%d fps' % self.clock.get_fps(), True, (255, 255, 255))
        s.blit(fps, (W - 80, 12))
        status = self.network.status
        if self.network.room_code:
            status += ' | Room: ' + self.network.room_code
        lan_color = (100, 255, 130) if self.network.status in ('HOSTING', 'CONNECTED') else (225, 225, 225)
        s.blit(self.small.render(status, True, lan_color), (W - 390, 42))
        player_count = self.small.render('Players: ' + str(len(self.remote_players) + 1), True, (255, 255, 255))
        s.blit(player_count, (W - 180, 68))
        if self.show_map:
            self.draw_minimap()

    # ------------------------------------------------------------ main loop
    def run(self):
        running = True
        while running:
            dt = min(self.clock.tick(60) / 1000.0, 0.05)
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_ESCAPE:
                        running = False
                    elif e.key == pygame.K_f and e.mod & pygame.KMOD_META:
                        self.mode = 'ENGINE' if self.mode == 'LERO' else 'LERO'
                    elif e.key == pygame.K_l and e.mod & pygame.KMOD_META:
                        self.quality = 1 if self.quality >= 4 else self.quality + 1
                        print('Graphics quality:', self.quality, '(1=highest, 4=fastest)')
                    elif self.mode == 'LERO' and e.key == pygame.K_m:
                        self.show_map = not self.show_map
                    elif self.mode == 'LERO' and e.key == pygame.K_g and self.driving is not None:
                        self.exit_car()
                    elif self.mode == 'LERO' and e.key == pygame.K_h:
                        self.start_host()
                    elif self.mode == 'LERO' and e.key == pygame.K_j:
                        self.join_lan()
                    elif self.mode == 'LERO' and e.key == pygame.K_x:
                        self.disconnect_lan()
                    elif self.mode == 'ENGINE':
                        if pygame.K_1 <= e.key <= pygame.K_6:
                            kind = e.key - pygame.K_0
                            forward = np.array([math.sin(self.cyaw), 0, math.cos(self.cyaw)])
                            spawn_pos = np.array([self.px, 1.0, self.pz]) + forward * 7
                            self.engine.spawn(kind, spawn_pos)
                        elif e.key == pygame.K_TAB:
                            self.engine.select_next()
                        elif e.key in (pygame.K_DELETE, pygame.K_BACKSPACE):
                            self.engine.delete_selected()
                        elif e.key == pygame.K_d and pygame.key.get_mods() & pygame.KMOD_CTRL:
                            self.engine.duplicate_selected()
                        elif e.key == pygame.K_F5:
                            self.engine.save()
                        elif e.key == pygame.K_F6:
                            self.engine.load()
                        elif e.key == pygame.K_p:
                            self.engine.playing = not self.engine.playing
                elif e.type == pygame.MOUSEMOTION and e.buttons[0] and self.mode == 'LERO':
                    self.cyaw += e.rel[0] * 0.006
                    self.cpitch = _clamp(self.cpitch + e.rel[1] * 0.004, -0.25, 1.3)
                elif e.type == pygame.MOUSEWHEEL and self.mode == 'LERO':
                    self.cdist = _clamp(self.cdist - e.y * 1.5, 6.0, 40.0)
            self.update(dt, pygame.key.get_pressed())
            self.draw(dt)
            pygame.display.flip()
            self._fps_timer += dt
            if self._fps_timer > 3.0:
                self._fps_timer = 0.0
                if self.clock.get_fps() < 20 and self.quality < 4:
                    self.quality += 1
        self.disconnect_lan()
        pygame.quit()


# The first-half launch is disabled so the final, complete Game definition runs once.
# =====================================================================
#  PIECE 2 of 2: rendering, engine mode, multiplayer, Game and main loop.
#  Paste this directly under Piece 1.
# =====================================================================


def draw_text(surf, font, text, pos, color):
    """Text with a dark shadow so it reads on any background."""
    x, y = pos
    surf.blit(font.render(text, True, (20, 26, 36)), (x + 2, y + 2))
    surf.blit(font.render(text, True, color), (x, y))


def load_texture(name, fallback_color, gain=1.0):
    path = find_asset(name)
    full = None
    small = None
    if path:
        try:
            surf = pygame.image.load(path).convert()
            small_surf = pygame.transform.smoothscale(surf, (max(1, surf.get_width() // 8), max(1, surf.get_height() // 8)))
            full = pygame.surfarray.array3d(surf).swapaxes(0, 1).astype(np.float32)
            small = pygame.surfarray.array3d(small_surf).swapaxes(0, 1).astype(np.float32)
        except Exception as exc:
            print('Could not load texture:', name, exc)
            full = None
            small = None
    if full is None:
        print('Texture not found:', name, '- using fallback color.')
        rng = np.random.default_rng(1)
        noise = rng.uniform(0.85, 1.15, (64, 64, 1))
        full = (np.array(fallback_color, np.float32) * noise).astype(np.float32)
        small = np.tile(np.array(fallback_color, np.float32), (8, 8, 1))
    return (np.clip(full * gain, 0, 255), np.clip(small * gain, 0, 255))


def sample(tex, u, v, dist):
    full, small = tex
    fh, fw = full.shape[:2]
    sh, sw = small.shape[:2]
    iu = np.floor(u * fw).astype(np.int64) % fw
    iv = np.floor(v * fh).astype(np.int64) % fh
    c0 = full[iv, iu]
    ju = np.floor(u * sw).astype(np.int64) % sw
    jv = np.floor(v * sh).astype(np.int64) % sh
    c1 = small[jv, ju]
    m = np.clip((dist - 12.0) / 35.0, 0, 1)[..., None].astype(np.float32)
    return c0 * (1 - m) + c1 * m


class Ground:
    """Paints the flat ground plane (y = 0) as a background. Hills and mountains are drawn as triangles on top."""

    def __init__(self):
        self.grass = load_texture(GRASS_FILE, (70, 120, 50), gain=1.3)
        self.road = load_texture(ROAD_FILE, (80, 80, 88), gain=1.15)
        self.sidewalk = np.array((196, 196, 190), np.float32)
        self.pad = np.array((150, 150, 155), np.float32)
        self.water = np.array((58, 112, 172), np.float32)
        self.sand = np.array((214, 198, 152), np.float32)
        self._grids = {}

    def grid(self, scale):
        if scale not in self._grids:
            gw, gh = (-(-W // scale), -(-H // scale))
            gx = (((np.arange(gw) + 0.5) * scale - HW) / FOCAL).astype(np.float32)
            gy = (-((np.arange(gh) + 0.5) * scale - HH) / FOCAL).astype(np.float32)
            self._grids[scale] = (gw, gh, gx, gy)
        return self._grids[scale]

    def render(self, screen, cam, M, horizon_y, scale=GROUND_SCALE, t=0.0):
        gw, gh, gxs, gys = self.grid(scale)
        row0 = int(max(0, min(gh, horizon_y / scale - 2)))
        if row0 >= gh:
            return
        n = gh - row0
        gx = gxs[None, :]
        gy = gys[row0:, None]
        r, u, f = M.astype(np.float32)
        dx = r[0] * gx + u[0] * gy + f[0]
        dy = r[1] * gx + u[1] * gy + f[1]
        dz = r[2] * gx + u[2] * gy + f[2]
        below = dy < -0.0001
        tt = np.where(below, -cam[1] / np.minimum(dy, -0.0001), 100000.0).astype(np.float32)
        X = cam[0] + dx * tt
        Z = cam[2] + dz * tt
        dist = tt * np.sqrt(1 + gx * gx + gy * gy)
        col = sample(self.grass, X / GRASS_TILE, Z / GRASS_TILE, dist)
        mott = (1.0 + 0.1 * np.sin(X * 0.021 + 1.3) * np.sin(Z * 0.017) + 0.07 * np.sin((X + Z) * 0.009 + 2.0)).astype(np.float32)
        col *= mott[..., None]
        reach = FOG_END + 20.0
        bands = []
        for axis, c, a0, a1, w in ROADS:
            c_across = cam[0] - c if axis == 'z' else cam[2] - c
            c_along = cam[2] if axis == 'z' else cam[0]
            if abs(c_across) > reach + w / 2 + SIDEWALK_W:
                continue
            if c_along < a0 - reach or c_along > a1 + reach:
                continue
            if axis == 'z':
                across, along = (X - c, Z)
            else:
                across, along = (Z - c, X)
            ok = (along > a0) & (along < a1)
            aa = np.abs(across)
            bands.append((across, along, aa, ok, w))
            col[ok & (aa >= w / 2) & (aa < w / 2 + SIDEWALK_W)] = self.sidewalk
        for across, along, aa, ok, w in bands:
            rm = ok & (aa < w / 2)
            if rm.any():
                col[rm] = sample(self.road, (across[rm] + w / 2) / w, along[rm] / ROAD_TILE_LEN, dist[rm])
        if abs(cam[0]) < reach and abs(cam[2] - 26) < reach:
            col[(np.abs(X) < 7) & (Z > 22) & (Z < ROAD_END_Z)] = self.pad
        for cx, cz, pr in PONDS:
            if math.hypot(cam[0] - cx, cam[2] - cz) > pr + reach:
                continue
            d2 = (X - cx) ** 2 + (Z - cz) ** 2
            shore = d2 < (pr + 4.0) ** 2
            if shore.any():
                col[shore] = self.sand
                lake = d2 < pr * pr
                ripple = (7.0 * np.sin(X * 0.45 + t * 1.6) * np.sin(Z * 0.38 + t * 1.1)).astype(np.float32)
                depth_t = np.clip(1.0 - d2 / (pr * pr), 0.0, 1.0).astype(np.float32)
                lake_col = self.water * (0.72 + 0.4 * depth_t)[..., None] + ripple[..., None]
                col[lake] = lake_col[lake]
        mix = np.clip((dist - FOG_START) / (FOG_END - FOG_START), 0, 1)[..., None]
        mix = np.where(below[..., None], mix, 1.0)
        col = col * (1 - mix) + FOG_COL * mix
        out = np.clip(col, 0, 255).astype(np.uint8)
        small = pygame.Surface((gw, n))
        pygame.surfarray.blit_array(small, np.ascontiguousarray(out.swapaxes(0, 1)))
        big = pygame.transform.smoothscale(small, (gw * scale, n * scale))
        screen.blit(big, (0, row0 * scale))


class PlayerModel:
    """The built-in rat, used if rartdd.obj can't be found."""

    def __init__(self):
        self.parts = []

        def add(mesh, color):
            tri, n = mesh_tris(mesh)
            self.parts.append((tri, n, np.array(color, float)))
        add(sphere(0, 0.85, 0, 0.85, 0.75), (125, 91, 66))
        add(sphere(0, 1.35, 0.62, 0.58), (145, 108, 79))
        add(sphere(-0.34, 1.18, 0.95, 0.28), (165, 125, 92))
        add(sphere(0.34, 1.18, 0.95, 0.28), (165, 125, 92))
        add(sphere(-0.38, 1.85, 0.48, 0.27, 1.3), (105, 70, 62))
        add(sphere(0.38, 1.85, 0.48, 0.27, 1.3), (105, 70, 62))
        add(sphere(-0.38, 1.87, 0.67, 0.16), (205, 125, 130))
        add(sphere(0.38, 1.87, 0.67, 0.16), (205, 125, 130))
        add(sphere(0, 1.12, 1.12, 0.27), (190, 150, 133))
        add(sphere(0, 1.17, 1.36, 0.105), (230, 120, 140))
        add(sphere(-0.25, 1.48, 1.03, 0.105), (20, 15, 15))
        add(sphere(0.25, 1.48, 1.03, 0.105), (20, 15, 15))
        add(sphere(-0.28, 1.52, 1.11, 0.035), (255, 255, 255))
        add(sphere(0.22, 1.52, 1.11, 0.035), (255, 255, 255))
        for x in (-0.48, 0.48):
            add(sphere(x, 0.18, 0.35, 0.25, 0.55), (95, 65, 53))
            add(sphere(x, 0.18, -0.35, 0.25, 0.55), (95, 65, 53))
        for i in range(8):
            z = -0.65 - i * 0.22
            x = math.sin(i * 0.45) * 0.12
            add(sphere(x, 0.55 - i * 0.025, z, 0.105 - i * 0.008), (165, 105, 105))

    def build(self, pos, yaw, swing):
        tris = []
        nrms = []
        cols = []
        biases = []
        R = tf.rotation_matrix(yaw, [0, 1, 0])[:3, :3]
        for tri, n, col in self.parts:
            tris.append(tri @ R.T + pos)
            nrms.append(n @ R.T)
            cols.append(np.tile(col, (len(tri), 1)))
            biases.append(np.zeros(len(tri)))
        return (np.concatenate(tris), np.concatenate(nrms), np.concatenate(cols), np.concatenate(biases))


class EngineScene:
    """Sandbox props you can spawn, push around and save. Props rest on the terrain."""
    COLORS = [(150, 150, 160), (180, 80, 60), (60, 130, 210), (70, 170, 90), (220, 180, 65), (120, 90, 160)]

    def __init__(self):
        self.objects = []
        self.selected = -1
        self.playing = True

    def spawn(self, kind, pos):
        color = self.COLORS[(kind - 1) % len(self.COLORS)]
        if kind == 1:
            mesh = trimesh.creation.box(extents=(2, 2, 2))
            name = 'Crate'
        elif kind == 2:
            mesh = trimesh.creation.cylinder(radius=0.8, height=2, sections=12)
            mesh.apply_transform(tf.rotation_matrix(-math.pi / 2, [1, 0, 0]))
            name = 'Barrel'
        elif kind == 3:
            mesh = trimesh.creation.icosphere(subdivisions=2, radius=1)
            name = 'Ball'
        elif kind == 4:
            mesh = trimesh.creation.cone(radius=0.9, height=2, sections=12)
            mesh.apply_transform(tf.rotation_matrix(-math.pi / 2, [1, 0, 0]))
            name = 'Cone'
        elif kind == 5:
            mesh = trimesh.creation.box(extents=(1, 4, 1))
            name = 'Pillar'
        else:
            mesh = trimesh.creation.box(extents=(3, 0.5, 3))
            name = 'Platform'
        self.objects.append({'name': name, 'mesh': mesh, 'pos': np.array(pos, float), 'color': color, 'yaw': 0.0, 'velocity': np.zeros(3, float), 'physics': True})
        self.selected = len(self.objects) - 1

    def select_next(self):
        if not self.objects:
            self.selected = -1
            return
        self.selected = (self.selected + 1) % len(self.objects)

    def delete_selected(self):
        if 0 <= self.selected < len(self.objects):
            self.objects.pop(self.selected)
            if self.objects:
                self.selected = min(self.selected, len(self.objects) - 1)
            else:
                self.selected = -1

    def duplicate_selected(self):
        if not 0 <= self.selected < len(self.objects):
            return
        old = self.objects[self.selected]
        new = {'name': old['name'] + ' Copy', 'mesh': old['mesh'].copy(), 'pos': old['pos'].copy() + np.array([2.0, 0, 0]), 'color': old['color'], 'yaw': old['yaw'], 'velocity': np.zeros(3, float), 'physics': old.get('physics', True)}
        self.objects.append(new)
        self.selected = len(self.objects) - 1

    def save(self):
        data = []
        for obj in self.objects:
            data.append({'name': obj['name'], 'pos': obj['pos'].tolist(), 'color': list(obj['color']), 'yaw': obj['yaw'], 'extents': obj['mesh'].extents.tolist(), 'physics': obj.get('physics', True)})
        with open('lero_scene.json', 'w') as f:
            json.dump(data, f, indent=2)
        print('Saved scene to lero_scene.json')

    def load(self):
        if not os.path.isfile('lero_scene.json'):
            print('No lero_scene.json found.')
            return
        with open('lero_scene.json', 'r') as f:
            data = json.load(f)
        self.objects.clear()
        for item in data:
            ext = item.get('extents', [2, 2, 2])
            mesh = trimesh.creation.box(extents=ext)
            self.objects.append({'name': item.get('name', 'Object'), 'mesh': mesh, 'pos': np.array(item['pos'], float), 'color': tuple(item['color']), 'yaw': float(item.get('yaw', 0)), 'velocity': np.zeros(3, float), 'physics': bool(item.get('physics', True))})
        self.selected = len(self.objects) - 1
        print('Loaded scene.')

    def update(self, dt, keys):
        if self.playing:
            gravity = 22.0
            for obj in self.objects:
                if not obj.get('physics', True):
                    continue
                velocity = obj['velocity']
                velocity[1] -= gravity * dt
                obj['pos'] += velocity * dt
                half_y = float(obj['mesh'].extents[1]) * 0.5
                floor = ground_h(obj['pos'][0], obj['pos'][2])
                if obj['pos'][1] < floor + half_y:
                    obj['pos'][1] = floor + half_y
                    velocity[1] = -velocity[1] * 0.16 if abs(velocity[1]) > 1.2 else 0.0
                    velocity[0] *= 0.88
                    velocity[2] *= 0.88
            for i, a in enumerate(self.objects):
                ea = np.asarray(a['mesh'].extents, float)
                ca, sa = (abs(math.cos(a['yaw'])), abs(math.sin(a['yaw'])))
                ahx = (ea[0] * ca + ea[2] * sa) * 0.5
                ahz = (ea[2] * ca + ea[0] * sa) * 0.5
                for b in self.objects[i + 1:]:
                    eb = np.asarray(b['mesh'].extents, float)
                    cb, sb = (abs(math.cos(b['yaw'])), abs(math.sin(b['yaw'])))
                    bhx = (eb[0] * cb + eb[2] * sb) * 0.5
                    bhz = (eb[2] * cb + eb[0] * sb) * 0.5
                    delta = b['pos'] - a['pos']
                    overlap = np.array([ahx + bhx - abs(delta[0]), (ea[1] + eb[1]) * 0.5 - abs(delta[1]), ahz + bhz - abs(delta[2])])
                    if np.all(overlap > 0):
                        ga = ground_h(a['pos'][0], a['pos'][2]) + ea[1] * 0.5 + 0.03
                        gb = ground_h(b['pos'][0], b['pos'][2]) + eb[1] * 0.5 + 0.03
                        both_grounded = a['pos'][1] <= ga and b['pos'][1] <= gb
                        if both_grounded:
                            axis = 0 if overlap[0] <= overlap[2] else 2
                        else:
                            axis = int(np.argmin(overlap))
                        sign = 1.0 if delta[axis] >= 0 else -1.0
                        correction = overlap[axis] * 0.5 + 0.001
                        a['pos'][axis] -= sign * correction
                        b['pos'][axis] += sign * correction
                        if axis == 1:
                            a['velocity'][1] = 0.0
                            b['velocity'][1] = 0.0
                        else:
                            a['velocity'][axis] *= 0.55
                            b['velocity'][axis] *= 0.55
            return
        if not 0 <= self.selected < len(self.objects):
            return
        obj = self.objects[self.selected]
        move = 10.0 * dt
        if keys[pygame.K_LEFT]:
            obj['pos'][0] -= move
        if keys[pygame.K_RIGHT]:
            obj['pos'][0] += move
        if keys[pygame.K_UP]:
            obj['pos'][2] += move
        if keys[pygame.K_DOWN]:
            obj['pos'][2] -= move
        if keys[pygame.K_PAGEUP]:
            obj['pos'][1] += move
        if keys[pygame.K_PAGEDOWN]:
            obj['pos'][1] = max(obj['mesh'].extents[1] / 2, obj['pos'][1] - move)
        if keys[pygame.K_q]:
            obj['yaw'] -= 1.8 * dt
        if keys[pygame.K_e]:
            obj['yaw'] += 1.8 * dt

    def render_data(self):
        if not self.objects:
            return None
        tris = []
        nrms = []
        cols = []
        biases = []
        for i, obj in enumerate(self.objects):
            mesh = obj['mesh'].copy()
            mesh.apply_transform(tf.rotation_matrix(obj['yaw'], [0, 1, 0]))
            mesh.apply_translation(obj['pos'])
            tri, n = mesh_tris(mesh)
            color = (255, 220, 55) if i == self.selected else obj['color']
            tris.append(tri)
            nrms.append(n)
            cols.append(np.tile(np.array(color, float), (len(tri), 1)))
            biases.append(np.zeros(len(tri)))
        tri = np.concatenate(tris)
        return (tri, np.concatenate(nrms), tri.mean(axis=1), np.concatenate(cols), np.concatenate(biases))


def _read_pos(packet):
    """Server sends position=None until a player has sent their first update."""
    pos = packet.get('position') or packet.get('state') or {}
    if not isinstance(pos, dict):
        pos = {}
    return {
        'x': float(pos.get('x', 0)),
        'y': float(pos.get('y', 0)),
        'z': float(pos.get('z', 0)),
        'yaw': float(pos.get('yaw', 0)),
        'name': 'Player',
        'vehicle': pos.get('vehicle') if isinstance(pos.get('vehicle'), dict) else None,
        'engine_objects': pos.get('engine_objects', []) if isinstance(pos.get('engine_objects', []), list) else []
    }


class LEROMultiplayer:
    """Cross-platform WebSocket room-code multiplayer."""

    def __init__(self):
        self.running = False
        self.is_host = False
        self.local_id = str(uuid.uuid4())
        self.local_state = {'x': 0.0, 'y': 0.0, 'z': 0.0, 'yaw': 0.0}
        self.remote_players = {}
        self.events = queue.Queue()
        self.ws = None
        self.ws_thread = None
        self.send_lock = threading.Lock()
        self.last_send = 0.0
        self.status = 'OFFLINE'
        self.room_code = ''
        self._intentional_close = False
        self._pending_action = None

    def _start_connection(self, action, is_host):
        if self.running or self.ws is not None:
            self.disconnect()
        self.is_host = is_host
        self.room_code = ''
        self.remote_players.clear()
        self._intentional_close = False
        self._pending_action = action
        self.status = 'CONNECTING'
        self.running = True
        self.ws = websocket.WebSocketApp(SERVER_URL, on_open=self._on_open, on_message=self._on_message, on_error=self._on_error, on_close=self._on_close)
        self.ws_thread = threading.Thread(target=self.ws.run_forever, kwargs={'ping_interval': 25, 'ping_timeout': 10, 'sslopt': {'cert_reqs': ssl.CERT_REQUIRED, 'ca_certs': certifi.where()}}, daemon=True)
        self.ws_thread.start()

    def create_room(self):
        self.local_id = str(uuid.uuid4())
        self._start_connection({'type': 'create', 'id': self.local_id}, True)

    def join_room(self, room_code):
        code = str(room_code).strip().upper()
        if not code:
            raise ValueError('No room code was entered.')
        self.local_id = str(uuid.uuid4())
        self._start_connection({'type': 'join', 'room': code, 'id': self.local_id}, False)

    def _on_open(self, ws):
        action = self._pending_action
        if action:
            try:
                ws.send(json.dumps(action))
            except Exception as exc:
                self.events.put({'type': 'error', 'message': str(exc)})

    def _on_message(self, ws, message):
        try:
            self.events.put(json.loads(message))
        except (ValueError, TypeError):
            pass

    def _on_error(self, ws, error):
        self.events.put({'type': 'error', 'message': str(error)})

    def _on_close(self, ws, close_status_code, close_msg):
        self.events.put({'type': 'closed'})

    def _send(self, packet):
        ws = self.ws
        if ws is None:
            return False
        try:
            with self.send_lock:
                if ws.sock and ws.sock.connected:
                    ws.send(json.dumps(packet, separators=(',', ':')))
                    return True
        except Exception as exc:
            self.events.put({'type': 'error', 'message': str(exc)})
        return False

    def process_events(self):
        while True:
            try:
                packet = self.events.get_nowait()
            except queue.Empty:
                break
            kind = packet.get('type')
            if kind == 'created':
                self.room_code = str(packet.get('room', ''))
                self.status = 'HOSTING'
                self.is_host = True
                print('LERO room created:', self.room_code)
            elif kind == 'joined':
                self.room_code = str(packet.get('room', ''))
                self.status = 'CONNECTED'
                self.is_host = False
                updated = {}
                for player in packet.get('players', []):
                    pid = str(player.get('id', ''))
                    if not pid or pid == self.local_id:
                        continue
                    updated[pid] = _read_pos(player)
                self.remote_players = updated
                print('Joined LERO room:', self.room_code)
            elif kind == 'player_joined':
                pid = str(packet.get('id', ''))
                if pid and pid != self.local_id:
                    self.remote_players.setdefault(pid, _read_pos({}))
            elif kind == 'state':
                pid = str(packet.get('id', ''))
                if pid and pid != self.local_id:
                    self.remote_players[pid] = _read_pos(packet)
            elif kind == 'left':
                self.remote_players.pop(str(packet.get('id', '')), None)
            elif kind == 'error':
                self.status = 'CONNECTION FAILED'
                print('Multiplayer error:', packet.get('message', 'Unknown error'))
            elif kind == 'closed':
                if not self._intentional_close and self.running:
                    self.status = 'DISCONNECTED'
                    self.running = False
                    self.remote_players.clear()

    def update_local(self, x, y, z, yaw, extra_state=None):
        self.process_events()
        self.local_state = {'x': float(x), 'y': float(y), 'z': float(z), 'yaw': float(yaw)}
        if isinstance(extra_state, dict):
            self.local_state.update(extra_state)
        now = time.monotonic()
        if self.running and (now - self.last_send >= NETWORK_SEND_INTERVAL):
            self.last_send = now
            self._send({'type': 'state', 'position': dict(self.local_state)})

    def get_remote_players(self):
        self.process_events()
        return {pid: dict(state) for pid, state in self.remote_players.items()}

    def disconnect(self):
        self._intentional_close = True
        self.running = False
        ws = self.ws
        self.ws = None
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        self.remote_players.clear()
        self.room_code = ''
        self.is_host = False
        self.status = 'OFFLINE'
        print('Multiplayer disconnected.')

    def close(self):
        self.disconnect()


def emit(surf, pts, color):
    """Draw a polygon that may cross the near plane by clipping it first."""
    n = len(pts)
    inside = [p[2] >= NEAR for p in pts]
    if all(inside):
        poly = pts
    elif not any(inside):
        return
    else:
        poly = []
        for k in range(n):
            a = pts[k]
            b = pts[(k + 1) % n]
            ia = inside[k]
            ib = inside[(k + 1) % n]
            if ia:
                poly.append(a)
            if ia != ib:
                t = (NEAR - a[2]) / (b[2] - a[2])
                poly.append([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, NEAR])
        if len(poly) < 3:
            return
    pygame.draw.polygon(surf, color, [(HW + p[0] / p[2] * FOCAL, HH - p[1] / p[2] * FOCAL) for p in poly])


def fog_mix(dist):
    return np.clip((dist - FOG_START) / (FOG_END - FOG_START), 0, 1)[:, None]


def render_objects(surf, tri, nrm, cen, lit, bias, cam, M, lamp_lights=()):
    """Painter's-algorithm renderer for every triangle in the scene."""
    to_cam = cam - cen
    dist = np.linalg.norm(to_cam, axis=1)
    keep = ((nrm * to_cam).sum(axis=1) > 0) & (dist < CULL_DIST)
    idx = np.nonzero(keep)[0]
    if len(idx) == 0:
        return
    P = (tri[idx] - cam) @ M.T
    ok = P[:, :, 2].max(axis=1) > NEAR
    idx = idx[ok]
    P = P[ok]
    if len(idx) == 0:
        return
    depth = P.mean(axis=1)[:, 2] - bias[idx]
    mix = fog_mix(dist[idx])
    col = lit[idx] * (1 - mix) + FOG_COL * mix
    for light_pos in lamp_lights:
        lp = np.asarray(light_pos, float)
        light_dist = np.linalg.norm(cen[idx] - lp[None, :], axis=1)
        influence = np.clip(1.0 - light_dist / 24.0, 0.0, 1.0) ** 2
        col += influence[:, None] * np.array([245.0, 178.0, 92.0])[None, :] * 1.15
    col = np.clip(col, 0, 255).astype(int)
    full = P[:, :, 2].min(axis=1) >= NEAR
    z = np.where(P[:, :, 2] < NEAR, NEAR, P[:, :, 2])
    sx = HW + P[:, :, 0] / z * FOCAL
    sy = HH - P[:, :, 1] / z * FOCAL
    off = (sx.max(axis=1) < 0) | (sx.min(axis=1) > W) | (sy.max(axis=1) < 0) | (sy.min(axis=1) > H)
    show = ~(off & full)
    order = np.argsort(-depth)
    order = order[show[order]]
    sp = np.stack([sx, sy], axis=2)[order].tolist()
    cols = col[order].tolist()
    fulls = full[order].tolist()
    Pl = P[order]
    draw = pygame.draw.polygon
    for i in range(len(order)):
        if fulls[i]:
            draw(surf, cols[i], sp[i])
        else:
            emit(surf, Pl[i].tolist(), cols[i])


def build_minimap(world):
    """A pre-drawn map. Mountains are grey, cabins are orange, caves are black."""
    size = 150
    sc = size / (2 * MAP_HALF)
    surf = pygame.Surface((size, size))
    surf.fill((74, 132, 62))

    def P(x, z):
        return (int((x + MAP_HALF) * sc), int((MAP_HALF - z) * sc))
    for mx, mz, R, top in MOUNTAINS:
        pygame.draw.circle(surf, (110, 104, 100), P(mx, mz), max(2, int(R * sc)))
    for cx, cz, r in PONDS:
        pygame.draw.circle(surf, (70, 120, 190), P(cx, cz), max(2, int(r * sc)))
    for axis, c, a0, a1, w in ROADS:
        if axis == 'z':
            pygame.draw.line(surf, (125, 125, 132), P(c, a0), P(c, a1), 2)
        else:
            pygame.draw.line(surf, (125, 125, 132), P(a0, c), P(a1, c), 2)
    for x, z in world.house_dots:
        px, py = P(x, z)
        if 0 <= px < size and 0 <= py < size:
            surf.set_at((px, py), (240, 230, 200))
    for x, z in world.cabin_dots:
        px, py = P(x, z)
        if 0 <= px < size and 0 <= py < size:
            surf.set_at((px, py), (170, 110, 60))
    for cv in world.caves:
        px, py = P(cv['mx'], cv['mz'])
        if 0 <= px < size and 0 <= py < size:
            pygame.draw.circle(surf, (20, 18, 20), (px, py), 2)
    for x, z in world.landmarks:
        pygame.draw.circle(surf, (225, 70, 60), P(x, z), 2)
    pygame.draw.circle(surf, (255, 215, 60), P(*world.hero), 3)
    pygame.draw.rect(surf, (255, 255, 255), surf.get_rect(), 1)
    return (surf, sc)


class Game:

    def __init__(self):
        pygame.init()
        pygame.display.set_caption('LERO')
        self.screen = pygame.display.set_mode((W, H))
        self.clock = pygame.time.Clock()
        self.big = pygame.font.Font(None, 84)
        self.mid = pygame.font.Font(None, 48)
        self.small = pygame.font.Font(None, 26)
        t0 = time.time()
        self.world = World()
        self.caves = self.world.caves
        print('World generated in %.1fs' % (time.time() - t0))
        self.cars = [Car(x, z, h, c) for x, z, h, c in self.world.car_spots]
        for car in self.cars:
            car.y = ground_h(car.x, car.z)
        self.driving = None
        self.plane = None
        self.flying = False
        self.drifting = False
        self.exit_cooldown = 0.0
        self.in_cave = None
        self.smoke = []
        self.ground = Ground()
        self.minimap, self.minimap_scale = build_minimap(self.world)
        self.show_map = True
        self.fallback_model = PlayerModel()
        self.custom_rat = CustomRat()
        self.model = self.custom_rat if self.custom_rat.loaded else self.fallback_model
        self.model_yaw_offset = math.pi if self.custom_rat.loaded else 0.0
        self.engine = EngineScene()
        self.mode = 'LERO'
        self.px = 0.0
        self.py = 0.0
        self.pz = -20.0
        self.vy = 0.0
        self.grounded = True
        self.floor = 0.0
        self.pyaw = 0.0
        self.walk_t = 0.0
        self.amp = 0.0
        self.swing = 0.0
        self.hy = HH
        self.time = 0.0
        self.day_phase = 0.25
        self.daylight = 1.0
        self.sun_dir = SUN_DIR.copy()
        self.lamp_glow_layer = pygame.Surface((W, H), pygame.SRCALPHA)
        self.smoke_layer = pygame.Surface((W, H), pygame.SRCALPHA)
        self.quality = GROUND_SCALE
        self._fps_timer = 0.0
        self.cyaw = 0.0
        self.cpitch = 0.32
        self.cdist = 15.0
        self.network = LEROMultiplayer()
        self.remote_players = {}
        self.glow = pygame.Surface((320, 320), pygame.SRCALPHA)
        for r in range(160, 0, -4):
            a = int(120 * (1 - r / 160) ** 2.2)
            pygame.draw.circle(self.glow, (255, 245, 200, a), (160, 160), r)
        rnd = random.Random(3)
        self.clouds = [[rnd.uniform(-math.pi, math.pi), rnd.uniform(0.2, 0.6), rnd.uniform(0.07, 0.14)] for _ in range(13)]

    # ------------------------------------------------------------ network
    def disconnect_lan(self):
        self.network.disconnect()
        self.remote_players.clear()

    def start_host(self):
        try:
            self.network.create_room()
            print('--------------------------------')
            print('CONNECTING TO LERO MULTIPLAYER')
            print('Server:', SERVER_URL)
            print('Your room code will appear on screen.')
            print('--------------------------------')
        except Exception as exc:
            self.network.status = 'CONNECTION FAILED'
            print('Could not create LERO room:', exc)

    def prompt_room_code(self):
        entered = ''
        active = True
        pygame.key.start_text_input()
        while active:
            self.screen.fill((18, 22, 32))
            title = self.big.render('JOIN LERO ROOM', True, (255, 255, 255))
            self.screen.blit(title, (30, 40))
            instructions = ['Enter the room code from the host computer.', 'Room codes are not IP addresses.', 'ENTER = Join     ESC = Cancel']
            for i, line in enumerate(instructions):
                text = self.small.render(line, True, (210, 220, 235))
                self.screen.blit(text, (35, 150 + i * 35))
            pygame.draw.rect(self.screen, (35, 45, 62), (35, 290, 650, 55), border_radius=8)
            pygame.draw.rect(self.screen, (90, 180, 230), (35, 290, 650, 55), 2, border_radius=8)
            address_text = self.big.render(entered.upper(), True, (255, 255, 255))
            self.screen.blit(address_text, (48, 292))
            pygame.display.flip()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    active = False
                    entered = ''
                elif event.type == pygame.TEXTINPUT:
                    if len(entered) < 20:
                        entered += event.text
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        active = False
                        entered = ''
                    elif event.key == pygame.K_RETURN:
                        active = False
                    elif event.key == pygame.K_BACKSPACE:
                        entered = entered[:-1]
            self.clock.tick(30)
        pygame.key.stop_text_input()
        return entered.strip().upper()

    def join_lan(self):
        room_code = self.prompt_room_code()
        if not room_code:
            return
        try:
            self.network.join_room(room_code)
            print('Connecting to LERO room:', room_code)
        except Exception as exc:
            self.network.status = 'CONNECTION FAILED'
            print('Could not join LERO room:', exc)

    def update_network(self, dt):
        vehicle = None
        if self.driving is not None:
            car = self.driving
            vehicle = {
                'type': 'car', 'x': float(car.x), 'y': float(car.y),
                'z': float(car.z), 'yaw': float(car.h),
                'color': int(car.color)
            }
        elif self.flying and self.plane is not None:
            plane = self.plane
            vehicle = {
                'type': 'plane', 'x': float(plane.x), 'y': float(plane.y),
                'z': float(plane.z), 'yaw': float(plane.yaw),
                'pitch': float(plane.pitch)
            }

        engine_objects = []
        for obj in self.engine.objects[:64]:
            engine_objects.append({
                'name': str(obj.get('name', 'Object'))[:40],
                'pos': [float(v) for v in obj['pos']],
                'color': [int(_clamp(int(c), 0, 255)) for c in obj['color']],
                'yaw': float(obj.get('yaw', 0.0)),
                'extents': [max(0.1, float(v)) for v in obj['mesh'].extents],
                'physics': bool(obj.get('physics', True))
            })

        self.network.update_local(
            self.px, self.py, self.pz, self.pyaw,
            {'vehicle': vehicle, 'engine_objects': engine_objects}
        )
        self.remote_players = self.network.get_remote_players()

    # ------------------------------------------------------------ caves
    def enter_cave(self, cv):
        self.in_cave = cv
        self.px = cv['ix']
        self.pz = cv['iz'] + 2.0
        self.py = 0.0
        self.vy = 0.0
        self.grounded = True
        self.floor = 0.0
        self.pyaw = math.pi
        self.cyaw = math.pi

    def exit_cave(self):
        cv = self.in_cave
        self.in_cave = None
        self.px = cv['mx'] - cv['dx'] * 3.5
        self.pz = cv['mz'] - cv['dz'] * 3.5
        self.py = ground_h(self.px, self.pz)
        self.floor = self.py
        self.vy = 0.0
        self.grounded = True
        self.pyaw = math.atan2(-cv['dx'], -cv['dz'])
        self.cyaw = self.pyaw

    # ------------------------------------------------------------ cars
    def enter_car(self, car):
        car.occupied = True
        self.driving = car
        self.drifting = False
        self.px, self.pz = car.x, car.z
        self.py = car.y
        self.floor = car.y
        self.pyaw = car.h
        self.cyaw = car.h
        self.amp = 0.0

    def exit_car(self):
        car = self.driving
        if car is None:
            return
        rx, rz = math.cos(car.h), -math.sin(car.h)
        ex, ez = car.x + rx * CAR_EXIT_GAP, car.z + rz * CAR_EXIT_GAP
        side = 1.0
        if self.world.collider_hit(ex, ez, 1.0) or water_depth_at(ex, ez) > 0.2:
            ex, ez = car.x - rx * CAR_EXIT_GAP, car.z - rz * CAR_EXIT_GAP
            side = -1.0
        self.px, self.pz = ex, ez
        self.py = ground_h(ex, ez)
        self.floor = self.py
        self.vy = 0.0
        self.grounded = True
        self.pyaw = math.atan2(rx * side, rz * side)
        car.occupied = False
        car.vx = 0.0
        car.vz = 0.0
        self.driving = None
        self.drifting = False
        self.exit_cooldown = EXIT_COOLDOWN

    def try_enter_car(self):
        if self.exit_cooldown > 0.0:
            return
        for car in self.cars:
            if car.occupied:
                continue
            for cx, cz in car_centers(car.x, car.z, car.h):
                if math.hypot(self.px - cx, self.pz - cz) < CAR_CIRCLE_R + PLAYER_R + CAR_ENTER_EXTRA:
                    self.enter_car(car)
                    return

    def resolve_car(self, car, nx, nz):
        """Keep a car out of buildings, trees, rocks, ponds, other cars and off the map edge."""
        hit = None
        ground = ground_h(nx, nz)
        h = car.h
        fx, fz = math.sin(h), math.cos(h)
        for _ in range(2):
            for side in (1.0, -1.0):
                cx = nx + fx * side
                cz = nz + fz * side
                for x0, x1, z0, z1, top in self.world.near(cx, cz):
                    if top < ground + 0.3:
                        continue
                    r = push_out_of_rect(cx, cz, CAR_CIRCLE_R, x0, x1, z0, z1)
                    if r is not None:
                        nx += r[0]
                        nz += r[1]
                        cx += r[0]
                        cz += r[1]
                        hit = (r[2], r[3])
            for pcx, pcz, pr in PONDS:
                dx = nx - pcx
                dz = nz - pcz
                d = math.hypot(dx, dz)
                lim = pr + CAR_CIRCLE_R
                if 1e-6 < d < lim:
                    push = lim - d
                    nx += dx / d * push
                    nz += dz / d * push
                    hit = (dx / d, dz / d)
            for other in self.cars:
                if other is car:
                    continue
                ofx, ofz = math.sin(other.h), math.cos(other.h)
                for oside in (1.0, -1.0):
                    ox = other.x + ofx * oside
                    oz = other.z + ofz * oside
                    for side in (1.0, -1.0):
                        cx = nx + fx * side
                        cz = nz + fz * side
                        dx = cx - ox
                        dz = cz - oz
                        d = math.hypot(dx, dz)
                        if 1e-6 < d < 2 * CAR_CIRCLE_R:
                            push = 2 * CAR_CIRCLE_R - d
                            nx += dx / d * push
                            nz += dz / d * push
                            hit = (dx / d, dz / d)
            edge = MAP_HALF - 8.0
            if nx > edge:
                nx = edge
                hit = (-1.0, 0.0)
            elif nx < -edge:
                nx = -edge
                hit = (1.0, 0.0)
            if nz > edge:
                nz = edge
                hit = (0.0, -1.0)
            elif nz < -edge:
                nz = -edge
                hit = (0.0, 1.0)
        return nx, nz, hit

    def update_car(self, car, dt, keys):
        K = pygame
        gas = keys[K.K_w] or keys[K.K_UP]
        brake = keys[K.K_s] or keys[K.K_DOWN]
        steer = (1.0 if (keys[K.K_d] or keys[K.K_RIGHT]) else 0.0) - (1.0 if (keys[K.K_a] or keys[K.K_LEFT]) else 0.0)
        hb = bool(keys[K.K_SPACE])
        h = car.h
        fx, fz = math.sin(h), math.cos(h)
        rx, rz = math.cos(h), -math.sin(h)
        vf = car.vx * fx + car.vz * fz
        vl = car.vx * rx + car.vz * rz

        # Slope along the direction of travel. Uphill pulls back, downhill pushes forward.
        ahead = ground_h(car.x + fx * 1.5, car.z + fz * 1.5)
        behind = ground_h(car.x - fx * 1.5, car.z - fz * 1.5)
        grade = (ahead - behind) / 3.0
        vf -= grade * CAR_SLOPE_PULL * dt

        if gas:
            if vf < -0.5:
                vf += CAR_BRAKE * dt
            else:
                climb = max(0.0, 1.0 - max(0.0, grade) / CAR_MAX_GRADE)
                taper = max(0.12, 1.0 - max(vf, 0.0) / CAR_TOP)
                vf += CAR_ACCEL * climb * taper * dt
        elif brake:
            if vf > 0.5:
                vf -= CAR_BRAKE * dt
            else:
                vf -= CAR_ACCEL * 0.5 * dt
        elif abs(vf) < 0.8 and abs(grade) < 0.2:
            vf = 0.0
        else:
            vf -= vf * CAR_COAST * dt

        if hb:
            vf -= vf * 0.25 * dt
        vf = _clamp(vf, -CAR_REV_TOP, CAR_TOP)

        # Tyre grip. The handbrake drops grip, so the back end slides.
        grip = CAR_DRIFT_GRIP if hb else CAR_GRIP
        vl *= math.exp(-grip * dt)
        if hb:
            cap = 0.8 * abs(vf) + 1.0
            vl = _clamp(vl, -cap, cap)
        drifting = hb and abs(vf) > 6.0 and abs(vl) > 2.5

        # Steering only works while moving, and reverses when reversing.
        speed_factor = min(1.0, abs(vf) / 7.0)
        direction = 1.0 if vf >= 0 else -1.0
        turn = CAR_TURN * steer * speed_factor * direction
        if hb:
            turn *= 1.35

        car.vx = fx * vf + rx * vl
        car.vz = fz * vf + rz * vl
        car.h += turn * dt

        nx = car.x + car.vx * dt
        nz = car.z + car.vz * dt
        nx, nz, hit = self.resolve_car(car, nx, nz)
        if hit is not None:
            nxn, nzn = hit
            vn = car.vx * nxn + car.vz * nzn
            if vn < 0:
                car.vx -= 1.2 * vn * nxn
                car.vz -= 1.2 * vn * nzn
                car.vx *= 0.75
                car.vz *= 0.75
        car.x, car.z = nx, nz
        car.y = ground_h(nx, nz)

        self.drifting = drifting
        if drifting and random.random() < 0.7:
            side = 1.0 if random.random() < 0.5 else -1.0
            self.smoke.append([car.x - fx * 1.6 + rx * side * 0.9, car.y + 0.25, car.z - fz * 1.6 + rz * side * 0.9, SMOKE_LIFE])

    def update_driving(self, dt, keys):
        car = self.driving
        self.update_car(car, dt, keys)
        self.px = car.x
        self.pz = car.z
        self.py = car.y
        self.floor = car.y
        self.grounded = True
        self.vy = 0.0
        self.amp = 0.0
        self.swing = 0.0
        self.pyaw = car.h
        if not (keys[pygame.K_q] or keys[pygame.K_e]):
            self.cyaw += angle_diff(car.h, self.cyaw) * min(1.0, 2.0 * dt)

    def enter_plane(self):
        if self.driving is not None:
            return
        if self.plane is None:
            fx, fz = math.sin(self.cyaw), math.cos(self.cyaw)
            x, z = self.px + fx * 8.0, self.pz + fz * 8.0
            self.plane = Plane(x, ground_h(x, z), z, self.cyaw)
        self.flying = True
        self.px, self.py, self.pz = self.plane.x, self.plane.y, self.plane.z
        self.pyaw = self.plane.yaw
        self.vy = 0.0
        self.grounded = True
        print('Plane ready: W/S throttle, A/D turn, UP/DOWN pitch, G exits after landing.')

    def exit_plane(self):
        if not self.flying or self.plane is None:
            return
        ground = ground_h(self.plane.x, self.plane.z)
        if self.plane.y > ground + 1.2 or self.plane.speed > 3.0:
            print('Land and slow the plane before exiting.')
            return
        self.flying = False
        self.px = self.plane.x - math.sin(self.plane.yaw) * 3.0
        self.pz = self.plane.z - math.cos(self.plane.yaw) * 3.0
        self.py = ground_h(self.px, self.pz)
        self.floor = self.py
        self.vy = 0.0
        self.grounded = True
        self.pyaw = self.plane.yaw
        self.exit_cooldown = EXIT_COOLDOWN

    def update_plane(self, dt, keys):
        plane = self.plane
        if plane is None:
            self.flying = False
            return
        if keys[pygame.K_w]:
            plane.speed += 18.0 * dt
        elif keys[pygame.K_s]:
            plane.speed -= 26.0 * dt
        else:
            plane.speed -= 0.65 * dt
        plane.speed = _clamp(plane.speed, 0.0, 70.0)
        pitch_input = int(bool(keys[pygame.K_UP])) - int(bool(keys[pygame.K_DOWN]))
        plane.pitch = _clamp(plane.pitch + pitch_input * 0.58 * dt, -0.38, 0.48)
        if pitch_input == 0:
            plane.pitch *= max(0.0, 1.0 - 0.32 * dt)
        steer = int(bool(keys[pygame.K_d] or keys[pygame.K_RIGHT])) - int(bool(keys[pygame.K_a] or keys[pygame.K_LEFT]))
        plane.yaw += steer * min(1.0, plane.speed / 12.0) * 0.78 * dt
        lift = 9.8 * (plane.speed / 42.0) ** 2
        plane.vy += (lift + plane.speed * math.sin(plane.pitch) * 0.55 - 9.8) * dt
        plane.vy = _clamp(plane.vy, -24.0, 24.0)
        plane.x += math.sin(plane.yaw) * plane.speed * dt
        plane.z += math.cos(plane.yaw) * plane.speed * dt
        plane.y += plane.vy * dt
        ground = ground_h(plane.x, plane.z)
        if plane.y <= ground:
            plane.y = ground
            if plane.vy < 0.0:
                plane.vy = 0.0
            if plane.speed < 20.0:
                plane.pitch = max(0.0, plane.pitch)
        self.px, self.py, self.pz = plane.x, plane.y, plane.z
        self.floor = ground
        self.pyaw = plane.yaw
        self.grounded = plane.y <= ground + 0.02
        self.amp = 0.0
        self.swing = 0.0

    def update_smoke(self, dt):
        alive = []
        for p in self.smoke:
            p[3] -= dt
            p[1] += 0.5 * dt
            if p[3] > 0:
                alive.append(p)
        self.smoke = alive[-160:]

    # ------------------------------------------------------------ walking
    def update_walking(self, dt, keys):
        K = pygame
        ix = int(bool(keys[K.K_d] or keys[K.K_RIGHT])) - int(bool(keys[K.K_a] or keys[K.K_LEFT]))
        iz = int(bool(keys[K.K_w] or keys[K.K_UP])) - int(bool(keys[K.K_s] or keys[K.K_DOWN]))
        running = keys[K.K_LSHIFT] or keys[K.K_RSHIFT]
        wade = water_depth_at(self.px, self.pz) / WATER_DEPTH if self.in_cave is None else 0.0
        speed = (RUN_SPEED if running else SPEED) * (1.0 - 0.45 * wade)
        moving = ix != 0 or iz != 0
        if moving:
            fx = math.sin(self.cyaw)
            fz = math.cos(self.cyaw)
            rx = math.cos(self.cyaw)
            rz = -math.sin(self.cyaw)
            dx = fx * iz + rx * ix
            dz = fz * iz + rz * ix
            ln = math.hypot(dx, dz)
            dx /= ln
            dz /= ln
            self.px += dx * speed * dt
            self.pz += dz * speed * dt
            target = math.atan2(dx, dz)
            self.pyaw += angle_diff(target, self.pyaw) * min(1.0, 14 * dt)

        cv = self.in_cave
        if cv is not None:
            if self.pz < cv['iz'] - 9.0 and abs(self.px - cv['ix']) < 3.0:
                self.exit_cave()
                return
            self.px = _clamp(self.px, cv['ix'] - 9.2, cv['ix'] + 9.2)
            self.pz = _clamp(self.pz, cv['iz'] - 9.2, cv['iz'] + 9.2)
        else:
            edge = MAP_HALF - 8
            self.px = _clamp(self.px, -edge, edge)
            self.pz = _clamp(self.pz, -edge, edge)
            if moving:
                for cave in self.caves:
                    if math.hypot(self.px - cave['mx'], self.pz - cave['mz']) < CAVE_ENTER_DIST:
                        self.enter_cave(cave)
                        break

        r = PLAYER_R
        for x0, x1, z0, z1, top in self.world.near(self.px, self.pz):
            if self.py < top - 0.05 and x0 - r < self.px < x1 + r and z0 - r < self.pz < z1 + r:
                pen = (self.px - (x0 - r), x1 + r - self.px, self.pz - (z0 - r), z1 + r - self.pz)
                k = pen.index(min(pen))
                if k == 0:
                    self.px = x0 - r
                elif k == 1:
                    self.px = x1 + r
                elif k == 2:
                    self.pz = z0 - r
                else:
                    self.pz = z1 + r

        if self.in_cave is None:
            floor = ground_h(self.px, self.pz) - water_depth_at(self.px, self.pz)
        else:
            floor = 0.0
        for x0, x1, z0, z1, top in self.world.near(self.px, self.pz):
            if x0 - r * 0.6 < self.px < x1 + r * 0.6 and z0 - r * 0.6 < self.pz < z1 + r * 0.6 and self.py >= top - 0.1 and top < 50:
                floor = max(floor, top)
        self.floor = floor

        if keys[K.K_SPACE] and self.grounded:
            self.vy = JUMP_V
            self.grounded = False
        if self.grounded:
            # Stick to the ground so the rat walks up and down hills without sinking or hovering.
            self.py = floor
        else:
            self.vy -= GRAVITY * dt
            self.py += self.vy * dt
            if self.py <= floor:
                self.py = floor
                self.vy = 0.0
                self.grounded = True

        self.amp += ((1.0 if moving else 0.0) - self.amp) * min(1.0, 12 * dt)
        if moving and self.grounded:
            self.walk_t += dt * speed * 0.55
        self.swing = math.sin(self.walk_t) * 0.9 * self.amp
        if not self.grounded:
            self.swing = 0.7
        if moving:
            self.try_enter_car()

    # ------------------------------------------------------------ update
    def update_camera_keys(self, dt, keys):
        if self.mode != 'LERO':
            return
        K = pygame
        if keys[K.K_q]:
            self.cyaw -= 1.8 * dt
        if keys[K.K_e]:
            self.cyaw += 1.8 * dt
        if keys[K.K_r]:
            self.cpitch += 1.0 * dt
        if keys[K.K_f]:
            self.cpitch -= 1.0 * dt
        self.cpitch = _clamp(self.cpitch, -0.25, 1.3)

    def update(self, dt, keys):
        self.exit_cooldown = max(0.0, self.exit_cooldown - dt)
        self.update_camera_keys(dt, keys)
        if self.mode == 'ENGINE':
            self.engine.update(dt, keys)
        else:
            if self.engine.playing:
                self.engine.update(dt, keys)
            if self.flying:
                self.update_plane(dt, keys)
            elif self.driving is not None:
                self.update_driving(dt, keys)
            else:
                self.update_walking(dt, keys)
            self.update_smoke(dt)
        self.update_network(dt)

    # ------------------------------------------------------------ camera
    def camera(self):
        riding = self.driving is not None or self.flying
        lift = 2.5 if self.flying else (1.5 if self.driving is not None else 2.8)
        dist = max(self.cdist, 22.0) if self.flying else (min(self.cdist, 5.5) if self.in_cave is not None else self.cdist)
        target = np.array([self.px, self.py + lift, self.pz])
        cp = math.cos(self.cpitch)
        off = np.array([-math.sin(self.cyaw) * cp, math.sin(self.cpitch), -math.cos(self.cyaw) * cp])
        cam = target + off * dist
        ground = 0.0 if self.in_cave is not None else ground_h(cam[0], cam[2])
        cam[1] = max(cam[1], ground + 0.8)
        f = target - cam
        f /= np.linalg.norm(f)
        r = np.cross([0, 1, 0], f)
        r /= np.linalg.norm(r)
        u = np.cross(f, r)
        return (cam, np.stack([r, u, f]), f)

    # ------------------------------------------------------------ drawing
    def draw_sky(self, M, f, dt):
        s = self.screen
        self.sun_dir = SUN_DIR.copy()
        self.daylight = 1.0
        top = np.array(SKY_TOP, float)
        horizon = np.array(SKY_HORIZON, float)
        self.hy = HH + FOCAL * f[1] / math.sqrt(max(1e-06, 1 - f[1] ** 2))
        horizon_screen = max(0, min(H, int(self.hy)))
        s.fill(tuple(np.clip(top, 0, 255).astype(int)))
        for band in range(48):
            y0 = int(horizon_screen * band / 48)
            y1 = int(horizon_screen * (band + 1) / 48) + 1
            t = (band / 47.0) ** 1.7
            color = np.clip(top * (1.0 - t) + horizon * t, 0, 255).astype(int)
            pygame.draw.rect(s, tuple(color), (0, y0, W, max(1, y1 - y0)))
        sc = M @ self.sun_dir
        if sc[2] > 0.1:
            sx = HW + sc[0] / sc[2] * FOCAL
            sy = HH - sc[1] / sc[2] * FOCAL
            if -100 < sx < W + 100 and -100 < sy < H + 100:
                s.blit(self.glow, (sx - 160, sy - 160))
                pygame.draw.circle(s, (255, 244, 170), (int(sx), int(sy)), 34)
                pygame.draw.circle(s, (255, 252, 225), (int(sx), int(sy)), 24)
        for c in self.clouds:
            c[0] += 0.004 * dt
            az, el, size = c
            d = np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
            cc = M @ d
            if cc[2] < 0.15:
                continue
            cx = HW + cc[0] / cc[2] * FOCAL
            cy = HH - cc[1] / cc[2] * FOCAL
            k = size * FOCAL / cc[2]
            for dx, dy, sz in ((-1.0, 0.1, 0.8), (0.0, -0.25, 1.1), (1.0, 0.1, 0.85), (0.4, 0.2, 0.9), (-0.45, 0.2, 0.8)):
                w, h = (k * sz * 1.1, k * sz * 0.6)
                pygame.draw.ellipse(s, (244, 246, 249), (cx + dx * k - w / 2, cy + dy * k * 0.6 - h / 2, w, h))

    def draw_lamp_glows(self, cam, M):
        # Lamps remain off because the world is permanently in daytime.
        return
        layer = self.lamp_glow_layer
        layer.fill((0, 0, 0, 0))
        if self.daylight > 0.72:
            return
        strength = max(0.0, min(1.0, (0.82 - self.daylight) / 0.7))
        for lx, ly, lz in self.world.lamp_lights:
            if (lx - cam[0]) ** 2 + (lz - cam[2]) ** 2 > 75.0 ** 2:
                continue
            view = (np.array([lx, ly, lz], float) - cam) @ M.T
            if view[2] <= NEAR:
                continue
            sx = int(HW + view[0] / view[2] * FOCAL)
            sy = int(HH - view[1] / view[2] * FOCAL)
            if not (-80 <= sx <= W + 80 and -80 <= sy <= H + 80):
                continue
            radius = max(7, min(46, int(22.0 * FOCAL / view[2])))
            for scale, alpha in ((2.0, 10), (1.45, 17), (1.0, 35)):
                pygame.draw.circle(layer, (255, 183, 92, int(alpha * strength)), (sx, sy), max(2, int(radius * scale)))
            pygame.draw.circle(layer, (255, 226, 155, int(220 * strength)), (sx, sy), max(2, int(radius * 0.2)))
        self.screen.blit(layer, (0, 0))

    def draw_shadow(self, cam, M):
        sh = max(0.35, 1 - (self.py - self.floor) / 14)
        ang = np.linspace(0, 2 * math.pi, 10, endpoint=False)
        pts = np.stack([self.px + np.cos(ang) * 1.7 * sh, np.full(10, self.floor + 0.04), self.pz + np.sin(ang) * 1.7 * sh], axis=1)
        P = (pts - cam) @ M.T
        if (P[:, 2] < NEAR).any():
            return
        sp = [(HW + p[0] / p[2] * FOCAL, HH - p[1] / p[2] * FOCAL) for p in P]
        x0 = max(0, int(min(p[0] for p in sp)) - 1)
        x1 = min(W, int(max(p[0] for p in sp)) + 2)
        y0 = max(0, int(min(p[1] for p in sp)) - 1)
        y1 = min(H, int(max(p[1] for p in sp)) + 2)
        if x1 <= x0 or y1 <= y0:
            return
        layer = pygame.Surface((x1 - x0, y1 - y0), pygame.SRCALPHA)
        pygame.draw.polygon(layer, (0, 0, 0, 90), [(x - x0, y - y0) for x, y in sp])
        self.screen.blit(layer, (x0, y0))

    def draw_ripples(self, cam, M):
        if self.amp < 0.15 or not self.grounded or water_depth_at(self.px, self.pz) < 0.2:
            return
        center = np.array([self.px, 0.04, self.pz])
        view = (center - cam) @ M.T
        if view[2] <= NEAR:
            return
        sx = HW + view[0] / view[2] * FOCAL
        sy = HH - view[1] / view[2] * FOCAL
        size = 80
        layer = pygame.Surface((size * 2, size), pygame.SRCALPHA)
        for k in range(3):
            p = (self.time * 0.8 + k / 3.0) % 1.0
            world_r = 0.5 + 1.8 * p
            rw = world_r * FOCAL / view[2]
            alpha = int(130 * (1.0 - p) * min(1.0, self.amp))
            if alpha <= 0 or rw < 1:
                continue
            rect = (int(size - rw), int(size / 2 - rw * 0.3), int(rw * 2), max(2, int(rw * 0.6)))
            pygame.draw.ellipse(layer, (225, 240, 255, alpha), rect, 2)
        self.screen.blit(layer, (int(sx - size), int(sy - size / 2)))

    def draw_smoke(self, cam, M):
        if not self.smoke:
            return
        layer = self.smoke_layer
        layer.fill((0, 0, 0, 0))
        for x, y, z, life in self.smoke:
            view = (np.array([x, y, z], float) - cam) @ M.T
            if view[2] <= NEAR:
                continue
            sx = HW + view[0] / view[2] * FOCAL
            sy = HH - view[1] / view[2] * FOCAL
            age = 1.0 - life / SMOKE_LIFE
            rad = int(min(60.0, (0.5 + 1.4 * age) * FOCAL / view[2]))
            alpha = int(150 * (1.0 - age))
            if rad < 2 or alpha <= 0:
                continue
            pygame.draw.circle(layer, (225, 225, 228, alpha), (int(sx), int(sy)), rad)
        self.screen.blit(layer, (0, 0))

    def draw(self, dt=0.016):
        self.time += dt
        self.daylight = 1.0
        cam, M, f = self.camera()
        self.draw_sky(M, f, dt)
        s = self.screen
        self.ground.render(s, cam, M, self.hy, self.quality, self.time)
        riding = self.driving is not None or self.flying
        self.draw_lamp_glows(cam, M)
        if not riding:
            self.draw_shadow(cam, M)
            self.draw_ripples(cam, M)

        tri_parts, nrm_parts, cen_parts, lit_parts, bias_parts = ([], [], [], [], [])

        def add(tri, nrm, col, bias):
            tri_parts.append(tri)
            nrm_parts.append(nrm)
            cen_parts.append(tri.mean(axis=1))
            lit_parts.append(shade(nrm, col, self.sun_dir, self.daylight))
            bias_parts.append(bias)

        static = self.world.visible(cam, (self.px, self.py, self.pz))
        if static is not None:
            tri_parts.append(static[0])
            nrm_parts.append(static[1])
            cen_parts.append(static[2])
            lit_parts.append(shade(static[1], static[3], self.sun_dir, self.daylight))
            bias_parts.append(static[4])

        for car in self.cars:
            if math.hypot(car.x - cam[0], car.z - cam[2]) > CULL_DIST + 12.0:
                continue
            tri, nrm, col, bias = self.world.cars[car.color].place(car.x, car.y, car.z, car.h)
            add(tri, nrm, col, bias)

        if self.plane is not None and math.hypot(self.plane.x - cam[0], self.plane.z - cam[2]) < CULL_DIST + 30.0:
            pt, pn, pc, pb = self.plane.render_data()
            add(pt, pn, pc, pb)

        if not riding:
            result = self.model.build(np.array([self.px, self.py, self.pz]), self.pyaw + self.model_yaw_offset, self.swing)
            if result is not None:
                pt, pn, pc, pb = result
                add(pt, pn, submerge(pt, pc), pb)

        for peer in self.remote_players.values():
            peer_result = self.model.build(np.array([peer['x'], peer['y'], peer['z']]), peer['yaw'] + self.model_yaw_offset, 0.0)
            if peer_result is None:
                continue
            rt, rn, rc, rb = peer_result
            add(rt, rn, submerge(rt, rc), rb)

        engine_data = self.engine.render_data()
        if engine_data is not None:
            et, en, ec, el, eb = engine_data
            add(et, en, el, eb)

        if tri_parts:
            lamps = [light for light in self.world.lamp_lights if self.daylight < 0.82 and (light[0] - cam[0]) ** 2 + (light[2] - cam[2]) ** 2 < 42.0 ** 2]
            render_objects(s, np.concatenate(tri_parts), np.concatenate(nrm_parts), np.concatenate(cen_parts), np.concatenate(lit_parts), np.concatenate(bias_parts), cam, M, lamps)
        self.draw_smoke(cam, M)
        self.draw_hud()

    def draw_minimap(self):
        s = self.screen
        size = self.minimap.get_width()
        ox, oy = (W - size - 12, H - size - 12)
        s.blit(self.minimap, (ox, oy))
        sc = self.minimap_scale

        def P(x, z):
            return (int(ox + (x + MAP_HALF) * sc), int(oy + (MAP_HALF - z) * sc))

        for peer in self.remote_players.values():
            pygame.draw.circle(s, (255, 80, 80), P(peer['x'], peer['z']), 3)
        if self.plane is not None:
            pygame.draw.circle(s, (255, 180, 45), P(self.plane.x, self.plane.z), 4)
        if self.driving is not None:
            pygame.draw.circle(s, (255, 150, 40), P(self.driving.x, self.driving.z), 3)
        if self.in_cave is not None:
            map_x, map_z = self.in_cave['mx'], self.in_cave['mz']
        else:
            map_x, map_z = self.px, self.pz
        mx_, my_ = P(map_x, map_z)
        tip = (mx_ + math.sin(self.pyaw) * 8, my_ - math.cos(self.pyaw) * 8)
        pygame.draw.line(s, (255, 255, 255), (mx_, my_), tip, 2)
        pygame.draw.circle(s, (40, 120, 255), (mx_, my_), 4)
        pygame.draw.circle(s, (255, 255, 255), (mx_, my_), 4, 1)
        label = self.small.render('MAP', True, (255, 255, 255))
        s.blit(label, (ox + 4, oy - 20))

    def draw_hud(self):
        s = self.screen
        if self.mode == 'ENGINE':
            draw_text(s, self.big, 'LERO ENGINE', (18, 10), (255, 255, 255))
            count = self.small.render('Objects: ' + str(len(self.engine.objects)), True, (255, 230, 100))
            s.blit(count, (W - 180, 12))
            status_text = 'PHYSICS: ON' if self.engine.playing else 'PHYSICS: OFF'
            status_color = (100, 255, 120) if self.engine.playing else (255, 255, 255)
            s.blit(self.small.render(status_text, True, status_color), (W - 180, 40))
            if 0 <= self.engine.selected < len(self.engine.objects):
                selected = self.engine.objects[self.engine.selected]
                s.blit(self.small.render('Selected: ' + selected['name'], True, (255, 230, 100)), (20, 45))
            return

        if self.flying and self.plane is not None:
            draw_text(s, self.mid, 'PLANE  %d MPH' % round(self.plane.speed * MPH_PER_UNIT), (20, 12), (255, 255, 255))
            draw_text(s, self.small, 'W/S throttle  A/D turn  UP/DOWN pitch  G exit after landing', (20, 58), (255, 255, 255))
        elif self.driving is not None:
            mph = math.hypot(self.driving.vx, self.driving.vz) * MPH_PER_UNIT
            draw_text(s, self.mid, '%d MPH' % round(mph), (20, 12), (255, 255, 255))
            if self.drifting:
                draw_text(s, self.mid, 'DRIFT', (20, 56), (255, 180, 60))

        fps = self.small.render('%d fps' % self.clock.get_fps(), True, (255, 255, 255))
        s.blit(fps, (W - 80, 12))
        status = self.network.status
        if self.network.room_code:
            status += ' | Room: ' + self.network.room_code
        lan_color = (100, 255, 130) if self.network.status in ('HOSTING', 'CONNECTED') else (225, 225, 225)
        s.blit(self.small.render(status, True, lan_color), (W - 390, 42))
        player_count = self.small.render('Players: ' + str(len(self.remote_players) + 1), True, (255, 255, 255))
        s.blit(player_count, (W - 180, 68))
        if self.show_map:
            self.draw_minimap()

    # ------------------------------------------------------------ main loop
    def run(self):
        running = True
        while running:
            dt = min(self.clock.tick(60) / 1000.0, 0.05)
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_ESCAPE:
                        running = False
                    elif e.key == pygame.K_f and e.mod & pygame.KMOD_META:
                        self.mode = 'ENGINE' if self.mode == 'LERO' else 'LERO'
                    elif e.key == pygame.K_l and e.mod & pygame.KMOD_META:
                        self.quality = 1 if self.quality >= 4 else self.quality + 1
                        print('Graphics quality:', self.quality, '(1=highest, 4=fastest)')
                    elif self.mode == 'LERO' and e.key == pygame.K_m:
                        self.show_map = not self.show_map
                    elif self.mode == 'LERO' and e.key == pygame.K_b:
                        if not self.flying:
                            self.enter_plane()
                    elif self.mode == 'LERO' and e.key == pygame.K_g:
                        if self.flying:
                            self.exit_plane()
                        elif self.driving is not None:
                            self.exit_car()
                    elif self.mode == 'LERO' and e.key == pygame.K_h:
                        self.start_host()
                    elif self.mode == 'LERO' and e.key == pygame.K_j:
                        self.join_lan()
                    elif self.mode == 'LERO' and e.key == pygame.K_x:
                        self.disconnect_lan()
                    elif self.mode == 'ENGINE':
                        if pygame.K_1 <= e.key <= pygame.K_6:
                            kind = e.key - pygame.K_0
                            forward = np.array([math.sin(self.cyaw), 0, math.cos(self.cyaw)])
                            spawn_pos = np.array([self.px, 1.0, self.pz]) + forward * 7
                            self.engine.spawn(kind, spawn_pos)
                        elif e.key == pygame.K_TAB:
                            self.engine.select_next()
                        elif e.key in (pygame.K_DELETE, pygame.K_BACKSPACE):
                            self.engine.delete_selected()
                        elif e.key == pygame.K_d and pygame.key.get_mods() & pygame.KMOD_CTRL:
                            self.engine.duplicate_selected()
                        elif e.key == pygame.K_F5:
                            self.engine.save()
                        elif e.key == pygame.K_F6:
                            self.engine.load()
                        elif e.key == pygame.K_p:
                            self.engine.playing = not self.engine.playing
                elif e.type == pygame.MOUSEMOTION and e.buttons[0] and self.mode == 'LERO':
                    self.cyaw += e.rel[0] * 0.006
                    self.cpitch = _clamp(self.cpitch + e.rel[1] * 0.004, -0.25, 1.3)
                elif e.type == pygame.MOUSEWHEEL and self.mode == 'LERO':
                    self.cdist = _clamp(self.cdist - e.y * 1.5, 6.0, 40.0)
            self.update(dt, pygame.key.get_pressed())
            self.draw(dt)
            pygame.display.flip()
            self._fps_timer += dt
            if self._fps_timer > 3.0:
                self._fps_timer = 0.0
                if self.clock.get_fps() < 20 and self.quality < 4:
                    self.quality += 1
        self.disconnect_lan()
        pygame.quit()


if __name__ == '__main__':
    Game().run()
