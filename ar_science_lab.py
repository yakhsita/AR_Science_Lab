"""
AR Science Lab - cinematic edition
==================================
Show printed ArUco cards (make_cards.py) to the webcam:
    card 0 -> Water molecule (H2O)
    card 1 -> Earth & Moon
    card 2 -> Carbon atom

Rendering: GLSL shaders (physically-inspired lighting, ACES tone mapping),
procedurally generated planet textures (cached in ./assets), bump mapping,
atmospheric scattering, city lights, glowing electrons with light trails,
holographic pedestals and smoothed marker tracking.

Options:
    --demo              run without a webcam (virtual cards)
    --screenshot FILE   save a frame and exit (after --shot-at seconds, default 3)
    --only N            demo close-up of a single model (0, 1 or 2)
    Esc                 quit
"""
import math
import os
import sys
import time

import OpenGL
OpenGL.ERROR_CHECKING = False          # big speed-up for immediate-mode calls
import cv2
import numpy as np
import pygame
from pygame.locals import DOUBLEBUF, OPENGL
from OpenGL.GL import *
from OpenGL.GLU import (gluNewQuadric, gluSphere, gluCylinder, gluDisk,
                        gluQuadricNormals, gluQuadricTexture, GLU_SMOOTH)

ARGS = sys.argv[1:]
DEMO = "--demo" in ARGS
SHOT = ARGS[ARGS.index("--screenshot") + 1] if "--screenshot" in ARGS else None
ONLY = int(ARGS[ARGS.index("--only") + 1]) if "--only" in ARGS else None   # demo close-up
SHOT_AT = float(ARGS[ARGS.index("--shot-at") + 1]) if "--shot-at" in ARGS else 3.0
WIN_SCALE = 1.5
HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
TAU = 2.0 * math.pi


# ---------------------------------------------------------------------------
# 1. Camera / marker detection
# ---------------------------------------------------------------------------
def make_demo_background(w, h):
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    top = np.array([46, 40, 38], np.float32)       # BGR
    bottom = np.array([92, 98, 104], np.float32)
    img = top * (1 - y) + bottom * y
    img = np.repeat(img, w, axis=1)
    img += np.random.default_rng(1).normal(0, 2.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


cap = None
frame0 = None
if not DEMO:
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    ok, frame0 = cap.read()
    if not ok:
        print("No webcam frame - switching to --demo mode")
        cap.release()
        cap = None
        DEMO = True
if DEMO:
    w, h = 640, 480
    demo_bg = make_demo_background(w, h)
else:
    h, w = frame0.shape[:2]

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())

fx = fy = float(w)
cx, cy = w / 2.0, h / 2.0
camera_matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
dist_coeffs = np.zeros((4, 1), dtype=np.float32)

marker_size = 0.05
half = marker_size / 2.0
obj_points = np.array([[-half, half, 0], [half, half, 0],
                       [half, -half, 0], [-half, -half, 0]], dtype=np.float32)


# ---------------------------------------------------------------------------
# 2. Procedural textures (generated once, cached as PNG)
# ---------------------------------------------------------------------------
def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def norm01(x):
    lo, hi = np.percentile(x, 0.5), np.percentile(x, 99.5)
    return np.clip((x - lo) / (hi - lo), 0, 1).astype(np.float32)


class Noise:
    """3D value noise + fBm, sampled on the sphere so textures have no seams."""

    def __init__(self, seed, G=128):
        rng = np.random.default_rng(seed)
        self.G = G
        self.t = rng.random((G, G, G), dtype=np.float32)
        self.rots = [np.linalg.qr(rng.normal(size=(3, 3)))[0].astype(np.float32)
                     for _ in range(12)]
        self.offs = rng.uniform(0, 50, size=(12, 3)).astype(np.float32)

    def value(self, p):
        m = self.G - 1
        pf = np.floor(p)
        f = (p - pf).astype(np.float32)
        i = pf.astype(np.int64) & m
        f = f * f * (3 - 2 * f)
        x0, y0, z0 = i[:, 0], i[:, 1], i[:, 2]
        x1, y1, z1 = (x0 + 1) & m, (y0 + 1) & m, (z0 + 1) & m
        fx_, fy_, fz_ = f[:, 0], f[:, 1], f[:, 2]
        t = self.t
        a = t[x0, y0, z0] + (t[x1, y0, z0] - t[x0, y0, z0]) * fx_
        b = t[x0, y1, z0] + (t[x1, y1, z0] - t[x0, y1, z0]) * fx_
        c = t[x0, y0, z1] + (t[x1, y0, z1] - t[x0, y0, z1]) * fx_
        d = t[x0, y1, z1] + (t[x1, y1, z1] - t[x0, y1, z1]) * fx_
        ab = a + (b - a) * fy_
        cd = c + (d - c) * fy_
        return ab + (cd - ab) * fz_

    def fbm(self, p, octaves, freq=1.0, gain=0.5, lac=2.03):
        total = np.zeros(len(p), np.float32)
        amp, norm = 1.0, 0.0
        for o in range(octaves):
            q = (p @ self.rots[o].T) * freq + self.offs[o]
            total += amp * self.value(q)
            norm += amp
            amp *= gain
            freq *= lac
        return total / norm


def sphere_dirs(W, H):
    u = (np.arange(W) + 0.5) / W
    v = (np.arange(H) + 0.5) / H
    lon, lat = np.meshgrid(u * TAU, (v - 0.5) * math.pi)
    P = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    return P.reshape(-1, 3).astype(np.float32), lat.reshape(-1).astype(np.float32)


def mix(a, b, t):
    t = np.asarray(t, np.float32)[..., None]
    return np.asarray(a, np.float32) * (1 - t) + np.asarray(b, np.float32) * t


def gen_earth(W=2048, H=1024):
    P, lat = sphere_dirs(W, H)
    n = Noise(7)
    warp = np.stack([n.fbm(P + o, 4, 1.4) for o in ([5.2, 1.3, 0], [1.7, 9.2, 3.1], [8.3, 2.8, 7.7])], -1)
    hgt = norm01(n.fbm(P + (warp - 0.5) * 1.3, 9, freq=1.5))
    sea = np.quantile(hgt, 0.66)
    land_soft = smoothstep(sea - 0.004, sea + 0.004, hgt)
    land = hgt > sea
    elev = np.clip((hgt - sea) / (1 - sea), 0, 1)
    depth = np.clip((sea - hgt) / sea, 0, 1)
    alat = np.abs(lat)

    # ocean
    ocean = mix([0.10, 0.36, 0.48], [0.03, 0.13, 0.32], smoothstep(0.0, 0.06, depth))
    ocean = mix(ocean, [0.01, 0.04, 0.14], smoothstep(0.08, 0.6, depth))

    # land biomes
    moist = norm01(n.fbm(P + 31.0, 5, freq=2.2))
    dry_band = np.exp(-((alat - 0.42) / 0.17) ** 2)
    dry = smoothstep(0.55, 0.9, dry_band * 0.55 + (1 - moist) * 0.75)
    detail = norm01(n.fbm(P + 77.0, 6, freq=14))
    forest = mix([0.06, 0.18, 0.05], [0.20, 0.32, 0.10], moist)
    landc = mix(forest, mix([0.72, 0.56, 0.36], [0.62, 0.44, 0.28], detail), dry)
    tundra = smoothstep(0.85, 1.1, alat)
    landc = mix(landc, [0.40, 0.40, 0.33], tundra)
    landc = mix(landc, [0.34, 0.29, 0.24], smoothstep(0.40, 0.75, elev) * 0.8)
    landc = mix(landc, [0.92, 0.93, 0.96], smoothstep(0.86, 0.94, elev))
    landc *= (0.82 + 0.36 * detail)[:, None]

    col = mix(ocean, landc, land_soft)
    polar = smoothstep(1.22, 1.34, alat + (detail - 0.5) * 0.25 + (hgt - 0.5) * 0.2)
    col = mix(col, [0.93, 0.95, 0.99], polar)

    # city lights
    city = norm01(n.fbm(P + 13.0, 5, freq=9))
    coast = 1.0 - smoothstep(0.0, 0.15, elev)
    region = smoothstep(0.55, 0.85, city) * (0.35 + 0.9 * coast) * (1 - 0.75 * dry)
    rng = np.random.default_rng(3)
    dots = rng.random(len(P)) ** 4                      # many faint, few bright pinpoints
    lights = region * (0.08 + 1.6 * dots * (rng.random(len(P)) > 0.55))
    lights *= land * (1 - polar) * (1 - tundra * 0.8)
    lights = np.clip(lights, 0, 1)

    spec = (1 - land_soft) * (1 - polar)
    bump = elev * land + polar * 0.08
    day = (np.clip(col, 0, 1) * 255).reshape(H, W, 3).astype(np.uint8)
    aux = (np.stack([spec, lights, bump], -1) * 255).reshape(H, W, 3).astype(np.uint8)

    # clouds
    n2 = Noise(21)
    cw = np.stack([n2.fbm(P + o, 4, 2.0) for o in ([3.1, 0.2, 9.0], [7.7, 4.4, 1.0], [2.2, 8.8, 5.5])], -1)
    stretch = np.array([1.0, 1.0, 2.4], np.float32)      # east-west streaks
    c = norm01(n2.fbm(P * stretch + (cw - 0.5) * 2.6, 9, freq=2.8, gain=0.55))
    band = 0.10 * np.exp(-(lat / 0.15) ** 2) + 0.10 * np.exp(-((alat - 0.95) / 0.2) ** 2) \
        - 0.10 * np.exp(-((alat - 0.45) / 0.15) ** 2)
    clouds = smoothstep(0.60, 0.95, c + band) ** 1.5 * 0.95
    clouds = (np.clip(clouds, 0, 1) * 255).reshape(H, W).astype(np.uint8)
    return day, aux, clouds


def gen_moon(W=1024, H=512):
    P, lat = sphere_dirs(W, H)
    n = Noise(11)
    rng = np.random.default_rng(5)
    maria = smoothstep(0.58, 0.70, norm01(n.fbm(P, 4, freq=1.2)))
    detail = norm01(n.fbm(P + 5.0, 7, freq=6))
    alb = 0.66 - 0.30 * maria + (detail - 0.5) * 0.16
    height = (detail - 0.5) * 0.25 - maria * 0.15
    for k in range(320):
        cvec = rng.normal(size=3).astype(np.float32)
        cvec /= np.linalg.norm(cvec)
        r = min(0.010 / rng.random() ** 0.5, 0.26)
        d = P @ cvec
        idx = np.nonzero(d > math.cos(min(r * 2.5, math.pi)))[0]
        dd = np.arccos(np.clip(d[idx], -1, 1)) / r
        depth = min(r * 9, 1.0)
        bowl = np.where(dd < 1, dd ** 2 - 1, 0) * depth
        rim = np.exp(-((dd - 1) / 0.2) ** 2) * 0.35 * depth
        height[idx] += bowl + rim
        alb[idx] += rim * 0.35 - (dd < 1) * 0.03
        if r > 0.06 and k % 7 == 0:                        # young crater: bright ejecta
            alb[idx] += np.exp(-(dd / 2.0) ** 2) * 0.10
    alb = np.clip(alb, 0, 1)
    hgt = norm01(height)
    img = np.stack([alb, alb * 0.985, alb * 0.96, hgt], -1)
    return (img * 255).reshape(H, W, 4).astype(np.uint8)


def load_or_build_textures():
    os.makedirs(ASSETS, exist_ok=True)
    names = ["earth_day.png", "earth_aux.png", "earth_clouds.png", "moon.png"]
    paths = [os.path.join(ASSETS, n) for n in names]
    if not all(os.path.exists(p) for p in paths):
        print("Generating planet textures (first run only, ~20 s)...")
        t0 = time.time()
        day, aux, clouds = gen_earth()
        moon = gen_moon()
        cv2.imwrite(paths[0], cv2.cvtColor(day, cv2.COLOR_RGB2BGR))
        cv2.imwrite(paths[1], cv2.cvtColor(aux, cv2.COLOR_RGB2BGR))
        cv2.imwrite(paths[2], clouds)
        cv2.imwrite(paths[3], cv2.cvtColor(moon, cv2.COLOR_RGBA2BGRA))
        print(f"  done in {time.time() - t0:.1f} s (cached in ./assets)")
    day = cv2.cvtColor(cv2.imread(paths[0]), cv2.COLOR_BGR2RGB)
    aux = cv2.cvtColor(cv2.imread(paths[1]), cv2.COLOR_BGR2RGB)
    clouds = cv2.cvtColor(cv2.imread(paths[2], cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2RGB)
    moon = cv2.cvtColor(cv2.imread(paths[3], cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
    return day, aux, clouds, moon


tex_images = load_or_build_textures()


# ---------------------------------------------------------------------------
# 3. Window + OpenGL setup
# ---------------------------------------------------------------------------
pygame.init()
WIN_W, WIN_H = int(w * WIN_SCALE), int(h * WIN_SCALE)
pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
try:
    pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
    pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 8)
    pygame.display.set_mode((WIN_W, WIN_H), DOUBLEBUF | OPENGL)
except pygame.error:
    pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 0)
    pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 0)
    pygame.display.set_mode((WIN_W, WIN_H), DOUBLEBUF | OPENGL)
pygame.display.set_caption("AR Science Lab")
glViewport(0, 0, WIN_W, WIN_H)
glEnable(GL_MULTISAMPLE)
glEnable(GL_VERTEX_PROGRAM_POINT_SIZE)
glEnable(GL_POINT_SPRITE)
glEnable(GL_LINE_SMOOTH)
glHint(GL_LINE_SMOOTH_HINT, GL_NICEST)
glPixelStorei(GL_UNPACK_ALIGNMENT, 1)


def upload_texture(img, mipmap=True):
    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    ch = img.shape[2]
    fmt = GL_RGBA if ch == 4 else GL_RGB
    glTexImage2D(GL_TEXTURE_2D, 0, fmt, img.shape[1], img.shape[0], 0, fmt,
                 GL_UNSIGNED_BYTE, np.ascontiguousarray(img))
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    min_filter = GL_LINEAR
    if mipmap:
        try:
            glGenerateMipmap(GL_TEXTURE_2D)
            min_filter = GL_LINEAR_MIPMAP_LINEAR
            glTexParameterf(GL_TEXTURE_2D, 0x84FE, 8.0)   # anisotropic filtering
        except Exception:
            pass
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, min_filter)
    return tex


TEX_DAY, TEX_AUX, TEX_CLOUDS, TEX_MOON = [upload_texture(i) for i in tex_images]

bg_texture = glGenTextures(1)
glBindTexture(GL_TEXTURE_2D, bg_texture)
glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, None)

_quad = gluNewQuadric()
gluQuadricNormals(_quad, GLU_SMOOTH)
gluQuadricTexture(_quad, GL_TRUE)


def make_list(fn):
    lst = glGenLists(1)
    glNewList(lst, GL_COMPILE)
    fn()
    glEndList()
    return lst


SPHERE_HI = make_list(lambda: gluSphere(_quad, 1.0, 128, 96))
SPHERE = make_list(lambda: gluSphere(_quad, 1.0, 48, 36))
CYLINDER = make_list(lambda: gluCylinder(_quad, 1.0, 1.0, 1.0, 40, 1))
DISK = make_list(lambda: gluDisk(_quad, 0.0, 1.0, 96, 4))


# ---------------------------------------------------------------------------
# 4. Shaders
# ---------------------------------------------------------------------------
VS_STD = """
#version 120
varying vec3 vN; varying vec3 vPos; varying vec2 vUV;
void main(){
    vec4 eye = gl_ModelViewMatrix * gl_Vertex;
    vPos = eye.xyz;
    vN = normalize(gl_NormalMatrix * gl_Normal);
    vUV = gl_MultiTexCoord0.xy;
    gl_Position = gl_ProjectionMatrix * eye;
}"""

COMMON = """
#version 120
vec3 toLinear(vec3 c){ return pow(c, vec3(2.2)); }
vec3 tonemap(vec3 x){
    vec3 a = (x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14);
    return pow(clamp(a,0.0,1.0), vec3(1.0/2.2));
}
vec3 studio(vec3 R){
    vec3 c = mix(vec3(0.03,0.03,0.04), vec3(0.32,0.35,0.42), smoothstep(-0.3,0.8,R.y));
    float box = smoothstep(0.5,0.72,R.y) * (1.0 - smoothstep(0.22,0.42,abs(R.x+0.3)));
    c += vec3(2.4,2.3,2.2)*box;
    float side = smoothstep(0.72,0.92,R.x) * (1.0 - smoothstep(0.25,0.55,abs(R.y)));
    c += vec3(0.5,0.65,0.95)*side;
    return c;
}
vec3 bumpNormal(vec3 pos, vec3 N, float h){
    vec3 dpdx = dFdx(pos); vec3 dpdy = dFdy(pos);
    float dhdx = dFdx(h); float dhdy = dFdy(h);
    vec3 r1 = cross(dpdy, N); vec3 r2 = cross(N, dpdx);
    float det = dot(dpdx, r1);
    vec3 g = sign(det) * (dhdx*r1 + dhdy*r2);
    return normalize(abs(det)*N - g);
}
"""

FS_GLOSSY = COMMON + """
uniform vec3 uColor; uniform vec3 uLight; uniform vec3 uEmissive; uniform vec3 uRim;
uniform float uShininess; uniform float uSpec; uniform float uReflect; uniform float uAlpha;
varying vec3 vN; varying vec3 vPos;
void main(){
    vec3 N = normalize(vN); vec3 V = normalize(-vPos); vec3 L = normalize(uLight);
    float NV = max(dot(N,V),0.0);
    float wrap = max((dot(N,L)+0.2)/1.2, 0.0);
    vec3 H = normalize(L+V);
    float spec = pow(max(dot(N,H),0.0), uShininess) * uSpec * (uShininess+8.0)/25.0;
    float F = mix(0.04, 1.0, pow(1.0-NV, 5.0));
    vec3 amb = mix(vec3(0.045,0.04,0.045), vec3(0.17,0.20,0.27), 0.5+0.5*N.y);
    float fill = max(dot(N, normalize(vec3(0.8,-0.1,0.5))), 0.0);
    vec3 col = uColor*(amb + wrap*vec3(2.5,2.4,2.2) + fill*vec3(0.22,0.30,0.45));
    col += spec*vec3(2.6,2.55,2.5);
    col += studio(reflect(-V,N)) * F * uReflect;
    col += uRim * pow(1.0-NV, 2.5);
    col += uEmissive;
    gl_FragColor = vec4(tonemap(col), uAlpha);
}"""

FS_EARTH = COMMON + """
uniform sampler2D uDay; uniform sampler2D uAux; uniform sampler2D uClouds;
uniform vec3 uLight; uniform float uCloudOff; uniform float uBump;
varying vec3 vN; varying vec3 vPos; varying vec2 vUV;
void main(){
    vec3 Ng = normalize(vN); vec3 V = normalize(-vPos); vec3 L = normalize(uLight);
    vec3 day = toLinear(texture2D(uDay, vUV).rgb);
    vec3 aux = texture2D(uAux, vUV).rgb;
    float cl = texture2D(uClouds, vUV + vec2(uCloudOff, 0.0)).r;
    float clSh = texture2D(uClouds, vUV + vec2(uCloudOff + 0.003, -0.002)).r;
    vec3 N = bumpNormal(vPos, Ng, aux.b * uBump);
    float ndlG = dot(Ng, L);
    float term = smoothstep(-0.08, 0.35, ndlG);
    vec3 sun = vec3(1.0,0.95,0.88) * 3.4 * mix(vec3(1.0,0.42,0.18), vec3(1.0), term);
    vec3 col = day * max(dot(N,L),0.0) * sun * (1.0 - 0.45*clSh);
    vec3 H = normalize(L+V);
    float nh = max(dot(Ng,H),0.0);
    float glint = pow(nh, 140.0)*7.0 + pow(nh, 18.0)*0.35;
    col += glint * aux.r * sun * smoothstep(0.0,0.1,ndlG) * (1.0-cl);
    vec3 cloudCol = vec3(1.0) * max(ndlG+0.04,0.0) * sun * 0.92;
    col = mix(col, cloudCol, cl*0.96);
    float night = 1.0 - smoothstep(-0.22, 0.06, ndlG);
    col += aux.g * night * (1.0 - cl*0.75) * vec3(1.0,0.66,0.32) * 2.6;
    float NV = max(dot(Ng,V),0.0);
    float fres = pow(1.0-NV, 3.0);
    float atmoLit = smoothstep(-0.28, 0.55, ndlG);
    vec3 sky = vec3(0.22,0.48,1.0);
    col = mix(col, sky*2.4*atmoLit, fres*0.78);
    col += sky * 0.07 * atmoLit;
    col += day * 0.004;
    gl_FragColor = vec4(tonemap(col), 1.0);
}"""

FS_MOON = COMMON + """
uniform sampler2D uTex; uniform vec3 uLight; uniform float uBump;
varying vec3 vN; varying vec3 vPos; varying vec2 vUV;
void main(){
    vec3 Ng = normalize(vN); vec3 L = normalize(uLight); vec3 V = normalize(-vPos);
    vec4 t = texture2D(uTex, vUV);
    vec3 alb = toLinear(t.rgb);
    vec3 N = bumpNormal(vPos, Ng, t.a * uBump);
    float ndl = max(dot(N,L),0.0);
    float ndv = max(dot(N,V),0.05);
    float ls = 2.0*ndl/(ndl+ndv+1e-4);              /* Lommel-Seeliger: flat lunar look */
    vec3 col = alb * mix(ndl, ls*ndl*0.9+ndl*0.1, 0.5) * vec3(1.0,0.96,0.9) * 3.3;
    col += alb * vec3(0.012,0.02,0.035);              /* earthshine */
    gl_FragColor = vec4(tonemap(col), 1.0);
}"""

FS_ATMO = """
#version 120
uniform vec3 uLight; uniform float uLimb;
varying vec3 vN; varying vec3 vPos;
void main(){
    vec3 N = normalize(vN); vec3 V = normalize(-vPos);
    float d = abs(dot(N,V));
    float g = pow(clamp(d/uLimb, 0.0, 1.0), 2.6);
    vec3 Np = normalize(N - dot(N,V)*V + vec3(1e-5));
    float lit = smoothstep(-0.5, 0.6, dot(Np, normalize(uLight)));
    vec3 c = mix(vec3(0.15,0.40,1.0), vec3(0.55,0.78,1.0), g) * g * lit * 0.95;
    gl_FragColor = vec4(c, 1.0);
}"""

FS_SHELL = """
#version 120
uniform vec3 uColor; uniform float uPower; uniform float uIntensity;
varying vec3 vN; varying vec3 vPos;
void main(){
    vec3 N = normalize(vN); vec3 V = normalize(-vPos);
    float f = pow(1.0 - abs(dot(N,V)), uPower);
    gl_FragColor = vec4(uColor * (f + 0.03) * uIntensity, 1.0);
}"""

VS_SPRITE = """
#version 120
uniform float uPixScale;
varying vec4 vCol;
void main(){
    vec4 eye = gl_ModelViewMatrix * gl_Vertex;
    gl_Position = gl_ProjectionMatrix * eye;
    gl_PointSize = gl_MultiTexCoord0.x * uPixScale / max(-eye.z, 0.001);
    vCol = gl_Color;
}"""

FS_SPRITE = """
#version 120
varying vec4 vCol;
void main(){
    vec2 d = gl_PointCoord*2.0 - 1.0;
    float r2 = dot(d,d);
    if (r2 > 1.0) discard;
    float core = exp(-r2*30.0);
    float halo = exp(-r2*5.0) * (1.0 - r2);
    vec3 c = vCol.rgb*halo*0.85 + mix(vCol.rgb, vec3(1.0), 0.65)*core;
    gl_FragColor = vec4(c * vCol.a, 1.0);
}"""


def _compile(src, kind):
    sh = glCreateShader(kind)
    glShaderSource(sh, src)
    glCompileShader(sh)
    if not glGetShaderiv(sh, GL_COMPILE_STATUS):
        raise RuntimeError(glGetShaderInfoLog(sh).decode())
    return sh


class Program:
    def __init__(self, vs, fs):
        self.id = glCreateProgram()
        glAttachShader(self.id, _compile(vs, GL_VERTEX_SHADER))
        glAttachShader(self.id, _compile(fs, GL_FRAGMENT_SHADER))
        glLinkProgram(self.id)
        if not glGetProgramiv(self.id, GL_LINK_STATUS):
            raise RuntimeError(glGetProgramInfoLog(self.id).decode())
        self.locs = {}

    def loc(self, name):
        if name not in self.locs:
            self.locs[name] = glGetUniformLocation(self.id, name)
        return self.locs[name]

    def use(self):
        glUseProgram(self.id)
        return self

    def f(self, name, v):
        glUniform1f(self.loc(name), float(v))

    def i(self, name, v):
        glUniform1i(self.loc(name), int(v))

    def v3(self, name, v):
        glUniform3f(self.loc(name), float(v[0]), float(v[1]), float(v[2]))


P_GLOSSY = Program(VS_STD, FS_GLOSSY)
P_EARTH = Program(VS_STD, FS_EARTH)
P_MOON = Program(VS_STD, FS_MOON)
P_ATMO = Program(VS_STD, FS_ATMO)
P_SHELL = Program(VS_STD, FS_SHELL)
P_SPRITE = Program(VS_SPRITE, FS_SPRITE)


# ---------------------------------------------------------------------------
# 5. Drawing helpers
# ---------------------------------------------------------------------------
def srgb(r, g, b):
    return (r ** 2.2, g ** 2.2, b ** 2.2)


def normalize(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


KEY_LIGHT = normalize([-0.45, -0.55, 1.0])   # "room" light, in card space
SUN_DIR = normalize([-1.0, -0.35, 0.40])     # sunlight for Earth & Moon
VIEW_R = np.eye(3)
SCALE = 1.0


def to_eye(v):
    return normalize(VIEW_R @ v)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def use_glossy():
    P_GLOSSY.use()
    P_GLOSSY.v3("uLight", to_eye(KEY_LIGHT))
    return P_GLOSSY


def material(color, shin=80.0, spec=0.6, refl=0.5, emis=(0, 0, 0), rim=(0, 0, 0), alpha=1.0):
    P = P_GLOSSY
    P.v3("uColor", color)
    P.f("uShininess", shin)
    P.f("uSpec", spec)
    P.f("uReflect", refl)
    P.v3("uEmissive", emis)
    P.v3("uRim", rim)
    P.f("uAlpha", alpha)


def sphere_at(pos, r, lst=SPHERE):
    glPushMatrix()
    glTranslatef(*pos)
    glScalef(r, r, r)
    glCallList(lst)
    glPopMatrix()


def cylinder_between(a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    length = np.linalg.norm(d)
    if length < 1e-9:
        return
    dz = d / length
    axis = np.cross([0, 0, 1], dz)
    ang = math.degrees(math.acos(np.clip(dz[2], -1, 1)))
    glPushMatrix()
    glTranslatef(*a)
    if np.linalg.norm(axis) > 1e-9:
        glRotatef(ang, *axis)
    elif dz[2] < 0:
        glRotatef(180, 1, 0, 0)
    glScalef(r, r, length)
    glCallList(CYLINDER)
    glPopMatrix()


def draw_arrays(mode, verts, colors=None, sizes=None):
    v = np.ascontiguousarray(verts, np.float32)
    glEnableClientState(GL_VERTEX_ARRAY)
    glVertexPointer(3, GL_FLOAT, 0, v)
    if colors is not None:
        c = np.ascontiguousarray(np.broadcast_to(colors, (len(v), 4)), np.float32)
        glEnableClientState(GL_COLOR_ARRAY)
        glColorPointer(4, GL_FLOAT, 0, c)
    if sizes is not None:
        s = np.ascontiguousarray(np.broadcast_to(sizes, (len(v),)), np.float32)
        glEnableClientState(GL_TEXTURE_COORD_ARRAY)
        glTexCoordPointer(1, GL_FLOAT, 0, s)
    glDrawArrays(mode, 0, len(v))
    glDisableClientState(GL_VERTEX_ARRAY)
    glDisableClientState(GL_COLOR_ARRAY)
    glDisableClientState(GL_TEXTURE_COORD_ARRAY)


def annulus(r0, r1, z, c0, c1, a0=0.0, a1=TAU, seg=128, cx_=0.0, cy_=0.0):
    t = np.linspace(a0, a1, seg + 1)
    ct, st = np.cos(t), np.sin(t)
    v = np.empty((2 * (seg + 1), 3))
    v[0::2] = np.stack([cx_ + r0 * ct, cy_ + r0 * st, np.full_like(t, z)], -1)
    v[1::2] = np.stack([cx_ + r1 * ct, cy_ + r1 * st, np.full_like(t, z)], -1)
    c = np.empty((2 * (seg + 1), 4))
    c[0::2] = np.broadcast_to(c0, (seg + 1, 4))
    c[1::2] = np.broadcast_to(c1, (seg + 1, 4))
    draw_arrays(GL_TRIANGLE_STRIP, v, c)


def sprites(pos, size, rgba):
    P_SPRITE.use()
    P_SPRITE.f("uPixScale", fy * WIN_SCALE)
    pos = np.atleast_2d(pos)
    draw_arrays(GL_POINTS, pos, np.atleast_2d(rgba) if np.ndim(rgba) > 1 else rgba,
                np.asarray(size, np.float32) * SCALE)


def begin_additive():
    glUseProgram(0)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)
    glDepthMask(GL_FALSE)
    glDisable(GL_CULL_FACE)


def begin_opaque():
    glDisable(GL_BLEND)
    glDepthMask(GL_TRUE)
    glEnable(GL_CULL_FACE)
    glCullFace(GL_BACK)


def rgba(c, a):
    return (c[0], c[1], c[2], a)


# ---------------------------------------------------------------------------
# 6. Pedestal (hides the printed marker, grounds the hologram)
# ---------------------------------------------------------------------------
PED_R, PED_H = 0.0375, 0.0035


def draw_pedestal():
    begin_opaque()
    P = use_glossy()
    material(srgb(0.16, 0.17, 0.20), shin=60, spec=0.5, refl=0.9)
    glPushMatrix()
    glScalef(PED_R, PED_R, PED_H)
    glCallList(CYLINDER)
    glPopMatrix()
    material(srgb(0.045, 0.05, 0.065), shin=120, spec=0.8, refl=1.0)
    glPushMatrix()
    glTranslatef(0, 0, PED_H)
    glScalef(PED_R, PED_R, 1)
    glCallList(DISK)
    glPopMatrix()


def draw_contact_shadow(radius, height, strength=0.55):
    glUseProgram(0)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glDepthMask(GL_FALSE)
    off = -KEY_LIGHT[:2] / KEY_LIGHT[2] * height * 0.35
    z = PED_H + 0.0002
    annulus(0, radius * 0.55, z, (0, 0, 0, strength), (0, 0, 0, strength * 0.55),
            cx_=off[0], cy_=off[1], seg=64)
    annulus(radius * 0.55, radius, z, (0, 0, 0, strength * 0.55), (0, 0, 0, 0),
            cx_=off[0], cy_=off[1], seg=64)


def draw_holo_base(accent, T, glow_color=None, glow=0.0):
    begin_additive()
    z = PED_H + 0.0003
    A = accent
    annulus(0.0, PED_R * 0.95, z, rgba(A, 0.0), rgba(A, 0.10))
    annulus(PED_R - 0.0009, PED_R, z, rgba(A, 0.95), rgba(A, 0.95))
    annulus(PED_R, PED_R + 0.0035, z, rgba(A, 0.55), rgba(A, 0.0))
    annulus(PED_R - 0.0009, PED_R - 0.0042, z, rgba(A, 0.30), rgba(A, 0.0))
    # rotating scanner arcs
    for k in range(3):
        a0 = T * 0.9 + k * TAU / 3
        seg = 48
        fade = np.linspace(0, 1, seg + 1)[:, None] * np.array([0, 0, 0, 1]) + np.array([*A, 0])
        annulus(0.0300, 0.0312, z, fade * [1, 1, 1, 0.8], fade * [1, 1, 1, 0.8],
                a0=a0, a1=a0 + 1.4, seg=seg)
    # tick marks
    ticks = []
    for k in range(48):
        a = k * TAU / 48 - T * 0.15
        r1 = 0.0335 if k % 4 else 0.0322
        ticks += [[r1 * math.cos(a), r1 * math.sin(a), z], [0.0345 * math.cos(a), 0.0345 * math.sin(a), z]]
    glLineWidth(1.2 * WIN_SCALE)
    draw_arrays(GL_LINES, ticks, rgba(A, 0.45))
    if glow_color is not None and glow > 0:
        annulus(0.0, 0.028, z, rgba(glow_color, glow), rgba(glow_color, 0.0), seg=64)


# ---------------------------------------------------------------------------
# 7. Models
# ---------------------------------------------------------------------------
# --- Model 0: Water molecule -------------------------------------------------
C_OXY = srgb(0.90, 0.10, 0.09)
C_HYD = srgb(0.93, 0.94, 0.96)


def draw_water(T):
    zc = 0.040 + 0.0015 * math.sin(T * 1.6)
    bond = 0.0245 * (1 + 0.03 * math.sin(T * 7.0))                  # stretching mode
    half_angle = math.radians(104.5 / 2 + 1.8 * math.sin(T * 4.3))  # bending mode
    spin = T * 0.45
    R = rot_z(spin)
    O = np.array([0, 0, zc + 0.004])
    H1 = O + R @ np.array([math.sin(half_angle) * bond, 0, -math.cos(half_angle) * bond])
    H2 = O + R @ np.array([-math.sin(half_angle) * bond, 0, -math.cos(half_angle) * bond])
    rO, rH = 0.0118, 0.0074

    draw_contact_shadow(0.028, zc)
    begin_opaque()
    use_glossy()
    material(C_OXY, shin=110, spec=0.75, refl=0.55, rim=(0.25, 0.02, 0.02))
    sphere_at(O, rO, SPHERE_HI)
    material(C_HYD, shin=110, spec=0.75, refl=0.55, rim=(0.10, 0.12, 0.18))
    sphere_at(H1, rH, SPHERE_HI)
    sphere_at(H2, rH, SPHERE_HI)
    for Hx in (H1, H2):
        mid = (O + Hx) / 2
        material(C_OXY, shin=70, spec=0.5, refl=0.4)
        cylinder_between(O, mid, 0.0026)
        material(C_HYD, shin=70, spec=0.5, refl=0.4)
        cylinder_between(mid, Hx, 0.0026)

    # electron-density "clouds": negative O (red), positive H (blue)
    begin_additive()
    glEnable(GL_CULL_FACE)
    glCullFace(GL_BACK)
    P_SHELL.use()
    pulse = 0.85 + 0.15 * math.sin(T * 2.2)
    P_SHELL.f("uPower", 2.2)
    P_SHELL.f("uIntensity", 0.55 * pulse)
    P_SHELL.v3("uColor", (1.0, 0.25, 0.35))
    sphere_at(O, rO * 1.55)
    P_SHELL.v3("uColor", (0.25, 0.55, 1.0))
    sphere_at(H1, rH * 1.75)
    sphere_at(H2, rH * 1.75)
    glDisable(GL_CULL_FACE)

    # drifting sparkles
    k = np.arange(14)
    ang = k * 2.4 + T * (0.3 + 0.05 * (k % 3))
    rad = 0.026 + 0.006 * np.sin(k * 1.7)
    pts = np.stack([rad * np.cos(ang), rad * np.sin(ang), zc - 0.01 + ((T * 0.012 + k * 0.0041) % 0.04)], -1)
    tw = 0.5 + 0.5 * np.sin(T * 3 + k)
    cols = np.stack([0.5 + 0 * k, 0.85 + 0 * k, 1.0 + 0 * k, 0.6 * tw * np.sin(((T * 0.012 + k * 0.0041) % 0.04) / 0.04 * math.pi)], -1)
    sprites(pts, 0.004, cols)
    return zc


# --- Model 1: Earth & Moon ---------------------------------------------------
E_R, E_Z = 0.0205, 0.036
M_R, M_ORBIT = 0.0056, 0.047
_rng = np.random.default_rng(42)
_star_dir = _rng.normal(size=(70, 3))
_star_dir /= np.linalg.norm(_star_dir, axis=1, keepdims=True)
STARS = _star_dir * _rng.uniform(0.05, 0.085, size=(70, 1)) * [1, 1, 0.6] + [0, 0, E_Z + 0.01]
STARS[:, 2] = np.abs(STARS[:, 2] - 0.01) + 0.012
STAR_PH = _rng.uniform(0, TAU, 70)
STAR_SZ = _rng.uniform(0.0012, 0.0028, 70)


def draw_earth_moon(T):
    spin = T * 18.0
    moon_a = T * 0.55
    incl = rot_x(math.radians(6))
    moon_pos = np.array([0, 0, E_Z]) + incl @ [M_ORBIT * math.cos(moon_a), M_ORBIT * math.sin(moon_a), 0]

    draw_contact_shadow(0.026, E_Z, 0.5)
    begin_opaque()
    # Earth
    P_EARTH.use()
    P_EARTH.v3("uLight", to_eye(SUN_DIR))
    P_EARTH.f("uCloudOff", T * 0.004)
    P_EARTH.f("uBump", 0.00022 * SCALE)
    P_EARTH.i("uDay", 0)
    P_EARTH.i("uAux", 1)
    P_EARTH.i("uClouds", 2)
    for unit, tex in ((0, TEX_DAY), (1, TEX_AUX), (2, TEX_CLOUDS)):
        glActiveTexture(GL_TEXTURE0 + unit)
        glBindTexture(GL_TEXTURE_2D, tex)
    glPushMatrix()
    glTranslatef(0, 0, E_Z)
    glRotatef(23.4, 1, 0, 0)
    glRotatef(spin, 0, 0, 1)
    glScalef(E_R, E_R, E_R)
    glCallList(SPHERE_HI)
    glPopMatrix()

    # Moon (tidally locked)
    P_MOON.use()
    P_MOON.v3("uLight", to_eye(SUN_DIR))
    P_MOON.f("uBump", 0.00012 * SCALE)
    P_MOON.i("uTex", 0)
    glActiveTexture(GL_TEXTURE0)
    glBindTexture(GL_TEXTURE_2D, TEX_MOON)
    glPushMatrix()
    glTranslatef(*moon_pos)
    glRotatef(math.degrees(moon_a) + 180, 0, 0, 1)
    glScalef(M_R, M_R, M_R)
    glCallList(SPHERE)
    glPopMatrix()
    glBindTexture(GL_TEXTURE_2D, 0)

    # atmosphere halo (back faces of a slightly larger shell)
    begin_additive()
    glEnable(GL_CULL_FACE)
    glCullFace(GL_FRONT)
    P_ATMO.use()
    ratio = 1.085
    P_ATMO.v3("uLight", to_eye(SUN_DIR))
    P_ATMO.f("uLimb", math.sqrt(1 - 1 / ratio ** 2))
    glPushMatrix()
    glTranslatef(0, 0, E_Z)
    glScalef(E_R * ratio, E_R * ratio, E_R * ratio)
    glCallList(SPHERE_HI)
    glPopMatrix()
    glDisable(GL_CULL_FACE)

    # moon orbit with a fading trail behind the moon
    glUseProgram(0)
    n = 240
    s = np.linspace(0, TAU, n, endpoint=False)
    ring = (incl @ np.stack([M_ORBIT * np.cos(s), M_ORBIT * np.sin(s), 0 * s])).T + [0, 0, E_Z]
    behind = (moon_a - s) % TAU
    a = 0.10 + 0.55 * np.exp(-behind / 1.2)
    glLineWidth(1.5 * WIN_SCALE)
    draw_arrays(GL_LINE_LOOP, ring, np.stack([0.6 + 0 * s, 0.75 + 0 * s, 1.0 + 0 * s, a], -1))

    # twinkling stars
    tw = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(T * 2.5 + STAR_PH)) ** 3
    cols = np.stack([0.75 + 0 * tw, 0.85 + 0 * tw, 1.0 + 0 * tw, tw], -1)
    sprites(STARS, STAR_SZ, cols)
    return E_Z


# --- Model 2: Carbon atom ----------------------------------------------------
_phi = (1 + 5 ** 0.5) / 2
ICO = np.array([[0, 1, _phi], [0, -1, _phi], [0, 1, -_phi], [0, -1, -_phi],
                [1, _phi, 0], [-1, _phi, 0], [1, -_phi, 0], [-1, -_phi, 0],
                [_phi, 0, 1], [-_phi, 0, 1], [_phi, 0, -1], [-_phi, 0, -1]], float)
ICO /= np.linalg.norm(ICO, axis=1, keepdims=True)
PROTON = [0, 3, 5, 6, 8, 11]                       # 6 protons + 6 neutrons
A_Z = 0.043
ORB_A, ORB_B = 0.034, 0.015
# each orbit: (major-axis dir, minor-axis dir); logo-like but tilted out of plane
RINGS = []
for k in range(3):
    Ry = rot_y(math.radians(90 + k * 60))
    beta = math.radians((-40, 40, 0)[k])
    u = Ry @ [1, 0, 0]
    v = math.cos(beta) * (Ry @ [0, 0, 1]) + math.sin(beta) * np.array([0, 1.0, 0])
    RINGS.append(np.column_stack([u, v, np.cross(u, v)]))
C_PROTON = srgb(0.95, 0.22, 0.16)
C_NEUTRON = srgb(0.62, 0.68, 0.80)
C_ELECTRON = (0.35, 0.85, 1.0)


def draw_atom(T):
    spin = T * 0.35
    S = rot_z(spin)
    center = np.array([0, 0, A_Z + 0.0012 * math.sin(T * 1.3)])

    draw_contact_shadow(0.026, A_Z, 0.45)
    begin_opaque()
    use_glossy()
    tumble = rot_x(T * 0.7) @ rot_y(T * 0.5)
    rn = 0.0046
    for k, v in enumerate(ICO):
        jig = 0.00035 * np.sin(T * 9 + k * np.array([1.3, 2.1, 0.7]))
        p = center + S @ (tumble @ v * rn * 1.85 + jig)
        if k in PROTON:
            material(C_PROTON, shin=90, spec=0.7, refl=0.45, rim=(0.35, 0.08, 0.02))
        else:
            material(C_NEUTRON, shin=90, spec=0.7, refl=0.45, rim=(0.08, 0.10, 0.18))
        sphere_at(p, rn)

    # electrons
    speed = 2.4
    electrons, trails = [], []
    n = 200
    s = np.linspace(0, TAU, n, endpoint=False)
    rings_draw = []
    for k, Rk in enumerate(RINGS):
        M = S @ Rk
        phases = [T * speed + k * 2.1, T * speed + k * 2.1 + math.pi]
        pts = (M @ np.stack([ORB_A * np.cos(s), ORB_B * np.sin(s), np.zeros(n)])).T + center
        bright = np.zeros(n)
        for ph in phases:
            e = center + M @ [ORB_A * math.cos(ph), ORB_B * math.sin(ph), 0]
            electrons.append(e)
            bright = np.maximum(bright, np.exp(-((ph - s) % TAU) / 1.1))
        rings_draw.append((pts, 0.22 + 0.78 * bright))

    material((0.05, 0.12, 0.18), shin=150, spec=1.0, refl=0.3, emis=(0.6, 1.9, 2.8))
    for e in electrons:
        sphere_at(e, 0.0021)

    begin_additive()
    for width, gain in ((5.0, 0.22), (1.6, 1.0)):          # soft glow + crisp core
        glLineWidth(width * WIN_SCALE)
        for pts, b in rings_draw:
            cols = np.stack([0.35 + 0 * b, 0.80 + 0 * b, 1.0 + 0 * b, b * gain], -1)
            draw_arrays(GL_LINE_LOOP, pts, cols)
    sprites(center, 0.06, (1.0, 0.45, 0.2, 0.30 + 0.05 * math.sin(T * 3)))
    sprites(np.array(electrons), 0.013, rgba(C_ELECTRON, 1.0))
    return A_Z


# ---------------------------------------------------------------------------
# 8. Labels / HUD (pygame fonts -> GL textures)
# ---------------------------------------------------------------------------
def surface_to_texture(surf):
    data = pygame.image.tobytes(surf, "RGBA", True)
    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, surf.get_width(), surf.get_height(), 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, data)
    return tex, surf.get_width(), surf.get_height()


def make_panel(title, subtitle, accent):
    S = WIN_SCALE
    ft = pygame.font.SysFont("segoeui,arial", int(16 * S), bold=True)
    fs = pygame.font.SysFont("segoeui,arial", int(11 * S))
    t1 = ft.render(title, True, (240, 246, 255))
    t2 = fs.render(subtitle, True, (165, 185, 212)) if subtitle else None
    padx, pady, bar = int(14 * S), int(7 * S), int(10 * S)
    tw = max(t1.get_width(), t2.get_width() if t2 else 0)
    th = t1.get_height() + (t2.get_height() - int(3 * S) if t2 else 0)
    surf = pygame.Surface((tw + 2 * padx + bar, th + 2 * pady), pygame.SRCALPHA)
    acc = tuple(int(255 * min(1, c)) for c in accent)
    rect = surf.get_rect()
    pygame.draw.rect(surf, (8, 12, 22, 205), rect, border_radius=int(10 * S))
    pygame.draw.rect(surf, acc + (150,), rect, width=max(1, int(S)), border_radius=int(10 * S))
    pygame.draw.rect(surf, acc + (255,), (int(9 * S), pady + int(2 * S), int(3 * S), th - int(4 * S)),
                     border_radius=int(2 * S))
    surf.blit(t1, (padx + bar, pady))
    if t2:
        surf.blit(t2, (padx + bar, pady + t1.get_height() - int(3 * S)))
    return surface_to_texture(surf)


ACCENTS = {0: (0.30, 0.82, 1.0), 1: (1.0, 0.74, 0.35), 2: (0.72, 0.50, 1.0)}
LABELS = {
    0: make_panel("Water  ·  H₂O", "Bond angle 104.5°  ·  polar molecule", ACCENTS[0]),
    1: make_panel("Earth & Moon", "Moon orbits Earth every 27.3 days", ACCENTS[1]),
    2: make_panel("Carbon Atom", "6 protons  ·  6 neutrons  ·  6 electrons", ACCENTS[2]),
}
HUD_TITLE = make_panel("AR SCIENCE LAB", None, (0.45, 0.85, 1.0))
HUD_HINT = make_panel("Show a marker card to the camera", "Card 0: Water  ·  Card 1: Earth  ·  Card 2: Atom",
                      (0.45, 0.85, 1.0))


def draw_quad_2d(tex_info, x, y, alpha):
    tex, tw, th = tex_info
    glBindTexture(GL_TEXTURE_2D, tex)
    glColor4f(1, 1, 1, alpha)
    glBegin(GL_QUADS)
    glTexCoord2f(0, 0); glVertex2f(x, y)
    glTexCoord2f(1, 0); glVertex2f(x + tw, y)
    glTexCoord2f(1, 1); glVertex2f(x + tw, y + th)
    glTexCoord2f(0, 1); glVertex2f(x, y + th)
    glEnd()


def draw_overlay(labels, T, any_tracked):
    glUseProgram(0)
    glDisable(GL_DEPTH_TEST)
    glDisable(GL_CULL_FACE)
    glDepthMask(GL_TRUE)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    glOrtho(0, WIN_W, 0, WIN_H, -1, 1)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    glEnable(GL_TEXTURE_2D)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    m = 12 * WIN_SCALE
    draw_quad_2d(HUD_TITLE, m, WIN_H - m - HUD_TITLE[2], 0.9)
    if not any_tracked:
        a = 0.65 + 0.3 * math.sin(T * 3)
        draw_quad_2d(HUD_HINT, (WIN_W - HUD_HINT[1]) / 2, m * 2, a)
    for mid, (u, v), alpha in labels:
        info = LABELS[mid]
        x = np.clip(u - info[1] / 2, m, WIN_W - info[1] - m)
        y = np.clip(v - info[2], m, WIN_H - info[2] - m)
        draw_quad_2d(info, x, y, alpha)
    glDisable(GL_TEXTURE_2D)
    glColor4f(1, 1, 1, 1)


# ---------------------------------------------------------------------------
# 9. Background + tracking
# ---------------------------------------------------------------------------
def draw_webcam_background(frame):
    glUseProgram(0)
    frame_rgb = cv2.cvtColor(cv2.flip(frame, 0), cv2.COLOR_BGR2RGB)
    glDisable(GL_DEPTH_TEST)
    glDisable(GL_BLEND)
    glDisable(GL_CULL_FACE)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    glActiveTexture(GL_TEXTURE0)
    glEnable(GL_TEXTURE_2D)
    glBindTexture(GL_TEXTURE_2D, bg_texture)
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, frame_rgb)
    glColor3f(1.0, 1.0, 1.0)
    glBegin(GL_QUADS)
    glTexCoord2f(0, 0); glVertex2f(-1, -1)
    glTexCoord2f(1, 0); glVertex2f(1, -1)
    glTexCoord2f(1, 1); glVertex2f(1, 1)
    glTexCoord2f(0, 1); glVertex2f(-1, 1)
    glEnd()
    glDisable(GL_TEXTURE_2D)


class Track:
    def __init__(self, R, t, now):
        self.R, self.t, self.last_seen, self.presence = R, t, now, 0.0


tracks = {}


def detect(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    out = {}
    if ids is None:
        return out
    for i, marker_id in enumerate(ids.flatten()):
        ok, rvec, tvec = cv2.solvePnP(obj_points, corners[i], camera_matrix, dist_coeffs,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            out[int(marker_id)] = (cv2.Rodrigues(rvec)[0], tvec.reshape(3))
    return out


def demo_detections(T):
    out = {}
    layout = ((0, -0.115, 12), (1, 0.0, 0), (2, 0.115, -12))
    if ONLY is not None:
        layout = ((ONLY, 0.0, 0),)
    for mid, x_off, yaw in layout:
        th = math.radians(58 + 3 * math.sin(T * 0.6 + mid))
        R = np.column_stack([[1, 0, 0], [0, -math.cos(th), math.sin(th)],
                             [0, -math.sin(th), -math.cos(th)]]) @ rot_z(math.radians(yaw))
        dist = 0.17 if ONLY is not None else 0.36
        out[mid] = (R, np.array([x_off, 0.06 * dist / 0.36, dist]))
    return out


def update_tracks(dets, now, dt):
    for mid, (R, t) in dets.items():
        tr = tracks.get(mid)
        if tr is None or now - tr.last_seen > 0.4:
            presence = tr.presence if tr else 0.0
            tr = tracks[mid] = Track(R, t, now)
            tr.presence = presence
        else:
            move = np.linalg.norm(t - tr.t)
            a = float(np.clip(0.35 + move * 60, 0.35, 1.0))
            tr.t = tr.t + a * (t - tr.t)
            U, _, Vt = np.linalg.svd(tr.R + a * (R - tr.R))
            tr.R = U @ Vt
            tr.last_seen = now
    for mid in list(tracks):
        tr = tracks[mid]
        if now - tr.last_seen < 0.25:
            tr.presence = min(1.0, tr.presence + dt / 0.7)
        else:
            tr.presence = max(0.0, tr.presence - dt / 0.35)
            if tr.presence == 0.0:
                del tracks[mid]


def ease_out_back(x):
    c1 = 1.9
    return 1 + (c1 + 1) * (x - 1) ** 3 + c1 * (x - 1) ** 2


# ---------------------------------------------------------------------------
# 10. Main loop
# ---------------------------------------------------------------------------
near, far = 0.001, 10.0
proj = np.zeros((4, 4), dtype=np.float32)
proj[0, 0] = 2.0 * fx / w
proj[1, 1] = 2.0 * fy / h
proj[2, 0] = 1.0 - (2.0 * cx / w)
proj[2, 1] = (2.0 * cy / h) - 1.0
proj[2, 2] = -(far + near) / (far - near)
proj[2, 3] = -1.0
proj[3, 2] = -2.0 * far * near / (far - near)

MODELS = {0: draw_water, 1: draw_earth_moon, 2: draw_atom}
GLOWS = {0: ((0.3, 0.6, 1.0), 0.10), 1: ((0.35, 0.55, 1.0), 0.10), 2: ((1.0, 0.5, 0.2), 0.18)}

start = last = time.perf_counter()
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False

    now = time.perf_counter()
    dt = min(now - last, 0.1)
    last = now
    T = now - start

    if DEMO:
        frame = demo_bg
        dets = demo_detections(T)
    else:
        ok, frame = cap.read()
        if not ok:
            break
        dets = detect(frame)
    update_tracks(dets, now, dt)

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    draw_webcam_background(frame)

    labels = []
    if tracks:
        glEnable(GL_DEPTH_TEST)
        glMatrixMode(GL_PROJECTION)
        glLoadMatrixf(proj)
        for marker_id, tr in sorted(tracks.items(), key=lambda kv: -kv[1].t[2]):
            SCALE = max(0.0, ease_out_back(tr.presence))
            if SCALE < 1e-3:
                continue
            kind = marker_id if marker_id in MODELS else 2
            view = np.eye(4, dtype=np.float32)
            view[:3, :3] = tr.R
            view[:3, 3] = tr.t
            view[1, :] *= -1
            view[2, :] *= -1
            VIEW_R = view[:3, :3].astype(np.float64)
            glMatrixMode(GL_MODELVIEW)
            glLoadMatrixf(np.ascontiguousarray(view.T))
            glScalef(SCALE, SCALE, SCALE)

            draw_pedestal()
            glow_c, glow_a = GLOWS[kind]
            MODELS[kind](T)
            draw_holo_base(ACCENTS[kind], T, glow_c, glow_a)

            # label anchored just in front of the pedestal
            pc = tr.R @ np.array([0, -0.047 * SCALE, 0]) + tr.t
            if pc[2] > 0.01:
                u = (fx * pc[0] / pc[2] + cx) * WIN_SCALE
                v = (h - (fy * pc[1] / pc[2] + cy)) * WIN_SCALE
                labels.append((kind, (u, v), min(1.0, tr.presence * 1.5)))
        glUseProgram(0)
        glDepthMask(GL_TRUE)
        glDisable(GL_BLEND)

    draw_overlay(labels, T, bool(tracks))
    pygame.display.flip()

    if SHOT and T > SHOT_AT:
        px = glReadPixels(0, 0, WIN_W, WIN_H, GL_RGB, GL_UNSIGNED_BYTE)
        img = np.frombuffer(px, np.uint8).reshape(WIN_H, WIN_W, 3)
        cv2.imwrite(SHOT, cv2.cvtColor(np.flipud(img), cv2.COLOR_RGB2BGR))
        print("Saved", SHOT)
        running = False

if cap is not None:
    cap.release()
pygame.quit()
