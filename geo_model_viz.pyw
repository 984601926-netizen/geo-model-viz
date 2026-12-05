"""三维地质建模可视化科研制图软件。
在 Windows 上运行。安装 requirements.txt 中的依赖后启动此文件。
"""
from __future__ import annotations
import csv
import os
import queue
import tempfile
import threading
import traceback
import time
from datetime import datetime
import hashlib
import json
import shutil
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from matplotlib.text import Text
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d import proj3d

APP_NAME = '三维地质建模可视化科研制图软件'
APP_VERSION = 'V1.0'
MM_TO_PT = 72.0 / 25.4
BORDER_LINE_PT = 0.3 * MM_TO_PT
OTHER_LINE_PT = 0.18 * MM_TO_PT
PUBLICATION_FONT_PT = 8.0  # 按作者指定使用8或9 pt；中文宋体，英文数字Times New Roman。
PUBLICATION_WIDTH_MM = 155.0


class RasterSafeChineseText(Text):
    """Agg预览用宋体轮廓，矢量导出仍保留可编辑文字。

    部分Matplotlib/FreeType组合将宋体内嵌点阵字的0/1覆盖率当成0/255，
    导致小字号中文近乎透明。只在栅格绘制时绕过点阵，不替换字体文件。
    """
    def draw(self, renderer):
        from matplotlib.backends.backend_agg import RendererAgg
        from matplotlib.patheffects import Normal
        previous = self.get_path_effects()
        if isinstance(renderer, RendererAgg):
            self.set_path_effects([Normal()])
        try:
            return super().draw(renderer)
        finally:
            self.set_path_effects(previous)


def configure_publication_fonts(font_size):
    """《地质通报》图件字体：英文与数字为Times New Roman，中文为宋体。"""
    plt.rcParams.update({
        # Matplotlib按字符选择字体：西文先用Times，缺少的汉字由宋体提供。
        'font.family': ['Times New Roman', 'SimSun'],
        'font.serif': ['Times New Roman', 'SimSun'],
        'font.sans-serif': ['SimSun'],
        'font.size': font_size,
        'font.weight': 'normal',
        'axes.linewidth': BORDER_LINE_PT,
        'grid.linewidth': OTHER_LINE_PT,
        'lines.linewidth': OTHER_LINE_PT,
        'xtick.major.width': OTHER_LINE_PT,
        'ytick.major.width': OTHER_LINE_PT,
        'xtick.minor.width': OTHER_LINE_PT,
        'ytick.minor.width': OTHER_LINE_PT,
        'axes.labelweight': 'normal',
        'axes.titleweight': 'normal',
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'Times New Roman',
        'mathtext.it': 'Times New Roman:italic',
        'mathtext.bf': 'Times New Roman:bold',
        'mathtext.bfit': 'Times New Roman:bold:italic',
        'mathtext.sf': 'Times New Roman',
        'mathtext.tt': 'Times New Roman',
        'mathtext.cal': 'Times New Roman:italic',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'pdf.use14corefonts': False,
        'svg.fonttype': 'none',
        'axes.unicode_minus': False,
    })


def apply_publication_style(fig, options):
    """统一图中文字、刻度、色标及指北针的字号和字体。"""
    from matplotlib.text import Text
    for obj in fig.findobj(match=Text):
        obj.set_fontfamily(getattr(obj, '_publication_font', ['Times New Roman', 'SimSun']))
        obj.set_fontsize(options['font'])
        obj.set_fontweight('normal')
    for ax in fig.axes:
        for spine in ax.spines.values():
            spine.set_linewidth(BORDER_LINE_PT)
        ax.tick_params(which='both', width=OTHER_LINE_PT, labelsize=options['font'])


def add_mixed_publication_text(fig, xy, text, *, coords='figure fraction', offset=None):
    """中西文分别使用实际字体文件，避免部分Agg版本的混排字体回退缺字。"""
    from matplotlib import font_manager
    from matplotlib.offsetbox import TextArea, HPacker, AnnotationBbox
    pieces = []
    for part in re.findall(r'[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef]+|[^\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef]+', text):
        family = 'SimSun' if any(ord(char) >= 0x2e80 for char in part) else 'Times New Roman'
        properties = font_manager.FontProperties(fname=font_manager.findfont(family, fallback_to_default=False),
                                                 size=plt.rcParams['font.size'])
        area = TextArea(part, textprops={'fontproperties': properties, 'color': '#222222'})
        if family == 'SimSun':
            original_text = area._text
            safe_text = RasterSafeChineseText(0, 0, part, fontproperties=properties, color='#222222')
            safe_text.set_transform(original_text.get_transform())
            area._text = safe_text
            area._children = [safe_text]
        area._text._publication_font = family
        pieces.append(area)
    packed = HPacker(children=pieces, pad=0, sep=0, align='baseline')
    kwargs = dict(xy=xy, xycoords=coords, frameon=False, pad=0, box_alignment=(.5,.5), annotation_clip=False)
    if offset is not None:
        kwargs.update(xybox=offset, boxcoords='offset points', box_alignment=(1.,.5))
    annotation = AnnotationBbox(packed, **kwargs)
    annotation.set_zorder(21)
    fig.add_artist(annotation)
    return annotation


def save_publication_files(fig, output, options, stem=None):
    """固定交付JPG和可编辑SVG源图，可选附加PNG与PDF。"""
    output = Path(output)
    dpi = int(options.get('dpi', 600))
    if dpi < 300:
        raise ValueError('投稿图件分辨率不得低于300 dpi。')
    apply_publication_style(fig, options)
    if stem is None:
        stem = '矿体三维模型' if options.get('view', '三维') == '三维' else '矿体' + options['view'] + '投影图'
    common = dict(dpi=dpi, facecolor='white', transparent=False)
    files = []
    fig.savefig(output / (stem + '.jpg'), pil_kwargs={'quality': 95, 'subsampling': 0}, **common)
    files.append(stem + '.jpg')
    if options.get('png', False):
        fig.savefig(output / (stem + '.png'), **common)
        files.append(stem + '.png')
    if options.get('pdf', False):
        fig.savefig(output / (stem + '.pdf'), **common)
        files.append(stem + '.pdf')
    # 源图保留矿体多边形与文字，便于矢量软件中继续修改。
    collections = [obj for ax in fig.axes for obj in ax.collections]
    states = [obj.get_rasterized() for obj in collections]
    try:
        for obj in collections:
            obj.set_rasterized(False)
        fig.savefig(output / (stem + '.svg'), **common)
        files.append(stem + '.svg')
    finally:
        for obj, state in zip(collections, states):
            obj.set_rasterized(state)
    return files


def read_blocks(path):
    raw = path.read_bytes()
    for encoding in ('utf-8-sig', 'gb18030'):
        try:
            content = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError('无法识别文本编码。')
    rows = []
    for line in content.splitlines():
        cells = line.strip().rstrip(',').split(',')
        try:
            vals = [float(c.strip()) for c in cells]
        except ValueError:
            continue  # 标题、列名不参与数据解析
        if len(vals) < 7:
            raise ValueError('数据行不足7列，应包含X、Y、Z、三个尺寸及TFe。')
        rows.append(vals[:7])
    data = np.asarray(rows, dtype=float)
    if data.ndim != 2 or not np.isfinite(data).all():
        raise ValueError('数据为空或含非有限数。')
    size = data[0, 3:6]
    if np.any(size <= 0) or not np.allclose(data[:, 3:6], size, rtol=0, atol=1e-7):
        raise ValueError('本图要求所有块体尺寸相同且为正数。')
    minimum = data[:, :3].min(axis=0)
    index = np.rint((data[:, :3] - minimum) / size).astype(int)
    if not np.allclose(index * size + minimum, data[:, :3], rtol=0, atol=1e-5):
        raise ValueError('质心未落在统一规则网格上。')
    if len(np.unique(index, axis=0)) != len(index):
        raise ValueError('存在重复块体，请核对。')
    occupied = np.zeros(index.max(axis=0) + 3, dtype=bool)
    occupied[tuple((index + 1).T)] = True
    # 仅将水平原点移到块体外包框西南角，Z保持输入标高。
    origin = minimum - size / 2
    return data, size, origin, occupied


def exterior_faces(occupied, size, origin):
    faces = []
    normals = []
    for axis in range(3):
        other = [a for a in range(3) if a != axis]
        for sign in (-1, 1):
            # 相邻格为空的面才是外表面；全部实体块均保留。
            exposed = occupied & ~np.roll(occupied, -sign, axis=axis)
            idx = np.argwhere(exposed) - 1
            base = idx * size
            base[:, 2] += origin[2]
            base[:, axis] += size[axis] if sign > 0 else 0
            corner = np.zeros((4, 3))
            corner[1, other[0]] = size[other[0]]
            corner[2, other] = size[other]
            corner[3, other[1]] = size[other[1]]
            faces.append(base[:, None, :] + corner[None, :, :])
            n = np.zeros((len(idx), 3))
            n[:, axis] = sign
            normals.append(n)
    return np.concatenate(faces), np.concatenate(normals)


def surface_geometry(prepared, faces, normals, enabled=False, passes=4):
    """细分后逐级增强Taubin圆滑；仅修改显示网格，保留原表面品位归属。"""
    info = dict(enabled=bool(enabled), method='none', maximum_displacement_m=0.)
    if not enabled:
        return faces, normals, np.arange(len(faces)), info
    if int(passes) != passes or not 1 <= passes <= 10:
        raise ValueError('圆滑程度必须是1～10的整数。')
    level = int(passes)
    from scipy.sparse import coo_matrix
    _, size, origin, _ = prepared
    offset = np.array([0., 0., origin[2]])
    integer = np.rint((faces.reshape(-1, 3)-offset)/size).astype(np.int64)
    points, inverse = np.unique(integer, axis=0, return_inverse=True)
    original = points*size + offset
    quads = inverse.reshape(-1, 4)
    # 共享边中点与面中心：每个原四边形细分为4个四边形，保证相邻面无裂缝。
    # 不细分时，单块的8个角移动后仍只是一个小方块，无法形成可见圆角。
    boundary_edges = np.stack([quads, np.roll(quads, -1, axis=1)], axis=-1).reshape(-1, 2)
    edges, edge_inverse = np.unique(np.sort(boundary_edges, axis=1), axis=0, return_inverse=True)
    middle = edge_inverse.reshape(-1, 4) + len(original)
    center = np.arange(len(quads)) + len(original) + len(edges)
    original = np.concatenate([original, original[edges].mean(axis=1), original[quads].mean(axis=1)])
    v0, v1, v2, v3 = quads.T
    e0, e1, e2, e3 = middle.T
    quads = np.stack([np.column_stack([v0,e0,center,e3]),
                      np.column_stack([e0,v1,e1,center]),
                      np.column_stack([center,e1,v2,e2]),
                      np.column_stack([e3,center,e2,v3])], axis=1).reshape(-1,4)
    quad_owners = np.repeat(np.arange(len(faces)), 4)
    edges = np.stack([quads, np.roll(quads, -1, axis=1)], axis=-1).reshape(-1, 2)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    row = np.concatenate([edges[:,0], edges[:,1]])
    col = np.concatenate([edges[:,1], edges[:,0]])
    graph = coo_matrix((np.ones(len(row)), (row,col)), shape=(len(original),len(original))).tocsr()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    vertices = original.copy()
    # 强度同时控制滤波尺度与位移上限，避免旧版4级以后碰到同一硬上限。
    iterations = 8 + 12 * (level - 1)
    limit = (.2 + .13 * level) * float(size.min())
    for _ in range(iterations):
        for factor in (.5, -.53):
            vertices += factor * (graph.dot(vertices)/degree[:,None]-vertices)
        delta = vertices-original
        distance = np.linalg.norm(delta, axis=1)
        vertices = original + delta*np.minimum(1.,limit/np.maximum(distance,1e-12))[:,None]
    triangles = np.concatenate([quads[:,[0,1,2]],quads[:,[0,2,3]]])
    geometry = vertices[triangles]
    owners = np.tile(quad_owners, 2)
    outward = normals[owners]
    normal = np.cross(geometry[:,1]-geometry[:,0], geometry[:,2]-geometry[:,0])
    lengths = np.linalg.norm(normal,axis=1)
    if np.any(lengths < 1e-10):
        raise ValueError('表面圆滑产生退化面，请降低圆滑程度。')
    normal /= lengths[:,None]
    reverse = np.sum(normal*outward,axis=1)<0
    normal[reverse] *= -1
    displacement = np.linalg.norm(vertices-original,axis=1)
    info.update(method='subdivided_Taubin', strength_level=level, iterations=iterations,
                maximum_displacement_m=float(np.linalg.norm(vertices-original,axis=1).max()),
                mean_displacement_m=float(displacement.mean()),
                displacement_limit_m=limit, input_surface_vertices=len(points),
                display_surface_vertices=len(vertices), subdivision_factor=2,
                connected_topology_unchanged=True, grade_assignment='original_face_owner')
    return geometry, normal, owners, info


def display_surface_normals(prepared, faces, normals):
    """只计算光照法线；不移动任何块体顶点，不改变TFe。"""
    _, size, origin, occupied = prepared
    field = ndimage.gaussian_filter(occupied.astype(np.float32), sigma=1.0)
    gradient = np.gradient(field, *size)
    centers = faces.mean(axis=1).copy()
    centers[:, 2] -= origin[2]
    coordinates = (centers / size + .5).T
    smooth = -np.column_stack([ndimage.map_coordinates(g, coordinates, order=1,
                        mode='nearest') for g in gradient])
    length = np.linalg.norm(smooth, axis=1)
    good = length > 1e-10
    smooth[good] /= length[good, None]
    smooth[~good] = normals[~good]
    blended = .7 * smooth + .3 * normals
    return blended / np.linalg.norm(blended, axis=1)[:, None]


def rotation_preview_geometry(prepared, max_faces=2000):
    """仅用于按住右键时的粗网格预览；完整表面与导出均不使用此几何。"""
    data, size, origin, _ = prepared
    index = np.rint((data[:, :3]-data[:, :3].min(axis=0))/size).astype(int)
    factor = 1
    while True:
        coarse = index // factor + 1
        shape = tuple(coarse.max(axis=0)+2)
        occupied = np.zeros(shape, dtype=bool)
        occupied[tuple(coarse.T)] = True
        coarse_size = size*factor
        faces, normals = exterior_faces(occupied, coarse_size, origin)
        if len(faces) <= max_faces:
            break
        factor += 1
    # 每个输入块均参与粗单元统计；此均值只用于拖动预览的临时颜色。
    flat = np.ravel_multi_index(coarse.T, shape)
    counts = np.bincount(flat, minlength=int(np.prod(shape)))
    sums = np.bincount(flat, weights=data[:, 6], minlength=len(counts))
    grades = np.divide(sums, counts, out=np.zeros_like(sums), where=counts>0).reshape(shape)
    centers = faces.mean(axis=1)-normals*coarse_size/2
    centers[:, 2] -= origin[2]
    owner = np.floor(centers/coarse_size+1e-6).astype(int)+1
    face_grades = grades[tuple(owner.T)]
    # 最外粗单元不能超出原始块体外包框。
    extent = np.ptp(data[:, :3], axis=0)+size
    low = np.array([0., 0., origin[2]])
    faces = np.clip(faces, low, low+extent)
    return faces, normals, face_grades, factor


def light_rgb(rgb, n, azim, elev, strength):
    """预先准备法线后按当前相机计算光照，拖动时不重复计算体素梯度。"""
    a, e = np.radians([azim, elev])
    view = np.array([np.cos(a)*np.cos(e), np.sin(a)*np.cos(e), np.sin(e)])
    la, le = a - np.radians(35), np.radians(50)
    light = np.array([np.cos(la)*np.cos(le), np.sin(la)*np.cos(le), np.sin(le)])
    diffuse = np.maximum(n @ light, 0)
    factor = (1-strength) + strength * (.42 + .58 * diffuse)
    halfway = (light + view) / np.linalg.norm(light + view)
    specular = np.maximum(n @ halfway, 0) ** 30
    return np.clip(rgb * factor[:, None] + strength*.07*specular[:, None]*(1-rgb), 0, 1)


def surface_lighting(rgb, prepared, faces, normals, azim, elev, strength):
    """柔和漫反射与少量高光；颜色来自原品位，光照只调整显示明暗。"""
    n = display_surface_normals(prepared, faces, normals)
    return light_rgb(rgb, n, azim, elev, strength)


def make_figure(prepared, faces, normals, options):
    data, size, origin, occ = prepared
    azim, elev = options['azim'], options['elev']
    grid = options['grid']
    from matplotlib.colors import to_rgb
    configure_publication_fonts(options['font'])
    plt.rcParams.update({
        'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    })
    if options.get('view', '三维') != '三维':
        return make_plane_figure(prepared, options)
    original_faces, original_normals = faces, normals
    geometry = options.get('_surface_geometry')
    if geometry is None:
        geometry = surface_geometry(prepared,faces,normals,options.get('smooth_surface',False),
                                     options.get('smooth_passes',4))
    faces, normals, owners, geometry_info = geometry
    width_mm = PUBLICATION_WIDTH_MM
    fig = plt.figure(figsize=(width_mm/25.4, (width_mm*150/183)/25.4), dpi=110 if options.get('_interactive') else 300)
    fig._ore_geometry_info = geometry_info
    ax = fig.add_axes([.07, .08, .81, .85], projection='3d', computed_zorder=False)
    extent = np.ptp(data[:, :3], axis=0) + size
    xmax, ymax = np.ceil(extent[:2]/grid)*grid
    zlo = float(np.floor((origin[2]-30)/grid)*grid)
    zhi = float(np.ceil((data[:, 2].max()+size[2]/2+10)/grid)*grid)
    ax.set(xlim=(0,xmax), ylim=(0,ymax), zlim=(zlo,zhi))
    # 留出刻度和轴标题的页边空间，避免狭长模型在固定投稿尺寸下裁字。
    ax.set_box_aspect((xmax,ymax,zhi-zlo), zoom=.90)
    ax.set_proj_type('ortho')
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    a, e = np.radians([azim,elev])
    viewer = np.array([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)])
    xfar, xnear = (0.,xmax) if viewer[0]>=0 else (xmax,0.)
    yfar, ynear = (0.,ymax) if viewer[1]>=0 else (ymax,0.)
    walls = [
        [(0,0,zlo),(xmax,0,zlo),(xmax,ymax,zlo),(0,ymax,zlo)],
        [(0,yfar,zlo),(xmax,yfar,zlo),(xmax,yfar,zhi),(0,yfar,zhi)],
        [(xfar,0,zlo),(xfar,ymax,zlo),(xfar,ymax,zhi),(xfar,0,zhi)]]
    ax.add_collection3d(Poly3DCollection(walls,facecolors=['#fafafa','#ffffff','#fcfcfc'],
                                        edgecolors='none',zorder=0))
    def line(points,color=None,width=OTHER_LINE_PT,zorder=1):
        p=np.asarray(points)
        ax.plot(p[:,0],p[:,1],p[:,2],color=options['grid_color'] if color is None else color,
                lw=width,zorder=zorder)
    for x in np.arange(0,xmax+.1,grid):
        line([(x,ynear,zlo),(x,yfar,zlo),(x,yfar,zhi)])
    for y in np.arange(0,ymax+.1,grid):
        line([(xnear,y,zlo),(xfar,y,zlo),(xfar,y,zhi)])
    for z in np.arange(zlo,zhi+.1,grid):
        line([(xnear,yfar,z),(xfar,yfar,z),(xfar,ynear,z)])
    # 正交相机下，背向观察者的外表面不可能可见；仅剔除背面，不删除块体。
    visible = np.ones(len(normals),dtype=bool) if options.get('_interactive') else normals @ viewer > 1e-9
    render_faces, render_normals = faces[visible], normals[visible]
    grade_mode = options.get('color_mode','按TFe着色')=='按TFe着色'
    if grade_mode:
        cmap,norm=grade_scale(data,options)
        centers=original_faces.mean(axis=1)-original_normals*size/2
        centers[:,2]-=origin[2]
        index=np.floor(centers/size+1e-6).astype(int)+1
        face_tfe=block_grade_grid(prepared)[tuple(index.T)][owners[visible]]
        if not np.isfinite(face_tfe).all():
            raise ValueError('外表面无法匹配块体品位。')
        colors=cmap(norm(face_tfe))[:,:3]
    else:
        colors=np.tile(to_rgb(options['color']),(len(render_faces),1))
    if options.get('lighting',True):
        colors=surface_lighting(colors,prepared,render_faces,render_normals,azim,elev,
                                float(options.get('light_strength',.75)))
    initial_visible = render_normals @ viewer > 1e-9
    mesh=Poly3DCollection(render_faces[initial_visible],facecolors=colors[initial_visible],edgecolors='none',
                          linewidths=0,antialiased=False,zorder=3)
    mesh.set_rasterized(True)
    ax.add_collection3d(mesh)
    fig._ore_axis = ax
    fig._ore_drag_surface = (mesh,render_faces,render_normals,colors)
    if options.get('_interactive'):
        low_geometry = options.get('_rotation_geometry')
        if low_geometry is None:
            low_geometry = rotation_preview_geometry(prepared)
        low_faces, low_normals, low_grades, factor = low_geometry
        low_colors = cmap(norm(low_grades))[:, :3] if grade_mode else np.tile(to_rgb(options['color']), (len(low_faces),1))
        drag_mesh = Poly3DCollection([], edgecolors='none', linewidths=0,
                                     antialiased=False, zorder=3, visible=False)
        ax.add_collection3d(drag_mesh)
        fig._ore_fast_surface = (drag_mesh, low_faces, low_normals, low_colors)
        fig._ore_rotation_options = (bool(options.get('lighting',True)), float(options.get('light_strength',.75)))
        fig._ore_rotation_factor = factor
    ax.disable_mouse_rotation()
    ranges=[(0,xmax),(0,ymax),(zlo,zhi)]
    for dimension in range(3):
        other=[k for k in range(3) if k!=dimension]
        for u in ranges[other[0]]:
            for v in ranges[other[1]]:
                points=np.zeros((2,3));points[:,other[0]]=u;points[:,other[1]]=v
                points[:,dimension]=ranges[dimension]
                line(points,'#626262',BORDER_LINE_PT,2)
    fig.canvas.draw()
    # 刻度位置随相机选择外侧边，文字始终在二维画布中保持水平。
    def project(point):
        u,v,_=proj3d.proj_transform(*point,ax.get_proj())
        xy=fig.transFigure.inverted().transform(ax.transData.transform((u,v)))
        return xy*np.array([fig.get_figwidth()*72,fig.get_figheight()*72])
    center=project((xmax/2,ymax/2,(zlo+zhi)/2))
    corners=[(x,y) for x in [0,xmax] for y in [0,ymax]]
    zx,zy=min(corners,key=lambda p:project((*p,zlo))[0])
    def edge_normal(start,end):
        p,q=project(start),project(end)
        delta=q-p
        if np.linalg.norm(delta)<45:
            return None
        normal=np.array([-delta[1],delta[0]])/np.linalg.norm(delta)
        if normal@((p+q)/2-center)<0:
            normal=-normal
        return normal
    def label(point,text,direction,distance,size=None):
        xy=project(point)+direction*distance
        xy/=np.array([fig.get_figwidth()*72,fig.get_figheight()*72])
        if any(ord(c)>=0x2e80 for c in text):
            add_mixed_publication_text(fig,xy,text)
        else:
            fig.text(*xy,text,ha='center',va='center',fontsize=options['font'],
                     rotation=0,rotation_mode='anchor',color='#222222')
    xn=edge_normal((0,ynear,zlo),(xmax,ynear,zlo))
    yn=edge_normal((xnear,0,zlo),(xnear,ymax,zlo))
    if xn is not None:
        count=max(1,min(6,int(np.linalg.norm(project((xmax,ynear,zlo))-project((0,ynear,zlo)))/40)))
        step=max(grid,np.ceil(xmax/(count*grid))*grid)
        for x in np.arange(0,xmax+.1,step):
            label((x,ynear,zlo),f'{x:.0f}',xn,13)
        label((xmax/2,ynear,zlo),'X / m',xn,36,10)
    if yn is not None:
        count=max(1,min(4,int(np.linalg.norm(project((xnear,ymax,zlo))-project((xnear,0,zlo)))/40)))
        step=max(grid,np.ceil(ymax/(count*grid))*grid)
        for y in np.arange(0,ymax+.1,step):
            if abs(y-ynear)>1e-6:
                label((xnear,y,zlo),f'{y:.0f}',yn,13)
        label((xnear,ymax/2,zlo),'Y / m',yn,36,10)
    count=max(1,min(8,int(np.linalg.norm(project((zx,zy,zhi))-project((zx,zy,zlo)))/(options['font']+8))))
    for z in np.arange(zlo,zhi+.1,max(grid,np.ceil((zhi-zlo)/(count*grid))*grid)):
        label((zx,zy,z),f'{z:.0f}',np.array([-1.,0.]),15)
    label((zx,zy,(zlo+zhi)/2),'标高 / m',np.array([-1.,0.]),55,10)
    if options.get('compass',True):
        add_north_arrow(fig,ax,options['north'])
    if grade_mode:
        add_grade_bar(fig,cmap,norm)
    apply_publication_style(fig, options)
    return fig


def block_grade_grid(prepared):
    data, size, origin, occ = prepared
    index = np.rint((data[:, :3] - data[:, :3].min(axis=0)) / size).astype(int) + 1
    values = np.full(occ.shape, np.nan)
    values[tuple(index.T)] = data[:, 6]
    return values


def grade_scale(data, options):
    from matplotlib.colors import Normalize
    low = float(options['grade_min']) if str(options.get('grade_min', '')).strip() else float(data[:, 6].min())
    high = float(options['grade_max']) if str(options.get('grade_max', '')).strip() else float(data[:, 6].max())
    if not np.isfinite([low, high]).all() or high < low:
        raise ValueError('TFe色标上限必须大于下限。')
    if high == low:
        if str(options.get('grade_min', '')).strip() or str(options.get('grade_max', '')).strip():
            raise ValueError('TFe色标上下限不能相等。')
        low, high = low - .5, high + .5
    palette = {'黄—橙—红': 'YlOrRd', '绿—黄—红': 'RdYlGn_r'}[options.get('palette', '黄—橙—红')]
    return plt.get_cmap(palette), Normalize(vmin=low, vmax=high, clip=True)


def add_grade_bar(fig, cmap, norm):
    from matplotlib.cm import ScalarMappable
    cax = fig.add_axes([.91, .53, .018, .28])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_ticks(np.linspace(norm.vmin, norm.vmax, 5))
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.1f'))
    cb.ax.tick_params(labelsize=8, length=2, pad=3)
    cb.ax.set_title('TFe / %', fontsize=9, pad=9)
    cb.outline.set_linewidth(BORDER_LINE_PT)


def plane_projection(prepared, view):
    """返回相机最近可见块体的TFe，不把沿深度的最大品位冒充表面品位。"""
    data, size, origin, occ = prepared
    occupied = occ[1:-1, 1:-1, 1:-1]
    values = block_grade_grid(prepared)[1:-1, 1:-1, 1:-1]
    depth, from_high = {'XZ': (1, False), 'XY': (2, True), 'YZ': (0, True)}[view]
    mask = occupied.any(axis=depth)
    index = (occupied.shape[depth] - 1 - np.argmax(np.flip(occupied, axis=depth), axis=depth)
             if from_high else np.argmax(occupied, axis=depth))
    grades = np.take_along_axis(values, np.expand_dims(index, depth), axis=depth).squeeze(axis=depth)
    return grades.T, mask.T


def make_plane_figure(prepared, options):
    from matplotlib.colors import ListedColormap
    from matplotlib.ticker import MultipleLocator, MaxNLocator
    configure_publication_fonts(options['font'])
    data, size, origin, occ = prepared
    view = options['view']
    axes = {'XZ': (0, 2), 'XY': (0, 1), 'YZ': (1, 2)}[view]
    horizontal, vertical = axes
    extent = np.ptp(data[:, :3], axis=0) + size
    low = [0., 0., float(origin[2])]
    image_extent = (low[horizontal], low[horizontal] + extent[horizontal],
                    low[vertical], low[vertical] + extent[vertical])
    fig = plt.figure(figsize=(PUBLICATION_WIDTH_MM / 25.4, (PUBLICATION_WIDTH_MM*150/183) / 25.4), dpi=110 if options.get('_interactive') else 300)
    ax = fig.add_axes([.15, .20, .68, .67])
    grades, mask = plane_projection(prepared, view)
    if options.get('color_mode', '按TFe着色') == '按TFe着色':
        cmap, norm = grade_scale(data, options)
        image = np.ma.masked_where(~mask, grades)
        ax.imshow(image, origin='lower', extent=image_extent, interpolation='nearest',
                  cmap=cmap, norm=norm, aspect='equal', zorder=2)
        add_grade_bar(fig, cmap, norm)
    else:
        ax.imshow(np.ma.masked_where(~mask, np.ones(mask.shape)), origin='lower',
                  extent=image_extent, interpolation='nearest', aspect='equal',
                  cmap=ListedColormap([options['color']]), vmin=0, vmax=1, zorder=2)
    grid = options['grid']
    for coord, setter in [(horizontal, ax.set_xlim), (vertical, ax.set_ylim)]:
        bottom = np.floor(low[coord] / grid) * grid
        top = np.ceil((low[coord] + extent[coord]) / grid) * grid
        setter(bottom, top if top > bottom else bottom + grid)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=3))
    ax.xaxis.set_minor_locator(MultipleLocator(grid))
    ax.yaxis.set_minor_locator(MultipleLocator(grid))
    ax.grid(which='both', color=options['grid_color'], linewidth=OTHER_LINE_PT)
    labels = ['X / m', 'Y / m', '标高 / m']
    ax.set_xlabel(labels[horizontal], fontsize=10, labelpad=12)
    if any(ord(c)>=0x2e80 for c in labels[vertical]):
        ax.set_ylabel('')
        add_mixed_publication_text(fig,(0,.5),labels[vertical],coords=ax.transAxes,offset=(-28,0))
    else:
        ax.set_ylabel(labels[vertical], fontsize=options['font'], labelpad=14)
    ax.tick_params(labelsize=options['font'], pad=6)
    for spine in ax.spines.values():
        spine.set_color('#666666')
        spine.set_linewidth(BORDER_LINE_PT)
    if options.get('compass', True):
        north = {'+Y': (0, 1, 0), '-Y': (0, -1, 0), '+X': (1, 0, 0), '-X': (-1, 0, 0)}[options['north']]
        vector = np.array([north[horizontal], north[vertical]], dtype=float)
        if np.linalg.norm(vector) > 0:
            draw_north_arrow(fig, vector)
        else:
            out_sign = 1 if view in ('YZ', 'XY') else -1
            depth = {'XZ': 1, 'XY': 2, 'YZ': 0}[view]
            text = 'N：出图面' if north[depth] * out_sign > 0 else 'N：入图面'
            add_mixed_publication_text(fig,(.86,.115),text)
    apply_publication_style(fig, options)
    return fig


def add_north_arrow(fig, ax, north='+Y'):
    """原创黑白双翼箭头，方向为水平北向在当前相机中的投影。"""
    from matplotlib.patches import Polygon
    direction = {'+Y': (0, 1, 0), '-Y': (0, -1, 0), '+X': (1, 0, 0), '-X': (-1, 0, 0)}[north]
    midpoint = np.array([(a + b) / 2 for a, b in [ax.get_xlim(), ax.get_ylim(), ax.get_zlim()]])
    span = max(np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim())) * .1
    ends = [midpoint, midpoint + np.array(direction) * span]
    xy = []
    for p in ends:
        u, v, _ = proj3d.proj_transform(*p, ax.get_proj())
        xy.append(ax.transData.transform((u, v)))
    vector = xy[1] - xy[0]
    draw_north_arrow(fig, vector)


def draw_north_arrow(fig, vector):
    from matplotlib.patches import Polygon
    vector /= np.linalg.norm(vector)
    side = np.array([vector[1], -vector[0]])
    center_pt = np.array([fig.get_figwidth() * 72 * .88, fig.get_figheight() * 72 * .115])
    transform = lambda p: (center_pt + np.asarray(p)) / [fig.get_figwidth() * 72, fig.get_figheight() * 72]
    tip = vector * 15
    left = -vector * 11 - side * 5
    right = -vector * 11 + side * 5
    notch = -vector * 5
    for points, color in [([tip, left, notch], '#222222'), ([tip, notch, right], '#ffffff')]:
        patch = Polygon([transform(p) for p in points], closed=True, facecolor=color,
                        edgecolor='#222222', linewidth=OTHER_LINE_PT, transform=fig.transFigure, zorder=20)
        fig.add_artist(patch)
    at = transform(tip + vector * 11)
    fig.text(*at, 'N', ha='center', va='center', fontsize=10, color='#222222', zorder=21)


DRILL_FIELDS = {
    'hole': ('工程号', '孔号', '钻孔号', '钻孔编号', 'holeid', 'hole', 'bhid', 'drillholeid'),
    'east': ('开孔坐标E', '孔口坐标E', 'E', 'Easting', 'East', '开孔坐标X', '孔口X', '孔口坐标X', 'X'),
    'north': ('开孔坐标N', '孔口坐标N', 'N', 'Northing', 'North', '开孔坐标Y', '孔口Y', '孔口坐标Y', 'Y'),
    'elevation': ('开孔坐标R', '开孔坐标Z', '孔口坐标Z', '孔口标高', '标高', '高程', 'Z', 'R', 'RL', 'Elevation'),
    'end': ('最大深度', '最大孔深', '终孔深度', '总深度', '孔深', '钻孔深度', 'MaxDepth', 'TotalDepth', 'EOH', 'Depth'),
    'kind': ('轨迹类型', '孔迹线', 'TraceType'),
    'depth': ('深度', '测斜深度', '测点深度', 'Depth', 'MD', 'At'),
    'azimuth': ('方位角', '方位', 'Azimuth', 'Azi', 'Az'),
    'dip': ('倾角', '测斜倾角', 'Dip', 'Inclination'),
    'from': ('从', '深度自', '起始深度', '样品起始深度', '起深', 'From', 'DepthFrom', 'FromDepth'),
    'to': ('至', '深度至', '终止深度', '样品结束深度', '止深', 'To', 'DepthTo', 'ToDepth'),
}
DRILL_TABLES = {
    'collar': ('孔口定位表', ('hole', 'east', 'north', 'elevation', 'end'), ('开孔', '孔口', '定位', '钻孔信息', 'collar')),
    'survey': ('测斜表', ('hole', 'depth', 'azimuth', 'dip'), ('测斜', 'survey')),
    'assay': ('化验品位表', ('hole', 'from', 'to'), ('化验', '品位', '品味', '样品', 'assay')),
}
DRILL_DEPTH_TOLERANCE = 1e-6


def drill_header(value):
    return re.sub(r'\s+|[_\-]|[（(](?:m|度|°|％|%)[）)]$|[％%°]$', '', str(value).strip().casefold())


def drill_columns(header, fields):
    names = [drill_header(value) for value in header]
    columns = {}
    for field in fields:
        for alias in DRILL_FIELDS[field]:
            name = drill_header(alias)
            if name in names:
                if names.count(name) != 1:
                    return {}
                columns[field] = names.index(name)
                break
        else:
            return {}
    return columns


def drill_source_sheets(path):
    if path.suffix.lower() == '.xls':
        import xlrd
        with xlrd.open_workbook(path, on_demand=True) as book:
            for sheet in book.sheets():
                yield sheet.name, [sheet.row_values(i) for i in range(sheet.nrows)]
        return
    if path.suffix.lower() == '.xlsx':
        import openpyxl
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            for sheet in book.worksheets:
                yield sheet.title, list(sheet.values)
        finally:
            book.close()
        return
    if path.suffix.lower() not in ('.csv', '.txt', '.tsv', '.dat'):
        raise ValueError(f'{path.name}：请选择导出的 XLS、XLSX 或文本表格。')
    raw = path.read_bytes()
    encoding = 'utf-16' if raw.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig'
    try:
        content = raw.decode(encoding)
    except UnicodeDecodeError:
        content = raw.decode('gb18030')
    lines = content.splitlines()
    for separator in ('\t', ',', ';'):
        if any(separator in line for line in lines[:20]):
            yield path.stem, list(csv.reader(lines, delimiter=separator))
            return
    yield path.stem, [line.split() for line in lines]


@dataclass(frozen=True)
class DrillTable:
    path: Path
    sheet: str
    header: tuple
    columns: dict
    rows: tuple

    def location(self, row=None):
        label = f'{self.path.name} / {self.sheet}' if self.sheet != self.path.stem else self.path.name
        return label if row is None else f'{label} 第 {row} 行'


def select_drill_table(path, sheets, role):
    label, fields, hints = DRILL_TABLES[role]
    matches = []
    for sheet, records in sheets:
        for index, record in enumerate(records[:20]):
            columns = drill_columns(record, fields)
            if not columns:
                continue
            header = tuple(str(value).strip() if value is not None else '' for value in record)
            rows = tuple(
                (i, (tuple(row) + (None,) * len(header))[:len(header)])
                for i, row in enumerate(records[index+1:], index+2)
                if any(value is not None and str(value).strip() for value in row)
            )
            if rows:
                matches.append(DrillTable(path, sheet, header, columns, rows))
            break
    preferred = [table for table in matches if any(hint in table.sheet.casefold() for hint in hints)]
    if len(matches) == 1:
        return matches[0]
    if len(preferred) == 1:
        return preferred[0]
    if matches:
        raise ValueError(f'{path.name} 有多个工作表符合{label}：' +
                         '、'.join(table.sheet for table in (preferred or matches)) +
                         '。请将目标工作表另存为独立表格后选择。')
    raise ValueError(f'{path.name} 找不到{label}。需要列：' +
                     '、'.join(DRILL_FIELDS[field][0] for field in fields) + '。')


def drill_number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        value = float(str(value).strip().rstrip('%％'))
    except ValueError:
        return None
    return value if np.isfinite(value) else None


def read_drill_tables(paths):
    sheets = {}
    tables = {}
    for role, path in paths.items():
        if path not in sheets:
            sheets[path] = list(drill_source_sheets(path))
        tables[role] = select_drill_table(path, sheets[path], role)
    return tables


def drill_grade_columns(assay):
    used = set(assay.columns.values())
    extra_ids = {'样品编号', '样号', '编号', 'sampleid', 'sampleno', 'sample', '样长', '样品长度', 'length', '厚度'}
    return [
        name for index, name in enumerate(assay.header)
        if name and assay.header.count(name) == 1 and index not in used and drill_header(name) not in extra_ids
        and any(drill_number(row[index]) is not None for _, row in assay.rows)
    ]


def drill_value(table, row, field, line):
    value = drill_number(row[table.columns[field]])
    if value is None:
        raise ValueError(f'{table.location(line)}：“{table.header[table.columns[field]]}”需要有效数字。')
    return value


def drill_hole_id(table, row, line):
    value = row[table.columns['hole']]
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    name = '' if value is None else str(value).strip()
    if not name:
        raise ValueError(f'{table.location(line)}：孔号为空。')
    return name.casefold(), name


def drill_trace(origin, station_depths, directions, sample_depths, straight=False):
    """曲线孔按最小曲率法展开，按测深拆分绘制，保留测斜点和样段端点。"""
    stations = np.unique(np.r_[station_depths, sample_depths])
    if len(station_depths) == 1:
        return stations, origin + stations[:, None] * directions[0]
    # 测点间用球面插值更新方向，跨0°时不会错误绕到反方向。
    left = np.clip(np.searchsorted(station_depths, stations, side='right') - 1, 0, len(station_depths)-2)
    start, end = directions[left], directions[left+1]
    span = station_depths[left+1] - station_depths[left]
    fraction = np.clip((stations-station_depths[left])/span, 0., 1.)
    angle = np.arccos(np.clip(np.einsum('ij,ij->i', start, end), -1., 1.))
    if np.any(np.pi-angle < 1e-7):
        raise ValueError('相邻测斜方向接近反向，无法唯一拟合轨迹。')
    if straight:
        midpoint = (stations[:-1] + stations[1:]) * .5
        interval = np.clip(np.searchsorted(station_depths, midpoint, side='right')-1, 0, len(station_depths)-1)
        displacement = np.diff(stations)[:, None] * directions[interval]
    else:
        sinc = np.sinc(angle / np.pi)
        a = (1-fraction) * np.sinc((1-fraction)*angle/np.pi) / sinc
        b = fraction * np.sinc(fraction*angle/np.pi) / sinc
        orientation = a[:, None]*start + b[:, None]*end
        dogleg = np.arccos(np.clip(np.einsum('ij,ij->i', orientation[:-1], orientation[1:]), -1., 1.))
        ratio = np.ones_like(dogleg)
        curved = dogleg > 1e-8
        ratio[curved] = 2 * np.tan(dogleg[curved]/2) / dogleg[curved]
        displacement = (.5*np.diff(stations)*ratio)[:, None] * (orientation[:-1] + orientation[1:])
    return stations, origin + np.vstack([np.zeros(3), np.cumsum(displacement, axis=0)])


def build_drill_geometry(tables, grade, angle_sign, xy_mode, minimum_grade):
    collar, survey, assay = (tables[key] for key in DRILL_TABLES)
    xy = [collar.columns['east'], collar.columns['north']]
    # 该3DMine工程模板的开孔表按 Y（东）、X（北）记录坐标。
    known_yx_template = collar.header[:6] == ('孔号', 'Y', 'X', 'Z', '最大深度', '孔迹线')
    swap = xy_mode == 'Y 向东，X 向北' or (xy_mode == '自动识别' and known_yx_template)
    if swap:
        xy.reverse()
    xy_columns = [collar.header[index] for index in xy]
    kind = drill_columns(collar.header, ('kind',)).get('kind')
    collars = {}
    for line, row in collar.rows:
        key, name = drill_hole_id(collar, row, line)
        east, north = (drill_value(collar, row, field, line) for field in ('east', 'north'))
        height, end = (drill_value(collar, row, field, line) for field in ('elevation', 'end'))
        if key in collars or end <= 0:
            raise ValueError(f'{collar.location(line)}：孔号 {name} 重复或最大孔深不大于 0。')
        if swap:
            east, north = north, east
        straight = kind is not None and str(row[kind]).strip().casefold() in ('直线', 'straight', 'linear')
        collars[key] = (name, np.array([east, north, height]), end, straight)

    surveys, samples = defaultdict(list), defaultdict(list)
    for line, row in survey.rows:
        key, name = drill_hole_id(survey, row, line)
        if key not in collars:
            raise ValueError(f'{survey.location(line)}：孔号 {name} 在孔口表中不存在。')
        depth, azimuth, dip = (drill_value(survey, row, field, line) for field in ('depth', 'azimuth', 'dip'))
        end = collars[key][2]
        if not 0 <= depth <= end + DRILL_DEPTH_TOLERANCE or not 0 <= azimuth <= 360 or abs(dip) > 90:
            raise ValueError(f'{survey.location(line)}：孔号 {name} 的测深、方位角或倾角越界'
                             f'（测深 {depth:g}，方位 {azimuth:g}°，倾角 {dip:g}°）。')
        surveys[key].append((min(depth, end), azimuth, dip * angle_sign))
    percent = drill_header(grade) in ('tfe', '全铁', '全铁品位', '全铁品味', 'fe', '铁品位')
    grade_index = assay.header.index(grade)
    invalid = absent = excluded = 0
    for line, row in assay.rows:
        key, name = drill_hole_id(assay, row, line)
        if key not in collars:
            raise ValueError(f'{assay.location(line)}：孔号 {name} 在孔口表中不存在。')
        start, stop = (drill_value(assay, row, field, line) for field in ('from', 'to'))
        end = collars[key][2]
        if not 0 <= start < min(stop, end) or stop > end + DRILL_DEPTH_TOLERANCE:
            raise ValueError(f'{assay.location(line)}：孔号 {name} 的样段界限无效（{start:g}～{stop:g} m，孔深 {end:g} m）。')
        value = drill_number(row[grade_index])
        if value is None or abs(value) >= 1e30:
            value = np.nan
            absent += 1
        elif percent and not 0 <= value <= 100:
            value = np.nan
            invalid += 1
        elif minimum_grade is not None and value < minimum_grade:
            value = np.nan
            excluded += 1
        samples[key].append((start, min(stop, end), value, line))

    colored_segments, colored_values, tracks, collar_colors = [], [], [], []
    count = extrapolated = 0
    collar_xyz = np.stack([record[1] for record in collars.values()])
    offset = np.r_[np.floor(collar_xyz[:, :2].min(axis=0)/100)*100, 0.]
    for key, (name, xyz, end, straight) in collars.items():
        if not surveys[key]:
            raise ValueError(f'孔号 {name} 缺少测斜记录。直孔可添加深度 0、方位 0°、倾角 -90° 的测点。')
        depth, azimuth, dip = np.asarray(sorted(surveys[key])).T
        if np.any(np.diff(depth) <= 0):
            raise ValueError(f'{survey.location()}：孔号 {name} 存在重复测深。')
        extrapolated += int(depth[0] > 0 or depth[-1] < end)
        azimuth, dip = np.radians(azimuth), np.radians(dip)
        directions = np.column_stack([np.cos(dip)*np.sin(azimuth), np.cos(dip)*np.cos(azimuth), np.sin(dip)])
        intervals = sorted(samples[key], key=lambda value: value[0])
        for previous, current in zip(intervals, intervals[1:]):
            if current[0] < previous[1] - DRILL_DEPTH_TOLERANCE:
                raise ValueError(f'{assay.location(current[3])}：孔号 {name} 的化验区间重叠。')
        breaks = np.unique([0., end, *depth, *(point for interval in intervals for point in interval[:2])])
        # 只细分绘制轨迹的线段，样段品位不会被插值。
        draw_depths = np.concatenate([np.linspace(a, b, int(np.ceil((b-a)/5))+1)[:-1]
                                      for a, b in zip(breaks[:-1], breaks[1:])] + [breaks[-1:]])
        try:
            draw_depths, points = drill_trace(xyz-offset, depth, directions, draw_depths, straight)
        except ValueError as error:
            raise ValueError(f'孔号 {name}：{error}') from error
        tracks.append(points)
        total_length = total_grade = 0.
        for start, stop, value, _ in intervals:
            if np.isfinite(value):
                i, j = np.searchsorted(draw_depths, [start, stop])
                part = points[i:j+1]
                colored_segments.append(np.stack([part[:-1], part[1:]], axis=1))
                colored_values.append(np.full(j-i, value))
                count += 1
                total_length += stop-start
                total_grade += (stop-start)*value
        collar_colors.append(total_grade/total_length if total_length else np.nan)
    return {
        'segments': np.concatenate(colored_segments) if colored_segments else np.empty((0, 2, 3)),
        'values': np.concatenate(colored_values) if colored_values else np.empty(0),
        'tracks': tracks, 'collars': collar_xyz-offset,
        'collar_colors': np.asarray(collar_colors), 'origin': offset, 'xy_columns': xy_columns,
        'total': len(assay.rows), 'colored': count, 'invalid': invalid, 'missing': absent,
        'filtered': excluded, 'extrapolated': extrapolated, 'percent': percent,
    }


def make_drill_figure(data, options):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.ticker import MaxNLocator
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    configure_publication_fonts(options['font'])
    single = options.get('view') == '三维轨迹'
    height_mm = 127 if single else 142
    fig = Figure(figsize=(PUBLICATION_WIDTH_MM/25.4, height_mm/25.4), dpi=120, facecolor='white')
    FigureCanvasAgg(fig)
    size = 50
    left, right, lower, upper = .121, .534, .145, .597
    width, height = size/PUBLICATION_WIDTH_MM, size/height_mm
    bounds = [(x, y, width, height)
              for y in (upper, lower) for x in (left, right)]
    if single:
        ax3 = fig.add_axes([.075, .10, .80, .82], projection='3d', computed_zorder=False)
    else:
        layout = fig.add_gridspec(2, 2, left=left, right=right+width, bottom=lower, top=upper+height,
                                  wspace=(right-left-width)/width, hspace=(upper-lower-height)/height)
        ax3 = fig.add_subplot(layout[0, 0], projection='3d', computed_zorder=False)
        xy, xz, yz = [fig.add_subplot(layout[row, col]) for row, col in ((0,1), (1,0), (1,1))]
    ax3.set_proj_type('ortho')
    ax3.view_init(elev=options['elev'], azim=options['azim'])
    ax3.mouse_init(rotate_btn=1, pan_btn=[], zoom_btn=[])
    if 'axes3d.mouserotationstyle' in matplotlib.rcParams:
        matplotlib.rcParams['axes3d.mouserotationstyle'] = 'azel'
    ax3.tick_params(pad=0)
    fig._drill_axis = ax3
    segments, tracks = data['segments'], data['tracks']
    values, collars = data['values'], data['collars']
    cmap = matplotlib.colormaps[options['palette']]
    if len(values) and options.get('show_grade', True):
        lo, hi = values.min(), values.max()
        norm = Normalize(lo if lo < hi else lo-.5, hi if lo < hi else hi+.5)
        colors = cmap(norm(values))
    else:
        norm, colors = None, np.empty((0, 4))
    points = np.concatenate(tracks)
    low, high = points.min(axis=0), points.max(axis=0)
    span = np.maximum(high-low, 1)
    low, high = low-.055*span, high+.055*span
    ax3.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
    ax3.set_box_aspect(high-low, zoom=.89 if single else .72)
    for axis in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        axis.set_major_locator(MaxNLocator(3))
        axis.pane.fill = False
    ax3.set_xlabel('X', labelpad=2)
    ax3.set_ylabel('Y', labelpad=2)
    ax3.set_zlabel('Z', labelpad=1)
    ax3.zaxis.set_label_position('lower')
    ax3.zaxis.set_ticks_position('lower')

    track_color = '#777e87'
    track_style = dict(colors=track_color, alpha=.76, linewidths=OTHER_LINE_PT, zorder=2)
    # 坐标范围已按全部顶点设置。跳过自动缩放，允许各孔折线有不同的顶点数。
    ax3.add_collection(Line3DCollection(tracks, **track_style), autolim=False)
    if norm is not None:
        ax3.add_collection(Line3DCollection(segments, colors=colors, linewidths=1.65, zorder=3), autolim=False)
    ax3.scatter(*collars.T, s=9, facecolors='white', edgecolors=track_color,
                linewidths=.48, depthshade=False, zorder=4)

    if single:
        add_mixed_publication_text(fig, (.475, .96), '钻孔三维轨迹')
    else:
        xy.add_collection(LineCollection([path[:, :2] for path in tracks], **track_style))
        summary = data['collar_colors']
        have_grade = np.isfinite(summary) if norm is not None else np.zeros(len(collars), dtype=bool)
        xy.scatter(collars[~have_grade, 0], collars[~have_grade, 1], s=10, facecolors='white',
                   edgecolors=track_color, linewidths=.48, zorder=4)
        if np.any(have_grade):
            xy.scatter(collars[have_grade, 0], collars[have_grade, 1], s=13, c=summary[have_grade],
                       cmap=cmap, norm=norm, edgecolors='#45484c', linewidths=.32, zorder=4)
        xy_span = max((high-low)[:2])
        xy_center = (high+low)[:2] / 2
        xy.set(xlim=xy_center[0]+np.array([-.5,.5])*xy_span,
               ylim=xy_center[1]+np.array([-.5,.5])*xy_span, xlabel='X / m', ylabel='Y / m')
        for axis, horizontal in ((xz, 0), (yz, 1)):
            axis.add_collection(LineCollection([path[:, [horizontal, 2]] for path in tracks], **track_style))
            if norm is not None:
                axis.add_collection(LineCollection(segments[:, :, [horizontal, 2]], colors=colors, linewidths=1.65, zorder=3))
            axis.set(xlim=(low[horizontal], high[horizontal]), ylim=(low[2], high[2]),
                     xlabel=('X / m', 'Y / m')[horizontal], ylabel='Z / m')
        for axis in (xy, xz, yz):
            axis.xaxis.set_major_locator(MaxNLocator(4))
            axis.yaxis.set_major_locator(MaxNLocator(5))
            axis.set_axisbelow(True)
            axis.grid(color='#e1e3e5', linewidth=.45)
        for rect, title in zip(bounds, ('(a) 三维轨迹', '(b) XY 平面投影', '(c) XZ 投影', '(d) YZ 投影')):
            add_mixed_publication_text(fig, (rect[0]+rect[2]/2, rect[1]+rect[3]+.019), title)
    if norm is not None:
        cax = fig.add_axes([.904, .257, .013, .535])
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=MaxNLocator(6))
        if values.min() == values.max():
            bar.set_ticks([values[0]])
        grade_label = options['grade'] + (' / %' if data['percent'] and not re.search('[%％]', options['grade']) else '')
        add_mixed_publication_text(fig, (.919, .822), grade_label)
    east, north, _ = data['origin']
    add_mixed_publication_text(fig, (.49, .055), f'坐标单位为 m。平面坐标基点 E = {east:,.0f}，N = {north:,.0f}')
    if norm is not None and not single:
        add_mixed_publication_text(fig, (.49, .026), '灰线为完整孔迹，平面图孔口按已着色样段的长度加权均值着色')
    apply_publication_style(fig, options)
    return fig


class BoreholePage:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk

        self.root = root
        self.frame = ttk.Frame(root, padding=12)
        self.frame.columnconfigure(0, weight=1)
        self.frame.rowconfigure(2, weight=1)
        self.busy = False
        self.canvas = None
        self.events = queue.Queue()
        self.tables = None
        self.last_output = None
        defaults = dict(collar='', survey='', assay='', out='', grade='', minimum='',
                        dip='向下为负（3DMine）', xy='自动识别', azim='-55', elev='24',
                        palette='红—黄—绿（由低到高）', show_grade=True, view='四视图')
        self.vars = {key: (tk.BooleanVar if isinstance(value, bool) else tk.StringVar)(root, value=value)
                     for key, value in defaults.items()}
        files = ttk.Frame(self.frame)
        files.grid(row=0, column=0, sticky='ew')
        files.columnconfigure(1, weight=1)
        workbook = ttk.Frame(files)
        workbook.grid(row=0, column=0, columnspan=3, sticky='ew', pady=(0, 5))
        ttk.Button(workbook, text='选择三表工作簿', command=lambda: self.choose_file('workbook')).pack(side='left')
        ttk.Label(workbook, text='支持分别选表，或一次读取同一 Excel 中的三个工作表。').pack(side='left', padx=10)
        file_rows = [(role, spec[0]) for role, spec in DRILL_TABLES.items()] + [('out', '图片保存到')]
        for row, (role, label) in enumerate(file_rows, 1):
            ttk.Label(files, text=label).grid(row=row, column=0, sticky='w', padx=(0, 8), pady=2)
            ttk.Entry(files, textvariable=self.vars[role]).grid(row=row, column=1, sticky='ew', pady=2)
            ttk.Button(files, text='选择目录' if role=='out' else '选择文件',
                       command=lambda key=role: self.choose_file(key)).grid(row=row, column=2, padx=(8, 0), pady=2)

        settings = ttk.LabelFrame(self.frame, text='绘图设置', padding=(8, 4))
        settings.grid(row=1, column=0, sticky='ew', pady=7)
        ttk.Label(settings, text='着色字段').grid(row=0, column=0, sticky='w')
        self.grade_choice = ttk.Combobox(settings, state='readonly', textvariable=self.vars['grade'], width=12)
        self.grade_choice.grid(row=0, column=1, sticky='w', pady=2)
        ttk.Label(settings, text='下限（留空不限）').grid(row=0, column=2, padx=(12, 3))
        ttk.Entry(settings, textvariable=self.vars['minimum'], width=8).grid(row=0, column=3, sticky='w')
        ttk.Checkbutton(settings, text='叠加品位', variable=self.vars['show_grade']).grid(
            row=0, column=4, padx=(10, 0), sticky='w')
        ttk.Combobox(settings, textvariable=self.vars['view'], values=('四视图', '三维轨迹'), state='readonly',
                     width=11).grid(row=0, column=5, sticky='w')
        for col, (label, key, choices) in enumerate([
            ('倾角约定', 'dip', ('向下为负（3DMine）', '向下为正')),
            ('坐标对应', 'xy', ('自动识别', 'X 向东，Y 向北', 'Y 向东，X 向北')),
            ('色带', 'palette', ('红—黄—绿（由低到高）', '黄—橙—红（由低到高）')),
        ]):
            ttk.Label(settings, text=label).grid(row=1, column=2*col, padx=(0 if col==0 else 12, 4), pady=2)
            ttk.Combobox(settings, textvariable=self.vars[key], values=choices, state='readonly', width=20).grid(
                row=1, column=2*col+1, sticky='w')
        ttk.Label(settings, text='方位视角 / °').grid(row=2, column=0, sticky='w')
        ttk.Spinbox(settings, textvariable=self.vars['azim'], from_=-180, to=180, increment=5, width=7).grid(
            row=2, column=1, sticky='w')
        ttk.Label(settings, text='俯视角 / °').grid(row=2, column=2, sticky='e', padx=(0, 4))
        ttk.Spinbox(settings, textvariable=self.vars['elev'], from_=-90, to=90, increment=5, width=7).grid(
            row=2, column=3, sticky='w')
        ttk.Label(settings, text='三维图支持鼠标左键拖动').grid(row=2, column=4, columnspan=2, sticky='w', padx=(10, 0))

        self.preview_area = tk.Canvas(self.frame, background='white', highlightthickness=1, highlightbackground='#d4d8dc')
        self.preview_area.grid(row=2, column=0, sticky='nsew')
        self.preview_area.bind('<Configure>', self.resize)
        self.preview_area.create_text(20, 20, anchor='nw', fill='#575c62', tags='placeholder',
                                      text='选择孔口、测斜和化验三张表，点击“更新预览”。')
        actions = ttk.Frame(self.frame)
        actions.grid(row=3, column=0, sticky='ew', pady=(7, 0))
        for label, command in [('更新预览', lambda: self.run(False)), ('保存高清图', lambda: self.run(True)),
                               ('打开输出文件夹', self.open_output)]:
            ttk.Button(actions, text=label, command=command).pack(side='left', padx=(0, 8))
        self.progress = ttk.Progressbar(actions, mode='indeterminate', length=105)
        self.progress.pack(side='right')
        self.status = tk.StringVar(root, value='按孔号连接三张表。默认按 TFe 着色，可在预览后选择其他数字字段。')
        ttk.Label(self.frame, textvariable=self.status, wraplength=850).grid(row=4, column=0, sticky='w', pady=(5, 0))

    def choose_file(self, key):
        from tkinter import filedialog
        if key == 'out':
            value = filedialog.askdirectory(parent=self.root, title='选择钻孔图保存目录')
        else:
            types = [('钻孔表格', '*.xls *.xlsx *.csv *.txt *.tsv *.dat')] if key != 'workbook' else [('Excel 工作簿', '*.xls *.xlsx')]
            value = filedialog.askopenfilename(parent=self.root, title='选择三表工作簿' if key=='workbook' else '选择'+DRILL_TABLES[key][0],
                                              filetypes=types)
        if not value:
            return
        for role in DRILL_TABLES if key=='workbook' else (key,):
            self.vars[role].set(value)
        if key in ('assay', 'workbook'):
            self.vars['grade'].set('')
            self.grade_choice.configure(values=())
        if not self.vars['out'].get():
            self.vars['out'].set(str(Path(value).parent))

    def run(self, exporting):
        from tkinter import messagebox
        if self.busy:
            return
        try:
            options = {key: value.get() for key, value in self.vars.items()}
            paths = {role: Path(options[role]).expanduser().resolve() for role in DRILL_TABLES}
            for role, path in paths.items():
                if not path.is_file():
                    raise ValueError('请选择存在的' + DRILL_TABLES[role][0] + '文件。')
            if exporting and not options['out'].strip():
                raise ValueError('请选择图片保存目录。')
            for key, low, high in [('azim', -180, 180), ('elev', -90, 90)]:
                value = drill_number(options[key])
                if value is None or not low <= value <= high:
                    raise ValueError(f'请填写有效的视角，范围 {low}°～{high}°。')
                options[key] = value
            minimum = drill_number(options['minimum'])
            if options['minimum'].strip() and minimum is None:
                raise ValueError('品位下限应为数字，或留空。')
            options.update(font=PUBLICATION_FONT_PT, dpi=600, png=True, pdf=True,
                           palette='RdYlGn' if options['palette'].startswith('红') else 'YlOrRd')
        except (OSError, ValueError) as error:
            messagebox.showerror('请检查钻孔绘图设置', str(error), parent=self.root)
            return
        self.busy = True
        self.locked = []
        pending = list(self.frame.winfo_children())
        while pending:
            widget = pending.pop()
            pending.extend(widget.winfo_children())
            if widget.winfo_class() in ('TEntry', 'TSpinbox', 'TCombobox', 'TButton', 'TCheckbutton'):
                self.locked.append((widget, str(widget.cget('state'))))
                widget.configure(state='disabled')
        self.progress.start(15)
        self.status.set('正在读取钻孔数据并绘图……')
        threading.Thread(target=self.worker, args=(paths, options, minimum, exporting), daemon=True).start()

    def worker(self, paths, options, minimum, exporting):
        try:
            fingerprint = []
            for path in paths.values():
                stat = path.stat()
                fingerprint.append((path, stat.st_size, stat.st_mtime_ns))
            if self.tables is None or fingerprint != self.tables[0]:
                self.tables = (fingerprint, read_drill_tables(paths))
            tables = self.tables[1]
            available = drill_grade_columns(tables['assay'])
            if not available:
                raise ValueError('化验品位表中找不到可用于着色的数值列。')
            if options['grade'] not in available:
                preferred = ('tfe', '全铁品位', '全铁品味', '全铁', '品位', 'fe', 'grade')
                options['grade'] = next((name for alias in preferred for name in available
                                         if drill_header(name)==alias), available[0])
            data = build_drill_geometry(tables, options['grade'], 1 if options['dip'].startswith('向下为负') else -1,
                                        options['xy'], minimum)
            fig = make_drill_figure(data, options)
            output = None
            if exporting:
                output = Path(options['out']) / ('钻孔绘图_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
                output.mkdir(parents=True, exist_ok=False)
                stem = '钻孔三维轨迹' if options['view']=='三维轨迹' else '钻孔轨迹四视图'
                files = save_publication_files(fig, output, options, stem=stem)
                record = dict(options, outputs=files, collars=len(data['collars']), east_north_columns=data['xy_columns'],
                              horizontal_origin_m=data['origin'][:2].tolist(),
                              counts={key: data[key] for key in ('total','colored','invalid','missing','filtered','extrapolated')},
                              sheets={role: table.sheet for role, table in tables.items()},
                              trajectory='最小曲率法。直线类型按各测点方向分段。首末测站以外沿端点方向延伸。',
                              plan_colors='平面图孔口按已着色样段的长度加权平均值着色，空心表示没有着色。',
                              excluded_colors='空值、非有限值、占位值、超出0～100%的铁品位以及低于设置下限的样段不着色。')
                (output/'钻孔绘图设置.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
            self.events.put((fig, data, available, options['grade'], output))
        except ImportError as error:
            self.events.put(f'缺少读取 Excel 的组件 {error.name}。可使用已安装相应组件的 Python，或将表格另存为 CSV。')
        except Exception as error:
            self.events.put(str(error))

    def poll(self):
        from tkinter import messagebox
        try:
            event = self.events.get_nowait()
        except queue.Empty:
            return
        self.busy = False
        self.progress.stop()
        for widget, state in self.locked:
            widget.configure(state=state)
        if isinstance(event, str):
            self.status.set('绘图失败。请检查文件、字段和计算参数。')
            messagebox.showerror('钻孔绘图失败', event, parent=self.root)
            return
        fig, data, fields, grade, output = event
        self.grade_choice.configure(values=fields)
        self.vars['grade'].set(grade)
        self.show_figure(fig)
        status = f'{len(data["collars"])} 条完整孔迹。{data["colored"]:,}/{data["total"]:,} 个样段可着色'
        for key, label in [('invalid', '铁品位越界'), ('missing', '缺失或无效'), ('filtered', '低于下限')]:
            if data[key]:
                status += f'。{label} {data[key]} 段'
        status += f'。坐标采用 {data["xy_columns"][0]} 向东、{data["xy_columns"][1]} 向北。'
        if data['extrapolated']:
            status += f' {data["extrapolated"]} 口钻孔的孔口或孔底沿最近测点方向延伸。'
        if output:
            self.last_output = output
            status += f' 已保存到 {output}'
        self.status.set(status)

    def show_figure(self, fig):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self.close_canvas()
        self.preview_area.delete('placeholder')
        self.canvas = FigureCanvasTkAgg(fig, master=self.preview_area)
        self.rotating = False
        self.canvas.mpl_connect('button_press_event', self.begin_camera)
        self.canvas.mpl_connect('button_release_event', self.sync_camera)
        self.resize()
        self.canvas.draw_idle()

    def begin_camera(self, event):
        self.rotating = event.button == 1 and event.inaxes is self.canvas.figure._drill_axis

    def sync_camera(self, event):
        ax = self.canvas.figure._drill_axis
        if self.rotating:
            self.vars['azim'].set(f'{(ax.azim+180)%360-180:.2f}')
            self.vars['elev'].set(f'{np.clip(ax.elev,-90,90):.2f}')
        self.rotating = False

    def resize(self, event=None):
        if self.canvas is not None:
            fig = self.canvas.figure
            ratio = fig.get_figwidth()/fig.get_figheight()
            width = max(1, min(self.preview_area.winfo_width()-4, (self.preview_area.winfo_height()-4)*ratio))
            self.canvas.get_tk_widget().place(relx=.5, rely=.5, anchor='center', width=int(width), height=max(1,int(width/ratio)))

    def close_canvas(self):
        if self.canvas is not None:
            widget = self.canvas.get_tk_widget()
            if self.canvas._idle_draw_id is not None:
                widget.after_cancel(self.canvas._idle_draw_id)
                self.canvas._idle_draw_id = None
            widget.destroy()
            self.canvas._tkphoto = None
            self.canvas = None

    def open_output(self):
        from tkinter import messagebox
        path = self.last_output or self.vars['out'].get()
        if path and Path(path).is_dir():
            os.startfile(str(path))
        else:
            messagebox.showinfo('提示', '请先选择输出目录。', parent=self.root)


class DrawingApp:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk
        self.root, self.tk, self.ttk = root, tk, ttk
        self.busy, self.cache, self.photo = False, None, None
        self.latest_preview = None
        self.interactive_canvas = None
        self.drag_state = None
        self.closed = False
        self.events = queue.Queue()
        settings_base = Path(os.environ.get('LOCALAPPDATA') or (Path.home() / 'AppData' / 'Local'))
        self.settings_path = settings_base / 'GeoModelViz' / 'settings.json'
        self.temp = tempfile.TemporaryDirectory(prefix='ore_3d_preview_')
        self.rotation_timer = None
        self.rotation_pending = None
        self.rotation_last_frame = 0.
        self.smoothing_timer = None
        root.title(f'{APP_NAME} {APP_VERSION}')
        root.geometry(f'{min(1240, root.winfo_screenwidth()-80)}x{min(840, root.winfo_screenheight()-100)}')
        root.minsize(min(900, root.winfo_screenwidth()-80), min(620, root.winfo_screenheight()-100))
        saved = {}
        try:
            saved = json.loads(self.settings_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            pass
        defaults = dict(input='', out='', azim=38, elev=16,
                        grid=100, font=PUBLICATION_FONT_PT, north='+Y', compass=True, color='#992b21',
                        grid_color='#c4c6c8', jpg=True, png=True, pdf=True, svg=True, dpi=600,
                        view='三维', color_mode='按TFe着色', palette='黄—橙—红', grade_min='', grade_max='',
                        lighting=True, light_strength=.75, smooth_surface=False, smooth_passes=4)
        defaults.update(saved)
        if str(defaults['font']) not in ('8', '8.0', '9', '9.0'):
            defaults['font'] = PUBLICATION_FONT_PT
        defaults.update(jpg=True, svg=True)
        defaults['dpi'] = max(300, int(defaults.get('dpi', 600)))
        self.vars = {}
        for key, val in defaults.items():
            cls = tk.BooleanVar if isinstance(val, bool) else tk.StringVar
            self.vars[key] = cls(root, value=val)
        navigation = ttk.Frame(root, padding=(12, 8, 12, 0))
        navigation.pack(fill='x')
        self.mode = tk.StringVar(root, value='矿体绘图')
        self.switch_button = ttk.Button(navigation, text='切换到钻孔绘图', command=self.switch_mode)
        self.switch_button.pack(side='right')
        ttk.Label(navigation, textvariable=self.mode).pack(side='left')
        self.drill_page = None
        panel = ttk.Frame(root, padding=12)
        self.ore_page = panel
        panel.pack(fill='both', expand=True)
        panel.rowconfigure(1, weight=1)
        panel.columnconfigure(1, weight=1)
        files = ttk.Frame(panel)
        files.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0, 10))
        files.columnconfigure(1, weight=1)
        ttk.Label(files, text='质心点文件').grid(row=0, column=0, padx=(0, 8))
        ttk.Entry(files, textvariable=self.vars['input']).grid(row=0, column=1, sticky='ew')
        ttk.Button(files, text='选择文件', command=self.choose_input).grid(row=0, column=2, padx=(8, 0))
        ttk.Label(files, text='图片保存到').grid(row=1, column=0, pady=(8, 0), padx=(0, 8))
        ttk.Entry(files, textvariable=self.vars['out']).grid(row=1, column=1, sticky='ew', pady=(8, 0))
        ttk.Button(files, text='选择目录', command=self.choose_out).grid(row=1, column=2, padx=(8, 0), pady=(8, 0))
        sidebar = ttk.Frame(panel)
        sidebar.grid(row=1, column=0, sticky='ns', padx=(0, 12))
        sidebar.rowconfigure(0, weight=1)
        scroller = tk.Canvas(sidebar, width=268, highlightthickness=0)
        scroller.grid(row=0, column=0, sticky='nsew')
        scroll = ttk.Scrollbar(sidebar, orient='vertical', command=scroller.yview)
        scroll.grid(row=0, column=1, sticky='ns')
        scroller.configure(yscrollcommand=scroll.set)
        controls = ttk.Frame(scroller)
        inner = scroller.create_window((0, 0), window=controls, anchor='nw')
        controls.bind('<Configure>', lambda e: scroller.configure(scrollregion=scroller.bbox('all')))
        scroller.bind('<Configure>', lambda e: scroller.itemconfigure(inner, width=e.width))
        self.control_scroller = scroller
        actions = ttk.Frame(sidebar)
        actions.grid(row=1, column=0, columnspan=2, sticky='ew', pady=(8, 0))
        camera = ttk.LabelFrame(controls, text='视角与网格', padding=12)
        camera.pack(fill='x')
        presets = ttk.Frame(camera)
        presets.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0, 8))
        for mode in ['三维', 'XZ', 'XY', 'YZ']:
            ttk.Button(presets, text=mode, width=5, command=lambda m=mode: self.select_view(m)).pack(side='left', padx=1)
        appearances = ttk.Frame(camera)
        appearances.grid(row=1, column=0, columnspan=2, sticky='ew', pady=(0, 6))
        ttk.Button(appearances, text='参考图画风', command=self.reference_style).pack(side='left', expand=True, fill='x')
        ttk.Button(appearances, text='TFe立体配色', command=self.tfe_style).pack(side='left', expand=True, fill='x', padx=(4,0))
        for row, (key, title, low, high, inc) in enumerate([
            ('azim', '左右视角（度）', -180, 180, 5), ('elev', '俯视角（度）', 5, 80, 5),
            ('grid', '网格间距（m）', 10, 5000, 50), ('font', '字号（pt）', 8, 9, 1)], start=2):
            ttk.Label(camera, text=title).grid(row=row, column=0, sticky='w', pady=5)
            ttk.Spinbox(camera, from_=low, to=high, increment=inc, width=8,
                        textvariable=self.vars[key]).grid(row=row, column=1, padx=(10, 0), pady=5)
        ttk.Label(camera, text='当前视图：').grid(row=6, column=0, sticky='w')
        ttk.Label(camera, textvariable=self.vars['view']).grid(row=6, column=1, sticky='w')
        ttk.Label(camera, text='统一字号：8或9 pt。\n中文宋体；英文数字Times New Roman。\n右键拖动旋转，松开恢复细节。',
                  foreground='#666666').grid(row=7, column=0, columnspan=2, sticky='w', pady=(8, 0))
        ttk.Checkbutton(camera, text='立体光照（不改变形状）', variable=self.vars['lighting']).grid(
            row=8, column=0, columnspan=2, sticky='w', pady=(8,4))
        ttk.Label(camera, text='光照强度 0～1').grid(row=9, column=0, sticky='w')
        ttk.Spinbox(camera, from_=0, to=1, increment=.1, width=8,
                    textvariable=self.vars['light_strength']).grid(row=9,column=1,padx=(10,0))
        ttk.Checkbutton(camera, text='三维表面圆滑（可选）', variable=self.vars['smooth_surface']).grid(
            row=10,column=0,columnspan=2,sticky='w',pady=(9,4))
        ttk.Label(camera,text='圆滑程度 1～10').grid(row=11,column=0,sticky='w')
        ttk.Spinbox(camera,from_=1,to=10,increment=1,width=8,
                    textvariable=self.vars['smooth_passes']).grid(row=11,column=1,padx=(10,0))
        ttk.Label(camera,text='调节程度会启用圆滑并自动更新。\n1级轻微，10级最强；仅三维有效。\n原始块体和TFe值保持不变。',foreground='#666666').grid(
            row=12,column=0,columnspan=2,sticky='w',pady=(6,0))
        grade = ttk.LabelFrame(controls, text='TFe品位配色', padding=10)
        grade.pack(fill='x', pady=(10, 0))
        ttk.Combobox(grade, textvariable=self.vars['color_mode'],
                     values=['按TFe着色', '统一颜色'], state='readonly', width=22).grid(row=0, column=0, columnspan=2, sticky='ew', pady=3)
        ttk.Combobox(grade, textvariable=self.vars['palette'],
                     values=['黄—橙—红', '绿—黄—红'], state='readonly', width=22).grid(row=1, column=0, columnspan=2, sticky='ew', pady=3)
        for row, key, label in [(2, 'grade_min', '色标下限'), (3, 'grade_max', '色标上限')]:
            ttk.Label(grade, text=label).grid(row=row, column=0, sticky='w', pady=3)
            ttk.Entry(grade, textvariable=self.vars[key], width=10).grid(row=row, column=1, pady=3)
        ttk.Label(grade, text='留空：按文件TFe范围自动设置。', foreground='#666666').grid(row=4, column=0, columnspan=2, pady=(5, 0))
        style = ttk.LabelFrame(controls, text='配色与指北针', padding=12)
        style.pack(fill='x', pady=(10, 0))
        self.color_buttons = {}
        for row, (key, title) in enumerate([('color', '单色模式颜色'), ('grid_color', '网格颜色')]):
            ttk.Label(style, text=title).grid(row=row, column=0, sticky='w', pady=5)
            b = tk.Button(style, text='选择颜色', bg=self.vars[key].get(),
                          command=lambda k=key: self.choose_color(k), width=9)
            b.grid(row=row, column=1, padx=10)
            self.color_buttons[key] = b
        ttk.Checkbutton(style, text='右下角显示指北针', variable=self.vars['compass']).grid(
            row=2, column=0, columnspan=2, sticky='w', pady=8)
        ttk.Label(style, text='北方对应').grid(row=3, column=0, sticky='w')
        ttk.Combobox(style, textvariable=self.vars['north'], values=['+Y', '-Y', '+X', '-X'],
                     state='readonly', width=7).grid(row=3, column=1, padx=10)
        ttk.Label(style, text='指北针方向随视角变化。', foreground='#666666').grid(
            row=4, column=0, columnspan=2, sticky='w', pady=(8, 0))
        formats = ttk.LabelFrame(controls, text='导出格式', padding=10)
        formats.pack(fill='x', pady=(10, 0))
        ttk.Label(formats, text='固定保存：JPG + SVG源图').grid(row=0, column=0, columnspan=2, sticky='w')
        for i, name in enumerate(['png', 'pdf']):
            ttk.Checkbutton(formats, text='附加'+name.upper(), variable=self.vars[name]).grid(row=1, column=i)
        ttk.Label(formats, text='分辨率（dpi）').grid(row=2, column=0, sticky='w')
        ttk.Combobox(formats, textvariable=self.vars['dpi'], values=['300','600','1200'], state='readonly', width=7).grid(row=2,column=1)
        ttk.Label(formats, text='边框0.3mm；其余0.18mm。\n输出图宽155mm。', foreground='#666666').grid(row=3,column=0,columnspan=2,sticky='w',pady=(6,0))
        self.preview_button = ttk.Button(actions, text='更新预览', command=self.preview)
        self.preview_button.pack(fill='x', pady=(12, 6))
        self.save_button = ttk.Button(actions, text='保存高清图', command=self.export)
        self.save_button.pack(fill='x', pady=6)
        ttk.Button(actions, text='打开输出文件夹', command=self.open_output).pack(fill='x', pady=6)
        self.progress = ttk.Progressbar(actions, mode='indeterminate')
        self.progress.pack(fill='x', pady=8)
        self.canvas = tk.Canvas(panel, bg='white', highlightthickness=1, highlightbackground='#d4d8dc')
        self.canvas.grid(row=1, column=1, sticky='nsew')
        self.canvas.bind('<Configure>', self.resize_preview)
        self.canvas.create_text(300, 220, text='选择质心点文件，再点击“更新预览”', fill='#777777', tags='image')
        self.status = tk.StringVar(value='三维预览：按住鼠标右键拖动旋转，松开后更新光照和坐标。')
        ttk.Label(panel, textvariable=self.status, wraplength=1050).grid(
            row=2, column=0, columnspan=2, sticky='w', pady=(10, 0))
        root.after(100, self.poll)
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.vars['smooth_surface'].trace_add('write', lambda *_: self.queue_smoothing_preview())
        self.vars['smooth_passes'].trace_add('write', lambda *_: self.queue_smoothing_preview(strength_changed=True))

    def switch_mode(self):
        if self.busy or (self.drill_page is not None and self.drill_page.busy):
            return
        if self.mode.get() == '矿体绘图':
            if self.smoothing_timer is not None:
                self.root.after_cancel(self.smoothing_timer)
                self.smoothing_timer = None
            self.ore_page.pack_forget()
            if self.drill_page is None:
                self.drill_page = BoreholePage(self.root)
            self.drill_page.frame.pack(fill='both', expand=True)
            self.mode.set('钻孔绘图')
            self.switch_button.configure(text='返回矿体绘图')
        else:
            self.drill_page.frame.pack_forget()
            self.ore_page.pack(fill='both', expand=True)
            self.mode.set('矿体绘图')
            self.switch_button.configure(text='切换到钻孔绘图')

    def queue_smoothing_preview(self, strength_changed=False):
        """合并连续编辑，停顿后自动刷新；强度编辑同时开启三维圆滑。"""
        if self.closed:
            return
        if self.smoothing_timer is not None:
            self.root.after_cancel(self.smoothing_timer)
            self.smoothing_timer = None
        try:
            strength = float(self.vars['smooth_passes'].get())
            if not np.isfinite(strength) or not 1 <= strength <= 10 or strength != int(strength):
                return
        except ValueError:
            return  # 输入10时可能暂时出现空字符串，不在编辑中弹错误。
        if strength_changed and not self.vars['smooth_surface'].get():
            self.vars['smooth_surface'].set(True)
            if self.smoothing_timer is not None:
                self.root.after_cancel(self.smoothing_timer)
        self.smoothing_timer = self.root.after(650, self.refresh_smoothing_preview)

    def refresh_smoothing_preview(self):
        self.smoothing_timer = None
        if self.closed:
            return
        if self.vars['view'].get() != '三维':
            self.status.set('圆滑只用于三维表面；请切换“三维”查看，平面投影保留原始块体。')
            return
        if self.busy:
            self.smoothing_timer = self.root.after(250, self.refresh_smoothing_preview)
        elif Path(self.vars['input'].get()).is_file():
            self.preview()

    def choose_input(self):
        from tkinter import filedialog
        current = self.vars['input'].get().strip()
        folder = Path(current).parent if current else Path.home()
        p = filedialog.askopenfilename(title='选择3DMine块体质心文件',
             initialdir=str(folder if folder.is_dir() else Path.home()),
             filetypes=[('质心点文本', '*.txt *.csv *.dat'), ('所有文件', '*.*')])
        if p:
            self.vars['input'].set(p)
            self.vars['out'].set(str(Path(p).parent))
            self.preview()

    def choose_out(self):
        from tkinter import filedialog
        p = filedialog.askdirectory(title='选择图片保存目录', initialdir=self.vars['out'].get())
        if p:
            self.vars['out'].set(p)

    def choose_color(self, key):
        from tkinter import colorchooser
        _, color = colorchooser.askcolor(initialcolor=self.vars[key].get(), parent=self.root)
        if color:
            self.vars[key].set(color)
            self.color_buttons[key].configure(bg=color)

    def snapshot(self):
        options = {k: v.get() for k, v in self.vars.items()}
        for key in ['azim', 'elev', 'grid', 'font', 'light_strength', 'smooth_passes', 'dpi']:
            options[key] = float(options[key])
            if not np.isfinite(options[key]):
                raise ValueError('参数必须是有限数字。')
        if options['view'] not in ['三维', 'XZ', 'XY', 'YZ']:
            raise ValueError('请选择三维、XZ、XY或YZ视图。')
        if options['view'] == '三维' and (not -180 <= options['azim'] <= 180 or not 5 <= options['elev'] <= 80):
            raise ValueError('左右视角范围为−180～180°，俯视角为5～80°。')
        if not 0 <= options['light_strength'] <= 1:
            raise ValueError('光照强度范围为0～1。')
        if not 1 <= options['smooth_passes'] <= 10 or int(options['smooth_passes']) != options['smooth_passes']:
            raise ValueError('圆滑程度必须是1～10的整数。')
        options['smooth_passes'] = int(options['smooth_passes'])
        if options['font'] not in (8, 9) or options['grid'] < 1:
            raise ValueError('字号请选择8或9 pt，网格间距至少1m。')
        if options['dpi'] < 300 or options['dpi'] != int(options['dpi']):
            raise ValueError('图件分辨率须为不低于300dpi的整数。')
        options['dpi'] = int(options['dpi'])
        for key in ['grade_min', 'grade_max']:
            if str(options[key]).strip() and not np.isfinite(float(options[key])):
                raise ValueError('色标范围必须是有限数字，或留空自动设置。')
        if not Path(options['input']).is_file():
            raise ValueError('请先选择存在的质心点文件。')
        return options

    def preview(self):
        self.start(False)

    def select_view(self, mode):
        self.vars['view'].set(mode)
        self.preview()

    def reference_style(self):
        for key, val in dict(view='三维',azim=38,elev=16,color_mode='统一颜色',
                              color='#8a1c15',lighting=True,light_strength=.85).items():
            self.vars[key].set(val)
        self.color_buttons['color'].configure(bg=self.vars['color'].get())
        self.preview()

    def tfe_style(self):
        for key, val in dict(view='三维',color_mode='按TFe着色',lighting=True,light_strength=.65).items():
            self.vars[key].set(val)
        self.preview()

    def export(self):
        self.start(True)

    def start(self, exporting):
        from tkinter import messagebox
        if self.busy:
            return
        try:
            options = self.snapshot()
            if exporting and not options['out'].strip():
                raise ValueError('请选择图片保存目录。')
        except (ValueError, OSError) as e:
            messagebox.showerror('请检查输入', str(e), parent=self.root)
            return
        self.busy = True
        self.locked_widgets = []
        def lock(parent):
            for child in parent.winfo_children():
                if child.winfo_class() in ('TEntry', 'TSpinbox', 'TCombobox', 'TButton', 'TCheckbutton', 'Button'):
                    self.locked_widgets.append((child, str(child.cget('state'))))
                    child.configure(state='disabled')
                lock(child)
        lock(self.root)
        self.preview_button.configure(state='disabled')
        self.save_button.configure(state='disabled')
        self.progress.start(15)
        self.status.set('正在生成图片，请稍候……' if exporting else '正在读取块体并生成预览……')
        threading.Thread(target=self.worker, args=(options, exporting), daemon=True).start()

    def worker(self, options, exporting):
        fig = None
        export_fig = None
        try:
            path = Path(options['input'])
            stat = path.stat()
            key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
            if self.cache is None or self.cache[0] != key:
                prepared = read_blocks(path)
                faces, normals = exterior_faces(prepared[3], prepared[1], prepared[2])
                self.cache = (key, prepared, faces, normals)
            _, prepared, faces, normals = self.cache
            enabled = options['smooth_surface'] and options['view']=='三维'
            geometry_key = (key, enabled, options['smooth_passes'])
            if getattr(self,'geometry_key',None) != geometry_key:
                self.geometry_data = surface_geometry(prepared,faces,normals,enabled,options['smooth_passes'])
                self.geometry_key = geometry_key
            render_options = dict(options, _surface_geometry=self.geometry_data)
            if options['view']=='三维':
                if getattr(self,'rotation_geometry_key',None) != key:
                    self.rotation_geometry = rotation_preview_geometry(prepared)
                    self.rotation_geometry_key = key
                render_options['_rotation_geometry'] = self.rotation_geometry
            fig = make_figure(prepared, faces, normals, dict(render_options,_interactive=True))
            output = None
            if exporting:
                name = '三维绘图_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                output = Path(options['out']) / name
                output.mkdir(parents=True, exist_ok=False)
                export_fig = make_figure(prepared,faces,normals,render_options)
                exported_files = save_publication_files(export_fig, output, options)
                shutil.copy2(Path(__file__), output / Path(__file__).name)
                record = dict(options)
                record.update(block_count=len(prepared[0]), block_size_m=prepared[1].tolist(),
                              horizontal_origin=prepared[2][:2].tolist(),
                              source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              geometry_smoothing=bool(enabled), actual_elevation=True,
                              display_surface=self.geometry_data[3], exported_files=exported_files,
                              publication_style=dict(chinese_font='SimSun / 宋体', western_font='Times New Roman',
                                                     font_size_pt=options['font'], border_line_mm=.3, other_line_mm=.18,
                                                     width_mm=PUBLICATION_WIDTH_MM, dpi=options['dpi']),
                              disclosure_review='图件是否可公开须由作者结合数据授权及保密要求核实，程序不作自动认定')
                (output / '绘图设置.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
                (output / '绘图说明.txt').write_text(
                    f'全部{len(prepared[0]):,}个块体参与绘图。\n'
                    '长、宽分别沿原始X、Y轴表示相对距离；标高保持原值；XYZ等比例。\n'
                    f'指北针北向：{options["north"]}，方向随相机投影变化。\n'
                    f'视图：{options["view"]}；配色：{options["color_mode"]}。\n'
                    f'立体光照：{options["lighting"]}；强度：{options["light_strength"]}。\n'
                    '光照仅调整显示明暗，柔和法线仅用于着色，不移动任何块体顶点。\n'
                    '品位色标表示基础颜色；关闭光照可逐色对照色标。\n'
                    'TFe配色读取每块的原始第7列；不会用坐标代替品位，也不改变品位值。\n'
                    '正视图显示该方向最前方块体的品位，不是剖切图或沿深度最大品位图。\n'
                    '默认采用连续品位配色，未复制3DMine未知的分级断点。\n'
                    f'三维表面圆滑：{enabled}；程度：{options["smooth_passes"]}。\n'
                    f'显示网格最大顶点位移：{self.geometry_data[3]["maximum_displacement_m"]:.4f}米。\n'
                    '关闭圆滑时保留原块体外形；开启时细分显示表面后做Taubin圆滑。\n'
                    '1～10级逐级提高圆滑迭代数与位移上限，设置JSON记录实际参数。\n'
                    '圆滑不删除块体、不改原始TFe；颜色仍归属于原表面块体，不对品位插值。\n'
                    '圆滑结果用于展示；边界测量和定量评价应使用原始几何。\n'
                    f'JPG分辨率为{options["dpi"]}dpi，同时保存SVG可编辑源图及本次绘图程序。\n'
                    '中文为宋体，英文数字为Times New Roman；全图统一字号。\n'
                    f'字号{options["font"]}pt；可选8或9 pt。\n'
                    '边框线0.3mm，其余线0.18mm；本程序不绘制断层。\n'
                    '如在矢量软件中添加断层，断层线须设为0.3mm。\n'
                    '图宽155mm；改动成图物理尺寸会改变最终字号与线宽，请按原尺寸使用。\n'
                    'SVG保留矿体多边形和文字；PNG/PDF为可选附加格式。\n'
                    '提交前请作者核对图件及数据授权、坐标标注等是否可公开，必要时按单位要求处理。\n', encoding='utf-8')
            self.events.put(('done', fig, options, str(output) if output else None, len(prepared[0])))
            fig = None  # 所有权交给主线程中的交互画布。
        except Exception:
            self.events.put(('error', traceback.format_exc()))
        finally:
            if fig is not None:
                plt.close(fig)
            if export_fig is not None:
                plt.close(export_fig)

    def poll(self):
        from tkinter import messagebox
        if self.closed:
            return
        if self.drill_page is not None:
            self.drill_page.poll()
        try:
            while True:
                event = self.events.get_nowait()
                self.busy = False
                for widget, state in self.locked_widgets:
                    widget.configure(state=state)
                self.progress.stop()
                self.preview_button.configure(state='normal')
                self.save_button.configure(state='normal')
                if event[0] == 'error':
                    self.status.set('生成失败，请检查文件或参数。')
                    messagebox.showerror('生成失败', event[1].splitlines()[-1], parent=self.root)
                    (Path(self.temp.name) / 'error.txt').write_text(event[1], encoding='utf-8')
                else:
                    _, preview, options, output, count = event
                    self.show_interactive_figure(preview)
                    try:
                        self.settings_path.parent.mkdir(parents=True, exist_ok=True)
                        self.settings_path.write_text(json.dumps(options, ensure_ascii=False, indent=2), encoding='utf-8')
                    except OSError:
                        pass
                    smoothing = ('；圆滑'+str(options['smooth_passes'])+'级' if options['smooth_surface'] else '；圆滑关闭') if options['view']=='三维' else '；平面投影不圆滑'
                    self.status.set(f'已显示 {count:,} 个块体{smoothing}。' + (f'图片已保存到：{output}' if output else '右键拖动为快速预览，松开恢复完整细节；满意后保存高清图。'))
                    if output:
                        self.last_output = output
                        messagebox.showinfo('保存完成', '高清图片已保存。点击“打开输出文件夹”即可查看。', parent=self.root)
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def resize_preview(self, event=None):
        if self.interactive_canvas is None:
            return
        width=max(1,self.canvas.winfo_width()-8)
        height=max(1,self.canvas.winfo_height()-8)
        ratio=183/150
        if width/height>ratio:
            width=height*ratio
        else:
            height=width/ratio
        self.interactive_canvas.get_tk_widget().place(relx=.5,rely=.5,anchor='center',width=int(width),height=int(height))

    def show_interactive_figure(self, fig):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        if self.interactive_canvas is not None:
            old=self.interactive_canvas
            widget=old.get_tk_widget()
            for attr in ('_idle_draw_id','_event_loop_id'):
                timer=getattr(old,attr,None)
                if timer is not None:
                    widget.after_cancel(timer)
                    setattr(old,attr,None)
            widget.destroy()
            # Tk图像必须在主线程释放，避免后台绘图触发循环GC时跨线程析构。
            old._tkphoto = None
            plt.close(old.figure)
        if self.rotation_timer is not None:
            self.root.after_cancel(self.rotation_timer)
            self.rotation_timer=None
        self.rotation_pending=None
        self.latest_preview=fig
        self.interactive_canvas=FigureCanvasTkAgg(fig,master=self.canvas)
        self.canvas.delete('image')
        widget=self.interactive_canvas.get_tk_widget()
        widget.bind('<ButtonPress-3>',self.rotation_press,add='+')
        widget.bind('<Double-Button-3>',self.rotation_press)
        widget.bind('<Triple-Button-3>',self.rotation_press)
        widget.bind('<B3-Motion>',self.rotation_motion,add='+')
        widget.bind('<ButtonRelease-3>',self.rotation_release,add='+')
        self.drag_state=None
        self.drag_moved=False
        self.resize_preview()
        self.interactive_canvas.draw_idle()

    def rotation_press(self,event):
        if self.busy or self.latest_preview is None:
            return 'break'
        ax=getattr(self.latest_preview,'_ore_axis',None)
        if ax is None:
            self.status.set('请先点击“三维”，然后按住右键拖动旋转。')
            return 'break'
        self.drag_state=(event.x,event.y,float(ax.azim),float(ax.elev))
        self.drag_moved=False
        self.rotation_last_frame=0.
        self.interactive_canvas.get_tk_widget().configure(cursor='fleur')
        return 'break'

    def rotation_motion(self,event):
        if self.busy or self.drag_state is None:
            return 'break'
        x,y,azim,elev=self.drag_state
        if not self.drag_moved and (event.x-x)**2+(event.y-y)**2<=4:
            return 'break'
        self.drag_moved=True
        angle=(azim-(event.x-x)*.4+180)%360-180
        tilt=float(np.clip(elev-(event.y-y)*.3,5,80))
        self.rotation_pending=(angle,tilt)
        # 合并鼠标事件：只保留最新角度，每秒最多绘制25帧，不积压历史帧。
        if self.rotation_timer is None:
            delay=max(0, int(np.ceil((.04-(time.perf_counter()-self.rotation_last_frame))*1000)))
            if delay:
                self.rotation_timer=self.root.after(delay,self.render_rotation_frame)
            else:
                self.render_rotation_frame()
        return 'break'

    def render_rotation_frame(self):
        self.rotation_timer=None
        if self.drag_state is None or self.rotation_pending is None or self.closed:
            return
        angle,tilt=self.rotation_pending
        self.rotation_pending=None
        ax=self.latest_preview._ore_axis
        ax.view_init(elev=tilt,azim=angle)
        self.latest_preview._ore_drag_surface[0].set_visible(False)
        mesh,faces,normals,colors=self.latest_preview._ore_fast_surface
        mesh.set_visible(True)
        a,e=np.radians([angle,tilt])
        viewer=np.array([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)])
        visible=normals@viewer>1e-9
        mesh.set_verts(faces[visible])
        lighting,strength=self.latest_preview._ore_rotation_options
        mesh.set_facecolor(light_rgb(colors[visible],normals[visible],angle,tilt,strength) if lighting else colors[visible])
        # 旋转期间暂时隐藏原位置文字与指北针，松开后按新相机重新生成。
        for artist in list(self.latest_preview.texts)+list(self.latest_preview.artists):
            artist.set_visible(False)
        self.vars['azim'].set(f'{angle:.2f}')
        self.vars['elev'].set(f'{tilt:.2f}')
        self.interactive_canvas.draw_idle()
        self.rotation_last_frame=time.perf_counter()
        self.status.set('快速旋转预览（临时简化表面与颜色）；松开后恢复完整细节，高清导出使用完整模型。')

    def rotation_release(self,event):
        if self.drag_state is None:
            return 'break'
        moved=self.drag_moved or (event.x-self.drag_state[0])**2+(event.y-self.drag_state[1])**2>4
        if moved:
            self.rotation_motion(event)
        if self.rotation_timer is not None:
            self.root.after_cancel(self.rotation_timer)
            self.rotation_timer=None
        # 松开位置必须用于最终角度，即使最后一帧尚未到刷新时间。
        if self.rotation_pending is not None:
            angle,tilt=self.rotation_pending
            self.vars['azim'].set(f'{angle:.2f}')
            self.vars['elev'].set(f'{tilt:.2f}')
            self.latest_preview._ore_axis.view_init(azim=angle,elev=tilt)
            self.rotation_pending=None
        self.drag_state=None
        self.drag_moved=False
        self.interactive_canvas.get_tk_widget().configure(cursor='arrow')
        if moved:
            self.preview()
        return 'break'

    def open_output(self):
        from tkinter import messagebox
        p = Path(getattr(self, 'last_output', self.vars['out'].get()))
        if p.is_dir():
            os.startfile(str(p))
        else:
            messagebox.showinfo('提示', '请先选择输出目录。', parent=self.root)

    def close(self):
        self.closed=True
        if self.drill_page is not None:
            self.drill_page.close_canvas()
        if self.smoothing_timer is not None:
            self.root.after_cancel(self.smoothing_timer)
            self.smoothing_timer=None
        if self.rotation_timer is not None:
            self.root.after_cancel(self.rotation_timer)
            self.rotation_timer=None
        if self.interactive_canvas is not None:
            canvas=self.interactive_canvas
            widget=canvas.get_tk_widget()
            for attr in ('_idle_draw_id','_event_loop_id'):
                timer=getattr(canvas,attr,None)
                if timer is not None:
                    widget.after_cancel(timer)
                    setattr(canvas,attr,None)
            widget.destroy()
            canvas._tkphoto=None
            plt.close(self.interactive_canvas.figure)
        self.root.destroy()


def launch():
    import tkinter as tk
    root = tk.Tk()
    DrawingApp(root)
    root.mainloop()


if __name__ == '__main__':
    launch()
