"""Provide visualization helpers for PVRA predictions and annotations.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

import matplotlib.pyplot as plt
import os
import torch
import torch.nn as nn
import torch.optim.lr_scheduler as lr_scheduler
import torch.nn.functional as F
import numpy as np
import cv2


def dpt_2_cld( depth_frame, K,segMask = None,cam_scale=1):

    w = depth_frame.shape[1]
    h = depth_frame.shape[0]
    
    xmap = np.array([[j for i in range(w)] for j in range(h)])
    ymap = np.array([[i for i in range(w)] for j in range(h)])
    
    dpt = np.array(depth_frame, dtype=np.float32)
    dpt = dpt/1000
    
    if len(dpt.shape) > 2:
            dpt = dpt[:, :, 0]
    msk_dp = dpt > -1
    choose = msk_dp.flatten().nonzero()[0].astype(np.uint32)

    if len(choose) < 1:
        return None, None
        
    dpt_mskd = dpt.flatten()[choose][:, np.newaxis].astype(np.float32)
    xmap_mskd = xmap.flatten()[choose][:, np.newaxis].astype(np.float32)
    ymap_mskd = ymap.flatten()[choose][:, np.newaxis].astype(np.float32)
    cam_cx, cam_cy = K[0][2], K[1][2]
    cam_fx, cam_fy = K[0][0], K[1][1]
    
    if segMask is not None:
             
        focus_points = np.argwhere(segMask != 0)
        focus = segMask != 0
        
        # projecting only the focus
        pt2 = dpt_mskd[focus.flatten()] / cam_scale
        pt0b= (ymap_mskd[focus.flatten()] - cam_cx) * pt2 / cam_fx
        pt1b= (xmap_mskd[focus.flatten()] - cam_cy) * pt2 / cam_fy
        focus_points = np.concatenate((pt0b, pt1b, pt2),axis=1)
               
        return focus_points , choose
    
    else :

        # projecting the cloud as a whole    
        pt2 = dpt_mskd / cam_scale
        pt0 = (ymap_mskd - cam_cx) * pt2 / cam_fx
        pt1 = (xmap_mskd - cam_cy) * pt2 / cam_fy
        cld = np.concatenate((pt0, pt1, pt2),axis=1)
        
        return cld , choose
    
def dpt_2_cld_(dpt, cam_scale, K):
        
        w = dpt.shape[1]
        h = dpt.shape[0]
    
        xmap = np.array([[j for i in range(w)] for j in range(h)])
        ymap = np.array([[i for i in range(w)] for j in range(h)])

        if len(dpt.shape) > 2:
            dpt = dpt[:, :, 0]
        msk_dp = dpt > 1e-6
        choose = msk_dp.flatten().nonzero()[0].astype(np.uint32)
        if len(choose) < 1:
            return None, None

        dpt_mskd = dpt.flatten()[choose][:, np.newaxis].astype(np.float32)
        xmap_mskd = xmap.flatten()[choose][:, np.newaxis].astype(np.float32)
        ymap_mskd = ymap.flatten()[choose][:, np.newaxis].astype(np.float32)

        pt2 = dpt_mskd / cam_scale
        cam_cx, cam_cy = K[0][2], K[1][2]
        cam_fx, cam_fy = K[0][0], K[1][1]
        pt0 = (ymap_mskd - cam_cx) * pt2 / cam_fx
        pt1 = (xmap_mskd - cam_cy) * pt2 / cam_fy
        cld = np.concatenate((pt0, pt1, pt2), axis=1)
        
        return cld, choose   

def project_p3d(p3d, cam_scale, K):

    # Handle when only one 3d point is projected
    if p3d.shape == (3,):
         p2d = np.dot(p3d, K.T) 
         p2d = p2d[:2] / p2d[2]
         p2d = np.around(p2d).astype(np.int32)


    else:
        if p3d.shape[1]<4:
            p3d = p3d * cam_scale
            p2d = np.dot(p3d, K.T)
            p2d_3 = p2d[:, 2]
            p2d_3[np.where(p2d_3 < 1e-8)] = 1.0
            p2d[:, 2] = p2d_3
            p2d = np.around((p2d[:, :2] / p2d[:, 2:])).astype(np.int32)
            
            return p2d
        
        else:
            p3d = p3d * cam_scale
            #print(p3d.shape)
            print('xyz_rgb points projected to 2D')
            p2d = np.dot(p3d[: , 0:3], K.T)
            p2d_3 = p2d[:, 2]
            filter = np.where(p2d_3 < 1e-8)

            if filter[0].shape[0]>0:
                p2d_rgbs = p3d[filter, 3:6]
                p2d_3[filter] = 1.0
            else:
                p2d_rgbs = p3d[:, 3:6]
        
        p2d[:, 2] = p2d_3
        p2d = np.around((p2d[:, :2] / p2d[:, 2:])).astype(np.int32)
        
        return p2d
    
    return p2d  

def draw_p2ds( img, p2ds, color, rad):
        h, w = img.shape[0], img.shape[1]

        # Draw a single point
        if p2ds.shape == (2,): 
            pt_2d = p2ds.copy()
            pt_2d[0] = np.clip(pt_2d[0], 0, w)
            pt_2d[1] = np.clip(pt_2d[1], 0, h)

            img = cv2.circle(cv2.UMat(img), (pt_2d[0], pt_2d[1]), rad, color, -1 )

        #Draw multiple points
        else:
            for pt_2d in p2ds:
                pt_2d[0] = np.clip(pt_2d[0], 0, w)
                pt_2d[1] = np.clip(pt_2d[1], 0, h)

                #Draw points with rgb
                if p2ds.shape[1]>2:
                    img = cv2.circle(
                        cv2.UMat(img), (pt_2d[0], pt_2d[1]), rad, (int(pt_2d[2]), int(pt_2d[3]), int(pt_2d[4])) , -1
                    )   
                else:
                    img = cv2.circle(cv2.UMat(img), (pt_2d[0], pt_2d[1]), rad, color, -1 )

        return img.get()

def draw_bounding_box(img, corner, gt=False):
    
    if gt:
        color = (255, 0, 0)
    else:
        color = (0, 255, 0)

    img = cv2.line(img, tuple(corner[0]), tuple(corner[1]), color, 2)
    img = cv2.line(img, tuple(corner[0]), tuple(corner[2]), color,2)
    img = cv2.line(img, tuple(corner[2]), tuple(corner[3]), color, 2)
    img = cv2.line(img, tuple(corner[3]), tuple(corner[1]), color, 2)
    img = cv2.line(img, tuple(corner[4]), tuple(corner[5]), color, 2)
    img = cv2.line(img, tuple(corner[5]), tuple(corner[7]), color, 2)
    img = cv2.line(img, tuple(corner[6]), tuple(corner[2]), color, 2)
    img = cv2.line(img, tuple(corner[3]), tuple(corner[7]), color, 2)
    img = cv2.line(img, tuple(corner[6]), tuple(corner[2]), color, 2)
    img = cv2.line(img, tuple(corner[4]), tuple(corner[0]), color, 2)
    img = cv2.line(img, tuple(corner[4]), tuple(corner[6]), color, 2)
    img = cv2.line(img, tuple(corner[6]), tuple(corner[7]), color, 2)
    img = cv2.line(img, tuple(corner[1]), tuple(corner[5]), color, 2)
   

    return img

def get_transformation_matrix(Rotation, translation):
    
    """
    Calculate Homogeneous Transformation matrix by reading an array imported from json format 
    
    Inputs :
        - Rotation : 1x9 Rotation vector
        - translation : 1x3 translation vector   
    
    Output : 4x4 Homegeneous Transformation matrix
        
    """

    R = np.array(np.array(Rotation).reshape(3,3))
    t = np.array(np.array(translation).reshape(3,1)*0.001)
    transformation_matrix =  np.hstack((R,t))
    transformation_matrix = np.vstack((transformation_matrix, [0,0,0,1]))

    return transformation_matrix


def transform_to_(p3d ,H):
     """
     Transforms a set of points into a coordinate frame when T is give
     Inputs :
            - p3d : 3D points nx3 numpy array
            - T : 4x4 Homogeneous Transformation matrix numpy array
     Output :
            Transformed 3D points nx3
     """
     return np.matmul(p3d, H[:3,:3].T) + H[:3,3]


def draw_p2ds_(ax, p2ds, color, size, legend_title=None):
    """
    Draw 2D points on an existing Matplotlib axis.

    :param ax: Matplotlib axis object where points will be drawn.
    :param p2ds: Array of 2D points (Nx2 or 2).
    :param color: Color for the points (string or RGB tuple).
    :param size: Size of the scatter points.
    :param legend_title: Title for the legend (optional).
    """
    # Draw single point
    if p2ds.shape == (2,): 
        ax.scatter(p2ds[0], p2ds[1], c=[color], s=size, label=legend_title)
    else:
        ax.scatter(p2ds[:, 0], p2ds[:, 1], c=[color], s=size, label=legend_title)

    if legend_title:
        ax.legend(title=legend_title)

def draw_bounding_box_(ax, corners, line_color='blue', line_style='-', line_thickness=2, legend_label=None):
    """
    Draw a bounding box on an existing Matplotlib axis, following the exact line order specified.

    :param ax: Matplotlib axis object where the bounding box will be drawn.
    :param corners: List or array of corner points (Nx2). Must have 8 corners (3D bounding box).
    :param line_color: Color of the bounding box lines.
    :param line_style: Style of the bounding box lines (e.g., '-', '--').
    :param line_thickness: Thickness of the bounding box lines.
    :param legend_label: Label for the legend (optional).
    """
    lines = [
        (0, 1), (0, 2), (2, 3), (3, 1),  # Bottom face
        (4, 5), (5, 7), (6, 2), (3, 7),  # Top face connections
        (6, 2), (4, 0), (4, 6), (6, 7), (1, 5)  # Vertical connections
    ]

    for idx, (start, end) in enumerate(lines):
        x_start, y_start = corners[start]
        x_end, y_end = corners[end]
        ax.plot(
            [x_start, x_end], [y_start, y_end],
            color=line_color, linestyle=line_style, linewidth=line_thickness,
            label=legend_label if idx == 0 else None  # Add legend only once
        )

    if legend_label:
        ax.legend()