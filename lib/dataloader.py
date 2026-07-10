"""PVRA staged assembly dataloader with selectable preprocessed point-sampling variants.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import annotations

import sys
import open3d as o3d
import torch
import pickle as pkl
import torch.nn as nn
import argparse
from PIL import Image
import os
import numpy as np
#from lib.utils.basic_utils import Basic_Utils
#from common import Config
#config = Config(dataset_name='Adapt')
#bs_utils = Basic_Utils(config)
import json
import copy
from typing import List, Dict, Any, Tuple
#from lib.viz_utils import get_transformation_matrix

scene_id_leading_zeros = 0
img_id_leading_zeros = 0
rgb_format = '.png'
dpt_format = '.png'
msk_format = '.png'
seg_format = '.npy'
cam_scale = 1
read_segmaps_from_masks = False
if torch.cuda.is_available():
    torch.cuda.get_device_name(0)

"""
This dataloader loads staged PVRA samples for training and evaluation.
"""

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


class _BaseDataset:

    def __init__(self, dataset, stage, viz = False):
            
            self.viz = viz
            self.stage = int(stage.split('_')[1])
            self.target_obj_id = self.stage + 1
            self.base_obj_id = self.stage

            self.rt_dir = dataset
            self.base_dir= dataset+'/'+stage
            self.asmb_base_dir = dataset + '/stage_'+ str(int(stage.split('_')[1])+1)
            self.rgb_dir = dataset+'/'+stage+'/rgb'
            self.dpt_dir = dataset+'/'+stage+'/depth'
            self.seg_dir = dataset+'/'+stage+'/seg_maps'
            self.kps_path = dataset+'/keypoints'
            self.mesh_path = dataset +'/model_meshes/'
            self.pcld_path = dataset +'/model_pointcloud/'


            self.n_keypoints = 8
            self.n_objects = 5
            self.n_sample_points = 8192 + 4096

            self.mesh_dict = { }
            self.corners_dict = { }
            self.kps_dict = { }
            self.rgb = None
            self.pose_dict = None
            self.models_info = None
            self.dpt_cam_T = None
            

            self.corners_file = os.path.join(self.kps_path,'corners.pkl')
            
            if self.n_keypoints == 8:
                kp_type = 'farthest_8'
            else:
                kp_type = 'farthest_{}'.format(self.n_keypoints) 

            # Generate keypoints, corners and pcd files if not already calculated
            if os.path.exists(self.kps_path):
                 print('found existig kps, corners and pcds')
                 
            else:
                 print('Missing: kps, corners, pcd files and their directories!')

            # Generate cld_rgb_nrms if not already calculated
            if os.path.exists(os.path.join(self.base_dir, 'cld_rgb_nrms')):
                 print('found existig cld_rgb_nrms')
            else:
                 print('Missing cld_rgb_nrms')

            
    def get_item(self, im_id):
        
        try:
            self.get_cam_info(im_id)

            idx = str(im_id)
            #3. Read scene camera ground truth
            with open(os.path.join(self.base_dir,'scene_camera.json'),"r") as k:
                for i,j in enumerate(k):
                    im_dict = json.loads(j)
                    if i == int(im_id):
                        this_cam = im_dict

            #4. Read scene ground truth wrt camera frame
            with open(os.path.join(self.base_dir,'scene_gt.json'),"r") as l:
                for i,j in enumerate(l):
                    scene_dict = json.loads(j)
                    if i == int(im_id):
                        this_scene = scene_dict[idx]               
            
            #5 Pose relative to base object           
            with open(os.path.join(self.rt_dir,'gt_assembly_poses.json'),"r") as ap:
                self.pose_dict = json.load(ap)
                
            with open(os.path.join(self.rt_dir,'models_info.json'),"r") as m:
                self.models_info = json.load(m)
                
            with open(os.path.join(self.base_dir,'scene_w_gt.json'),"r") as n:
                for i,j in enumerate(n):
                    scene_dict = json.loads(j)
                    if i == int(im_id):
                        this_scene_w = scene_dict

            with Image.open(os.path.join(self.rgb_dir,str(im_id)+ rgb_format)) as ri:
                    rgb = np.array(ri)[:, :, :3]
                    rgb = np.transpose(rgb, (2, 0, 1))

            # load PRE-SAMPLED clf_rgb_nrms and their labels and indexes (see data_preprocessing notebook)
            with open(os.path.join(self.base_dir, 'cld_rgb_nrms/{}.pkl'.format(im_id)),'rb') as f:
                    cld_rgb_nrms = pkl.load(f)

            label_data = np.load(os.path.join(self.base_dir, 'labels/{}.npy'.format(im_id)), allow_pickle=True)

            labels = label_data[0]
            choose = label_data[1]

            # Map object IDs to role labels: background=0, target=1, base=2.
            labels_ = np.zeros_like(labels)
            #target_idx_mask = np.where(labels == self.target_obj_id)
            #base_idx_mask = np.where(labels == self.base_obj_id)
            labels_[labels == self.target_obj_id] = 1
            labels_[labels == self.base_obj_id]   = 2


            cld_rgb_nrms = np.asarray(cld_rgb_nrms)

            cld = cld_rgb_nrms[:,0:3]


            RTs , kp3ds, kp_targ_ofst, asmb_kp_targ_ofst, cls_ids, corners2d,  assembled_pcd, as_corners2d, as_kp3ds = self.get_obj_gts_and_kps(im_id,labels, cld)


            if self.viz == True:
                return  torch.from_numpy(rgb.astype(np.float32)), \
                        torch.from_numpy(cld.astype(np.float32)), \
                        torch.from_numpy(cld_rgb_nrms), \
                        torch.LongTensor(choose.astype(np.int32)), \
                        torch.from_numpy(kp_targ_ofst.astype(np.float32)), \
                        torch.LongTensor(cls_ids.astype(np.int32)), \
                        torch.from_numpy(RTs.astype(np.float32)), \
                        torch.LongTensor(labels_.astype(np.int32)), \
                        torch.from_numpy(kp3ds.astype(np.float32)),\
                        torch.from_numpy(as_kp3ds.astype(np.float32)),\
                        torch.from_numpy(corners2d.astype(np.float32)),\
                        torch.from_numpy(as_corners2d.astype(np.float32)),\
                        torch.from_numpy(asmb_kp_targ_ofst.astype(np.float32)),\
                        torch.from_numpy(assembled_pcd.astype(np.float32))

            # use only the required data without wasting memory
            return torch.LongTensor(labels_.astype(np.int32)),\
                   torch.from_numpy(cld_rgb_nrms.astype(np.float32)),\
                   torch.LongTensor(choose.astype(np.int32)),\
                   torch.from_numpy(rgb.astype(np.float32)),\
                   torch.from_numpy(asmb_kp_targ_ofst.astype(np.float32)), \
                   torch.from_numpy(kp_targ_ofst.astype(np.float32)), \
                   torch.from_numpy(RTs.astype(np.float32)), \
                   torch.tensor([self.base_obj_id])
        
            
        except Exception as inst:
                    print(f"Error loading item {im_id}: {inst}")
                    #exc_type, exc_obj, exc_tb = sys.exc_info()
                    #print('exception: '+str(inst)+' in '+ str(exc_tb.tb_lineno))
                    raise           



    def get_obj_gts_and_kps(self, im_id: str, 
                                  labels: np.ndarray,
                                  cld: np.ndarray #dpt_cam_T: np.ndarray
    ) -> Tuple[Any, Any]:

        r"""
        For each given assembly scene ;
            - calculates Groundtruth RTs(cam_frame), 
            - loads 3D keypoints of each object & transforms to cam_frame
            - infers the object_ids, their R & t in cam_frame
            - calculate keypoint offsets
            - calculate center offsets & centers
            - return cls_ids
            - claculate bbx corners for all objects in the image

        Args:
            this_scene (List[Dict[str, Any]]): 
                this_scene is loaded from scene_gt.json
                The scene data, where each element is a dictionary containing:
                - 'obj_id': str, the object ID.
                - 'cam_R_m2c': list of float, the 3×3 rotation in row-major order.
                - 'cam_t_m2c': list of float, the 3D translation.
            labels (np.ndarray): 
                The label array, shape = (N,). Each entry associates a point 
                with an object ID.
            cld (np.ndarray):
                The point cloud data array of shape (N, 3), containing XYZ 
                coordinates for each point.
            dpt_cam_T (np.ndarray):
                The camera transformation matrix of shape (4, 4), used to 
                transform points from one frame to another.

        Returns:
            Tuple[Any, Any]: 
                A tuple `(RTs , ctr3ds, ctr_targ_ofst, kp3ds, kp_targ_ofst, cls_ids, corners2d)` where:
                - RTs 
                - ctr3ds
                - ctr_targ_ofst
                - kp3ds
                - kp_targ_ofst
                - cls_ids
                - corners2d

        """


        try:           
            RTs = np.zeros((self.n_objects, 3, 4))
            kp3ds = np.zeros((self.n_objects, self.n_keypoints, 3))
            ctr3ds = np.zeros((self.n_objects, 3))
            corners2d = np.zeros((self.n_objects,8,3))
            cls_ids = np.zeros((self.n_objects, 1))
            kp_targ_ofst = np.zeros((self.n_sample_points, self.n_keypoints, 3))
            asmb_kp_targ_ofst = np.zeros((self.n_sample_points, self.n_keypoints, 3))
            #ctr_targ_ofst = np.zeros((self.n_sample_points, 3))
            

            # read corners file
            with open(self.corners_file, 'rb') as cf:
                all_corners = pkl.load(cf) 

            idx = str(im_id)
    
            # read scene ground truth wrt camera frame for this scene
            with open(os.path.join(self.base_dir,'scene_gt.json'),"r") as l:
                for i,j in enumerate(l):
                    scene_dict = json.loads(j)
                    if i == int(im_id):
                        this_scene = scene_dict[idx]

         
            # read scene ground truth of assembled object wrt camera frame
            with open(os.path.join(self.asmb_base_dir,'scene_gt.json'),"r") as l:
                for i,j in enumerate(l):
                    scene_dict = json.loads(j)
                    if i == int(im_id):
                        this_asmb_scene = scene_dict[idx]

            # from this_asmb_scene get (r,t) and derive asmb_kp3d in depth opt frame
            target_msk_idx = np.where(labels == self.target_obj_id)[0]
  
            instance_ = next(i for i in this_asmb_scene if i["obj_id"] == str(self.target_obj_id-1))
            r_ = np.asarray(instance_["cam_R_m2c"]).reshape(3,3)
            t_ = np.asarray(instance_["cam_t_m2c"]).reshape(3,1)*0.001

            with open(os.path.join(self.kps_path,str(self.target_obj_id)+"_fps_{}.pkl".format(self.n_keypoints)), 'rb') as f:
                            kps_ = pkl.load(f)
                            kps_ = kps_.astype(np.float32)
                            as_kp3ds = np.dot(kps_.copy(), r_.T) + t_[:, 0]
                            as_kp3ds = transform_to_(as_kp3ds, self.dpt_cam_T)

            #assembled_pcd = cld[labels==self.target_obj_id]
            assembled_pcd = o3d.io.read_point_cloud(os.path.join(self.pcld_path,"obj_"+str(self.target_obj_id).zfill(6)+'.ply'))
            assembled_pcd = assembled_pcd.farthest_point_down_sample(500)
            assembled_pcd = np.dot(assembled_pcd.points, r_.T) + t_[:, 0]
            assembled_pcd = transform_to_(assembled_pcd, self.dpt_cam_T)

            as_corners = np.asarray(all_corners[self.target_obj_id-1])
            as_corners = np.dot(as_corners.copy(), r_.T) + t_[:, 0]
            as_corners = transform_to_(as_corners, self.dpt_cam_T)
        

            for instance in this_scene:
                    
                   
                    # TODO fix this obj_id when generating gt_scene.json. it should start with 1 not 0
                    cls_id = int(instance["obj_id"]) + 1    # sometimes these index strings change to object_id
                    
                     #### 1. RTs : In gazebo generated data the RT below is obj in camera_frame. 
                     # and it must be transformed to optical frame (dpt_opt_frame). 
                     # But other datasets in BOP format gives the reading from .json file directly in optical frame 

                    r = np.asarray(instance["cam_R_m2c"]).reshape(3,3)
                    t = np.asarray(instance["cam_t_m2c"]).reshape(3,1)*0.001 # for BOP t is a 3x1 translation vector (in mm)
                    RT = np.concatenate((r, t), axis=1)
                    RTs[cls_id-1] = RT

                    msk_idx = np.where(labels == cls_id)[0]
                
                    #### 4. kp3ds
                    if self.n_keypoints == 8:
                        kp_type = 'farthest_8'
                    else:
                        kp_type = 'farthest_{}'.format(self.n_keypoints) 
                    
                    with open(os.path.join(self.kps_path,str(cls_id)+"_fps_{}.pkl".format(self.n_keypoints)), 'rb') as f:
                        kps = pkl.load(f)
                        kps = kps.astype(np.float32)
                        kps = np.dot(kps.copy(), r.T) + t[:, 0]
                        kps = transform_to_(kps, self.dpt_cam_T)# Transform fromn camera frame to depth optical frame
                        kp3ds[cls_id-1] = kps

                    #### 5. kp3d offsets
                    target = []
                        
                    for kp in kps:
                        target.append(np.add(kp, -1.0*cld))                       
                    target_offset = np.array(target).transpose(1, 0, 2)  # [npts, nkps, c]
                    if not msk_idx.size==0:
                        kp_targ_ofst[msk_idx, :, :] = target_offset[msk_idx, :, :]

                    #### 6. asmb_kp3d offsets
                    as_target = []
                    for as_kp in as_kp3ds:
                        as_target.append(np.add(as_kp, -1.0*cld))                       
                    as_target_offset = np.array(as_target).transpose(1, 0, 2)  # [npts, nkps, c]
                    if not msk_idx.size==0:
                        asmb_kp_targ_ofst[msk_idx, :, :] = as_target_offset[msk_idx, :, :]

                    #### 6. cls_id list
                    cls_ids[cls_id-1, :] = np.array([cls_id])

                    ### 7. corners2d
                    #TODO Transform fromn camera frame to depth optical frame
            
                    corners = all_corners[cls_id-1]
                    corners = np.dot(corners.copy(), r.T) + t[:, 0]
                    corners = transform_to_(corners, self.dpt_cam_T)
                    corners2d[cls_id-1] = corners
                    

            return RTs , kp3ds, kp_targ_ofst, asmb_kp_targ_ofst, cls_ids, corners2d,  assembled_pcd, as_corners, as_kp3ds
        
        except Exception as inst:
                    exc_type, exc_obj, exc_tb = sys.exc_info()
                    print('exception: '+str(inst)+' in '+ str(exc_tb.tb_lineno))
                    return None           
    


    def get_cam_info(self,idx):
                
                try:
                    scene_cam_path = os.path.join(self.base_dir,'scene_camera.json')
                    if os.path.exists(scene_cam_path): 
                        with open(scene_cam_path,"r") as k:
                            for i,j in enumerate(k):
                                im_dict = json.loads(j)
                                if i == int(idx):
                                    this_cam = im_dict


                            cam_K = this_cam[str(idx)]['cam_K']
                            dpt_cam_K = this_cam[str(idx)]['dpt_cam_K']
                            K = np.array(cam_K).reshape(3,3)
                            dpt_K = np.array(dpt_cam_K).reshape(3,3)
                            cam_scale =  this_cam[str(idx)]['depth_scale']

                            # 4x4 transformation matrix dpt_optical_frame wrt world_frame
                            dpt_opt_world_T = get_transformation_matrix(this_cam[str(idx)]["dptopt_cam_R_w2c"],
                                                                        this_cam[str(idx)]["dptopt_cam_t_w2c"] )

                            # 4x4 transformation matrix cam_frame wrt world_frame
                            cam_world_T = get_transformation_matrix(this_cam[str(idx)]["cam_R_w2c"],
                                                                        this_cam[str(idx)]["cam_t_w2c"] )
                            
                            # 4x4 transformation matrix of dpt_opt_frame wrt cam_frame
                            dpt_cam_T = np.dot(np.linalg.inv(dpt_opt_world_T), cam_world_T )
                            
                            self.dpt_cam_T = dpt_cam_T


                    else:
                        print("missing scene_camera.json :")
                        
                
                except Exception as inst:
                        exc_type, exc_obj, exc_tb = sys.exc_info()
                        print('exception: '+str(inst)+' in '+ str(exc_tb.tb_lineno))
                        return None  

                return K,dpt_K, cam_scale, dpt_opt_world_T, cam_world_T, dpt_cam_T
       
    
    def __len__(self):
        return len(os.listdir(self.rgb_dir))
    def __getitem__(self, idx):
        data = self.get_item(idx)
        return data 


# Selectable-variant public dataloader.
def _install_numpy_pickle_aliases() -> None:
    """Allow NumPy 2.x pickles to load in older NumPy environments."""
    sys.modules.setdefault("numpy._core", np.core)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
    sys.modules.setdefault("numpy._core.numeric", np.core.numeric)


class Dataset(_BaseDataset):
    """Load PVRA samples from the default or a named sampled tensor variant.

    The returned training tuple is intentionally identical to the base PVRA dataloader:

    labels, cld_rgb_nrm, choose, rgb, asmb_kp_targ_ofst, kp_targ_ofst, RTs,
    base_obj_id

    `sample_variant=None` or `"default"` loads the historical
    `cld_rgb_nrms/` and `labels/` directories. Other variants load
    `cld_rgb_nrms_<variant>/` and `labels_<variant>/`.
    """

    def __init__(
        self,
        dataset,
        stage,
        viz=False,
        sample_variant: str | None = "mixture",
        xyz_scale: float = 0.001,
    ):
        super().__init__(dataset, stage, viz=viz)
        self.sample_variant = "default" if sample_variant in (None, "", "default") else str(sample_variant)
        self.xyz_scale = float(xyz_scale)
        suffix = "" if self.sample_variant == "default" else f"_{self.sample_variant}"
        self.cld_rgb_nrms_dir = os.path.join(self.base_dir, f"cld_rgb_nrms{suffix}")
        self.labels_dir = os.path.join(self.base_dir, f"labels{suffix}")

        if not os.path.isdir(self.cld_rgb_nrms_dir):
            raise FileNotFoundError(f"Missing sampled point directory: {self.cld_rgb_nrms_dir}")
        if not os.path.isdir(self.labels_dir):
            raise FileNotFoundError(f"Missing sampled label directory: {self.labels_dir}")

    def _load_precomputed_sample(self, im_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _install_numpy_pickle_aliases()
        with open(os.path.join(self.cld_rgb_nrms_dir, f"{im_id}.pkl"), "rb") as f:
            cld_rgb_nrms = np.asarray(pkl.load(f), dtype=np.float32).copy()
        cld_rgb_nrms[:, :3] *= self.xyz_scale
        label_data = np.load(os.path.join(self.labels_dir, f"{im_id}.npy"), allow_pickle=True)
        labels = np.asarray(label_data[0], dtype=np.int32)
        choose = np.asarray(label_data[1], dtype=np.uint32)
        return cld_rgb_nrms, labels, choose

    def load_sample_labels(self, im_id: int) -> np.ndarray:
        label_data = np.load(os.path.join(self.labels_dir, f"{im_id}.npy"), allow_pickle=True)
        return np.asarray(label_data[0], dtype=np.int32)

    def _compact_role_labels(self, labels: np.ndarray) -> np.ndarray:
        compact = np.zeros_like(labels, dtype=np.int32)
        compact[labels == self.target_obj_id] = 1
        compact[labels == self.base_obj_id] = 2
        return compact

    def get_item(self, im_id):
        try:
            self.get_cam_info(im_id)
            idx = str(im_id)

            with Image.open(os.path.join(self.rgb_dir, str(im_id) + rgb_format)) as ri:
                rgb = np.asarray(ri)[:, :, :3]
                rgb = np.transpose(rgb, (2, 0, 1))

            cld_rgb_nrms, labels, choose = self._load_precomputed_sample(im_id)
            labels_compact = self._compact_role_labels(labels)
            cld = cld_rgb_nrms[:, 0:3]

            (
                RTs,
                kp3ds,
                kp_targ_ofst,
                asmb_kp_targ_ofst,
                cls_ids,
                corners2d,
                assembled_pcd,
                as_corners2d,
                as_kp3ds,
            ) = self.get_obj_gts_and_kps(im_id, labels, cld)

            if self.viz:
                return (
                    torch.from_numpy(rgb.astype(np.float32)),
                    torch.from_numpy(cld.astype(np.float32)),
                    torch.from_numpy(cld_rgb_nrms.astype(np.float32)),
                    torch.LongTensor(choose.astype(np.int32)),
                    torch.from_numpy(kp_targ_ofst.astype(np.float32)),
                    torch.LongTensor(cls_ids.astype(np.int32)),
                    torch.from_numpy(RTs.astype(np.float32)),
                    torch.LongTensor(labels_compact.astype(np.int32)),
                    torch.from_numpy(kp3ds.astype(np.float32)),
                    torch.from_numpy(as_kp3ds.astype(np.float32)),
                    torch.from_numpy(corners2d.astype(np.float32)),
                    torch.from_numpy(as_corners2d.astype(np.float32)),
                    torch.from_numpy(asmb_kp_targ_ofst.astype(np.float32)),
                    torch.from_numpy(assembled_pcd.astype(np.float32)),
                )

            return (
                torch.LongTensor(labels_compact.astype(np.int32)),
                torch.from_numpy(cld_rgb_nrms.astype(np.float32)),
                torch.LongTensor(choose.astype(np.int32)),
                torch.from_numpy(rgb.astype(np.float32)),
                torch.from_numpy(asmb_kp_targ_ofst.astype(np.float32)),
                torch.from_numpy(kp_targ_ofst.astype(np.float32)),
                torch.from_numpy(RTs.astype(np.float32)),
                torch.tensor([self.base_obj_id]),
            )
        except Exception as exc:
            print(f"Error loading item {im_id} from variant {self.sample_variant}: {exc}")
            raise

    def __len__(self):
        return len([name for name in os.listdir(self.rgb_dir) if name.endswith(rgb_format)])
