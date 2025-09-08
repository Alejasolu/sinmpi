#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import numpy as np
import torch
from PIL import Image
from nuscenes.nuscenes import NuScenes

from model.MPF import MultiPlaneField
from mpi.homography_sampler import HomographySample
from mpi import mpi_rendering

def src_hw_from_pkl(exp_dir: str):
    import torch, os
    pkl = os.path.join(exp_dir, "extrapolate_RGBDs.pkl")
    img, _ = torch.load(pkl, map_location="cpu")   # img: [1,3,Hsrc,Wsrc]
    return img.shape[-2], img.shape[-1]            # (Hsrc, Wsrc)

def center_for_times(times: int, H: int, W: int):
    if times <= 1:  return (0, 0)
    if times == 2:  return (H // 2, W // 2)
    if times == 3:  return (H, W)
    return ((times - 1) * (H // 2), (times - 1) * (W // 2))


CAMS = ["CAM_FRONT_LEFT","CAM_FRONT","CAM_FRONT_RIGHT",
        "CAM_BACK_RIGHT","CAM_BACK","CAM_BACK_LEFT"]

# ---- cache to evitar recarga MPF/PKL ----
_SINMPI = {
    "exp_dir": None,
    "device": None,
    "mpf": None,
    "Ksrc_inv": None,           # [1,3,3]
    "center_top_left": (0, 0),  # se ajusta según extrapolate_times
    "src_hw": None,             # (Hsrc, Wsrc)
}

def quat_to_R(q):  # [w,x,y,z] -> 3x3
    w,x,y,z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1-2*(x*x+z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1-2*(x*x+y*y)]
    ], dtype=np.float32)

def Rt_to_4x4(R, t):
    T = np.eye(4, dtype=np.float32)
    T[:3,:3] = R
    T[:3, 3] = np.array(t, dtype=np.float32)
    return T

def _load_experiment(exp_dir: str,
                     device: torch.device = None,
                     center_top_left=(0,0)):

    """Carga extrapolate_RGBDs.pkl y MPF_latest.pt una vez; deja en caché."""
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if (_SINMPI["exp_dir"] == exp_dir and
        _SINMPI["device"] == device and
        _SINMPI["mpf"] is not None):
        # se puede actualizar solo el center_top_left si cambia
        _SINMPI["center_top_left"] = center_top_left
        return

    rgbd_pkl = os.path.join(exp_dir, "extrapolate_RGBDs.pkl")
    mpf_pt   = os.path.join(exp_dir, "MPF_latest.pt")
    if not os.path.isfile(rgbd_pkl):
        raise FileNotFoundError(rgbd_pkl)
    if not os.path.isfile(mpf_pt):
        raise FileNotFoundError(mpf_pt)

    img, depth = torch.load(rgbd_pkl, map_location="cpu")  # img: [1,3,H,W]
    if depth.ndim == 2:
        depth = depth.unsqueeze(0).unsqueeze(0)
    elif depth.ndim == 3:
        depth = depth.unsqueeze(1)
    depth = (depth - depth.min())/(depth.max()-depth.min() + 1e-8)

    _, _, Hsrc, Wsrc = img.shape
    # Intrínseca normalizada de SinMPI escalada por W/H (consistente con train_mpi.py)
    Ksrc = torch.tensor([[0.58*Wsrc, 0,         0.5*Wsrc],
                         [0,         0.58*Hsrc, 0.5*Hsrc],
                         [0,         0,         1    ]], dtype=torch.float32)
    Ksrc_inv = torch.inverse(Ksrc).unsqueeze(0)  # [1,3,3]

    mpf = MultiPlaneField(
        num_planes=64,
        image_size=(Hsrc, Wsrc),
        assign_origin_planes=(img.to(device), depth.to(device)),
        depth_range=[depth.min().item()+1e-6, depth.max().item()]
    ).to(device).eval()

    sd = torch.load(mpf_pt, map_location=device)
    state = sd.get("state_dict", sd)
    mpf.load_state_dict(state, strict=True)

    _SINMPI.update(dict(
        exp_dir=exp_dir, device=device, mpf=mpf,
        Ksrc_inv=Ksrc_inv.to(device),
        center_top_left=center_top_left,
        src_hw=(Hsrc, Wsrc),
    ))

@torch.no_grad()
def render_with_sinmpi(K_tgt: np.ndarray, size_wh: tuple, G_t_from_s: np.ndarray,
                       exp_dir: str, center_top_left=(0,0),
                       device: torch.device = None) -> Image.Image:
    """
    Renderiza vista nueva usando K_tgt (3x3), size_wh=(W_tgt,H_tgt), y pose G_{t<-s}.
    Se renderiza en la malla fuente (H_src, W_src) y luego se reescala a (W_tgt,H_tgt).
    """
    _load_experiment(exp_dir, device=device, center_top_left=center_top_left)

    mpf          = _SINMPI["mpf"]
    Ksrc_inv     = _SINMPI["Ksrc_inv"]
    device       = _SINMPI["device"]
    center_tl    = _SINMPI["center_top_left"]
    H_src, W_src = _SINMPI["src_hw"]

    # MPI
    mpi = mpf()                               # [1, S, 4, H_src, W_src]
    mpi_rgb   = mpi[:, :, 0:3]
    mpi_sigma = mpi[:, :, 3:4]
    disp_src  = mpf.planes_disp

    # Intrínseca destino + pose
    W_tgt, H_tgt = int(size_wh[0]), int(size_wh[1])
    Kt = np.asarray(K_tgt, dtype=np.float32)
    G  = torch.tensor(G_t_from_s, dtype=torch.float32, device=device).unsqueeze(0)  # [1,4,4]

    # Escala K_tgt al grid fuente
    sx = W_src / float(W_tgt)
    sy = H_src / float(H_tgt)
    Kt_scaled = Kt.copy()
    Kt_scaled[0,0] *= sx   # fx
    Kt_scaled[1,1] *= sy   # fy
    Kt_scaled[0,2] *= sx   # cx
    Kt_scaled[1,2] *= sy   # cy
    Kt_scaled = torch.tensor(Kt_scaled, dtype=torch.float32, device=device).unsqueeze(0)  # [1,3,3]

    # Homografía en grid fuente
    dev = _SINMPI["device"]
    hom = HomographySample(H_src, W_src, str(dev) if isinstance(dev, torch.device) else dev)

    # Render
    xyz_src = mpi_rendering.get_src_xyz_from_plane_disparity(hom.meshgrid, disp_src, Ksrc_inv)
    xyz_tgt = mpi_rendering.get_tgt_xyz_from_plane_disparity(xyz_src, G)
    out_src = mpi_rendering.render_tgt_rgb_depth(
        hom, mpi_rgb, mpi_sigma, disp_src, xyz_tgt, G, Ksrc_inv, Kt_scaled,
        only_render_in_fov=True, center_top_left=center_tl
    )  # [1,3,H_src,W_src]

    # Reescala al tamaño real del frame destino
    img_np = (out_src[0].clamp(0,1).permute(1,2,0).cpu().numpy() * 255).round().astype(np.uint8)

    img_np = img_np[..., ::-1]  # swap R<->B

    pil_img = Image.fromarray(img_np)
    if (W_src != W_tgt) or (H_src != H_tgt):
        pil_img = pil_img.resize((W_tgt, H_tgt), Image.BILINEAR)
    return pil_img

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_path", required=True, help="ckpts/<EXP> (carpeta con MPF_latest.pt + extrapolate_RGBDs.pkl)")
    ap.add_argument("--nusc_root", required=True)
    ap.add_argument("--token", required=True)
    ap.add_argument("--overlay", required=True)
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--extrapolate_times", type=int, default=1, choices=[1,2,3])
    ap.add_argument("--exp", default="Exp-CAM_FRONT-512",
                help="ckpts subfolder (or full path) containing MPF_latest.pt and extrapolate_RGBDs.pkl")
    ap.add_argument("--times", type=int, default=1,
                help="extrapolate_times used in outpaint/train_mpi (1/2/3/...)")
    args = ap.parse_args()

    nusc = NuScenes(version=args.version, dataroot=args.nusc_root, verbose=False)
    sample = nusc.get('sample', args.token)

    # Cámara fuente = CAM_FRONT (debe coincidir con la usada para entrenar)
    sd_src = nusc.get('sample_data', sample['data']['CAM_FRONT'])
    cs_src = nusc.get('calibrated_sensor', sd_src['calibrated_sensor_token'])
    R_src  = quat_to_R(cs_src['rotation']);  t_src  = cs_src['translation']
    ego_T_Cs = Rt_to_4x4(R_src, t_src)
    EXP_DIR = args.exp if args.exp.startswith("ckpts/") else os.path.join("ckpts", args.exp)

    Hsrc, Wsrc = src_hw_from_pkl(EXP_DIR)
    center_top_left = center_for_times(args.times, Hsrc, Wsrc)
    print(f"[SinMPI] EXP_DIR={EXP_DIR} | source HW=({Hsrc},{Wsrc}) | times={args.times} | center_top_left={center_top_left}")

    # Determina center_top_left según extrapolate_times
    # (0,0) para times=1; (H/2,W/2) para times=2; (H,W) para times=3
    _load_experiment(args.ckpt_path)  # para conocer H_src,W_src
    H_src, W_src = _SINMPI["src_hw"]
    if args.extrapolate_times == 1:
        center_tl = (0, 0)
    elif args.extrapolate_times == 2:
        center_tl = (H_src // 2, W_src // 2)
    else:  # 3
        center_tl = (H_src, W_src)

    for cam in CAMS:
        sd = nusc.get('sample_data', sample['data'][cam])
        cs = nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])

        R_t  = quat_to_R(cs['rotation']);  t_t  = cs['translation']
        ego_T_Ct = Rt_to_4x4(R_t, t_t)
        G_t_s = np.linalg.inv(ego_T_Ct) @ ego_T_Cs  # G_{t<-s}

        K = np.array(cs['camera_intrinsic'], dtype=np.float32)
        W, H = sd['width'], sd['height']  # tamaño real del frame destino

        img = render_with_sinmpi(
            K_tgt=K, size_wh=(W, H), G_t_from_s=G_t_s,
            exp_dir=EXP_DIR, center_top_left=center_top_left
        )

        rel = sd['filename']  # "samples/CAM_XXX/xxx.jpg"
        base, ext = os.path.splitext(rel)
        out_path = os.path.join(args.overlay, f"{base}_MPI.jpg")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        img.save(out_path, format="JPEG", quality=95)
        print("Saved", out_path)

if __name__ == "__main__":
    main()
