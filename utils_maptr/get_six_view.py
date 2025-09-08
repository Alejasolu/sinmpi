# utils_maptr/get_six_view.py
import os, argparse, numpy as np, cv2
import torch, torchvision
import torch.nn.functional as F

from model.MPF import MultiPlaneField
from mpi.homography_sampler import HomographySample
from mpi import mpi_rendering

# ----------------- config -----------------
NUM_PLANES = 64
NEAR_M, FAR_M = 1.0, 60.0           # clamp range for LiDAR stats
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
# -----------------------------------------


def build_intrinsics(w, h, device):
    K = torch.tensor([[0.58, 0.00, 0.50],
                      [0.00, 0.58, 0.50],
                      [0.00, 0.00, 1.00]], dtype=torch.float32, device=device)
    K[0, :] *= w
    K[1, :] *= h
    return K.unsqueeze(0)  # [1,3,3]


def six_poses_mild():
    # very small yaw-only motions
    degs = [-1.5, -0.75, 0.0, 0.75, 1.5, 2.25]
    poses = []
    for a in degs:
        y = np.deg2rad(a)
        R = np.array([[np.cos(y), 0, np.sin(y)],
                      [0,         1, 0        ],
                      [-np.sin(y), 0, np.cos(y)]], np.float32)
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R
        poses.append(torch.from_numpy(T))
    return poses


def load_mpf(RGBD_PKL, MPF_CKPT):
    img, depth = torch.load(RGBD_PKL, map_location="cpu")
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)

    H_src, W_src = img.shape[-2:]
    img   = img.to(device)
    depth = depth.to(device)

    mpf = MultiPlaneField(
        num_planes=NUM_PLANES,
        image_size=(H_src, W_src),
        assign_origin_planes=(img, depth),
        depth_range=[depth.min() + 1e-6, depth.max()]
    ).to(device).eval()

    if os.path.isfile(MPF_CKPT):
        sd    = torch.load(MPF_CKPT, map_location=device)
        state = sd.get("state_dict", sd)
        if "planes_residual" in state:
            with torch.no_grad():
                mpf.planes_residual.data.copy_(state["planes_residual"])
        else:
            mpf.load_state_dict(state, strict=False)
        print(f"[OK] loaded residuals from {MPF_CKPT}")
    else:
        print(f"[WARN] {MPF_CKPT} not found — using zero residuals.")
    return mpf, H_src, W_src


def planes_from_lidar(depth_m, mask, n_planes, dmin, dmax, alpha=1.0, dilate=31):
    """Return DEPTH levels (meters, near..far) blending LiDAR quantiles + uniform."""
    if dilate and dilate > 1:
        k = np.ones((dilate, dilate), np.uint8)
        mask = cv2.dilate(mask.astype(np.uint8), k, iterations=1).astype(bool)

    disp_all = 1.0 / np.clip(depth_m, 1e-6, None)
    disp = disp_all[mask]
    if disp.size < max(10, n_planes // 4):
        lidar_depths = np.linspace(dmin, dmax, n_planes, dtype=np.float32)
    else:
        qs = (np.linspace(0.20, 0.98, n_planes) ** 1.5)  # denser near camera
        disp_q = np.quantile(disp, qs)
        lidar_depths = 1.0 / np.clip(disp_q, 1e-6, None)

    lidar_depths = np.clip(lidar_depths, dmin, dmax).astype(np.float32)
    if lidar_depths.size >= 3:
        lidar_depths = np.convolve(lidar_depths, [0.25, 0.5, 0.25], mode="same")

    uniform_depths = np.linspace(dmin, dmax, n_planes, dtype=np.float32)
    depths = alpha * lidar_depths + (1.0 - alpha) * uniform_depths
    return np.sort(depths.astype(np.float32))


def depth_to_disp01(depth_levels_m, near_m, far_m):
    """
    Map depths (m) -> normalized disparity in [0,1].
    Output order is FAR->NEAR and non-decreasing (what MPF expects).
    """
    d = np.clip(depth_levels_m, near_m, far_m).astype(np.float32)
    disp = 1.0 / d
    disp01 = (disp - 1.0 / far_m) / (1.0 / near_m - 1.0 / far_m)
    disp01 = np.clip(disp01, 0.0, 1.0)
    # depth list is near->far, so disparity is 1->0; flip to far->near
    disp01 = disp01[::-1]
    # enforce monotonic non-decreasing after flip
    disp01 = np.maximum.accumulate(disp01).astype("float32")
    return disp01


@torch.no_grad()
def render_six(RGBD_PKL, MPF_CKPT, OUT_DIR, disp_levels=None, tgt_size=None):
    """disp_levels: disparity in [0,1], increasing (far->near)."""
    mpf, H_src, W_src = load_mpf(RGBD_PKL, MPF_CKPT)

    v0 = mpf.planes_disp.squeeze().detach().cpu().numpy()
    print("trained planes first/last:", v0[:5], "...", v0[-5:], "| increasing?",
          (np.diff(v0) >= -1e-6).all())

    if disp_levels is not None:
        v = torch.from_numpy(disp_levels).to(device).view(1, -1)
        mpf.planes_disp = v
        print(f"[LiDAR/Uniform planes] min={v.min().item():.4f} max={v.max().item():.4f} S={v.numel()}")

    # Build MPI at source grid
    mpi       = mpf()                    # [1,S,4,H_src,W_src]
    mpi_rgb   = mpi[:, :, 0:3]
    mpi_sigma = mpi[:, :, 3:4]
    disp_all  = mpf.planes_disp

    # Source background (outpaint) fofr blending
    img0, _ = torch.load(RGBD_PKL, map_location="cpu")   # [1,3,H_src,W_src]
    img0 = img0.to(device)
    if img0.shape[-2:] != (H_src, W_src):
        img0 = F.interpolate(img0, size=(H_src, W_src), mode="bicubic", align_corners=False)

    K_src    = build_intrinsics(W_src, H_src, device)
    Kinv_src = torch.inverse(K_src)
    hom_src  = HomographySample(H_src, W_src, device_str)

    poses = six_poses_mild()
    center_top_left = (0, 0)  # extrapolate_times == 1

    os.makedirs(OUT_DIR, exist_ok=True)
    for i, c2w in enumerate(poses[:6], start=1):
        G_tgt_src = torch.inverse(c2w.float().to(device)).unsqueeze(0)

        xyz_src = mpi_rendering.get_src_xyz_from_plane_disparity(hom_src.meshgrid, disp_all, Kinv_src)
        xyz_tgt = mpi_rendering.get_tgt_xyz_from_plane_disparity(xyz_src, G_tgt_src)
        img_src = mpi_rendering.render_tgt_rgb_depth(
            hom_src, mpi_rgb, mpi_sigma, disp_all,
            xyz_tgt, G_tgt_src, Kinv_src, K_src,
            only_render_in_fov=True,
            center_top_left=center_top_left
        ).clamp(0, 1)  # [1,3,H,W] == [1,3,H_src,W_src]

         # ---- Robust feathering (no “black holes”) ----
        cov = (img_src.abs().sum(1, keepdim=True) > 1e-4).float()     # [1,1,H,W]
        cov = F.max_pool2d(cov, kernel_size=5, stride=1, padding=2)   # close pinholes
        edge  = F.avg_pool2d(cov, kernel_size=9, stride=1, padding=4)
        alpha = torch.clamp(edge - 0.06, 0, 1)
        alpha = F.avg_pool2d(alpha, kernel_size=31, stride=1, padding=15)
        alpha = torch.where(cov > 0.5, torch.maximum(alpha, torch.tensor(0.98, device=alpha.device)), alpha)  # [1,1,H,W]

        # Use the outpainted source as background for compositing
        bg = img0  # [1,3,H_src,W_src]

        # Ensure dtype/device match
        img_src = img_src.to(img0.dtype)
        alpha   = alpha.to(img0.dtype)
        bg      = img0                        # use outpainted source as background

            # Make everything 4D [1,3,H,W] / [1,1,H,W]
        if img_src.ndim == 3: img_src = img_src.unsqueeze(0)      # [1,3,H,W]
        if alpha.shape[1] == 1: alpha = alpha.repeat(1, 3, 1, 1)  # [1,3,H,W]

        # ----- FORCE a common size -----
        Hc, Wc = bg.shape[-2], bg.shape[-1]     # compose at bg (source) size
        if img_src.shape[-2:] != (Hc, Wc):
            img_src = F.interpolate(img_src, size=(Hc, Wc), mode='bilinear', align_corners=False)
        if alpha.shape[-2:] != (Hc, Wc):
            alpha   = F.interpolate(alpha,   size=(Hc, Wc), mode='bilinear', align_corners=False)
        # --------------------------------

        # Compose
        img_comp = (img_src * alpha + bg * (1 - alpha)).clamp(0, 1)  # [1,3,Hc,Wc]

        # Optional resize to requested --tgt_w/--tgt_h after composition
        img_final = img_comp
        if tgt_size is not None and tgt_size != (W_src, H_src):
            Ht, Wt = tgt_size[1], tgt_size[0]
            img_final = F.interpolate(img_comp, size=(Ht, Wt), mode='bicubic', align_corners=False)

        out = os.path.join(OUT_DIR, f"view_{i:02d}.png")
        torchvision.utils.save_image(img_final[0], out)
        print("Saved", out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="LiDAR projection (depth, mask, avail)")
    ap.add_argument("--exp", default="Exp-CAM_FRONT",
                    help="folder under ckpts/ with MPF_latest.pt and extrapolate_RGBDs.pkl")
    ap.add_argument("--tgt_w", type=int, default=640)
    ap.add_argument("--tgt_h", type=int, default=360)
    args = ap.parse_args()

    CKPT_DIR = os.path.join("ckpts", args.exp)
    MPF_CKPT = os.path.join(CKPT_DIR, "MPF_latest.pt")
    RGBD_PKL = os.path.join(CKPT_DIR, "extrapolate_RGBDs.pkl")
    print(f"[using experiment] {CKPT_DIR}")

    # ---- LiDAR → planes (per-frame) ----
    nz = np.load(args.npz)
    depth_m = nz["depth"].astype("float32")
    mask    = nz["mask"].astype("bool")

    z = depth_m[mask]
    if z.size == 0:
        raise RuntimeError("LiDAR mask has no valid pixels.")
    dmin, dmax = np.percentile(z, [5, 95]).astype(np.float32)
    dmin = float(np.clip(dmin, NEAR_M, FAR_M - 1.0))
    dmax = float(np.clip(dmax, dmin + 1.0, FAR_M))

    depth_levels_m = planes_from_lidar(depth_m, mask, NUM_PLANES, dmin, dmax,
                                       alpha=1.0, dilate=31)
    depth_levels_m[0], depth_levels_m[-1] = dmin, dmax

    disp_lidar   = depth_to_disp01(depth_levels_m, dmin, dmax)
    disp_uniform = np.linspace(0, 1, NUM_PLANES, dtype=np.float32) ** 0.5

    print("LiDAR disp head/tail:", disp_lidar[:5],  "...", disp_lidar[-5:])
    print("Uniform disp head/tail:", disp_uniform[:5], "...", disp_uniform[-5:])

    out_uniform = os.path.join(CKPT_DIR, "six_uniform")
    out_lidar   = os.path.join(CKPT_DIR, "six_lidar")
    os.makedirs(out_uniform, exist_ok=True)
    os.makedirs(out_lidar,   exist_ok=True)

    render_six(RGBD_PKL, MPF_CKPT, out_uniform, disp_levels=disp_uniform,
               tgt_size=(args.tgt_w, args.tgt_h))
    render_six(RGBD_PKL, MPF_CKPT, out_lidar,   disp_levels=disp_lidar,
               tgt_size=(args.tgt_w, args.tgt_h))

    # simple visual diff
    diff_dir = os.path.join(CKPT_DIR, "six_diff")
    os.makedirs(diff_dir, exist_ok=True)
    for i in range(1, 7):
        a = cv2.imread(os.path.join(out_uniform, f"view_{i:02d}.png"))
        b = cv2.imread(os.path.join(out_lidar,   f"view_{i:02d}.png"))
        if a is not None and b is not None and a.shape == b.shape:
            d = cv2.absdiff(a, b)
            cv2.imwrite(os.path.join(diff_dir, f"view_{i:02d}.png"), d)

    print(f"mean |LiDAR - uniform disparity| = {np.abs(disp_lidar - disp_uniform).mean():.4f}")
