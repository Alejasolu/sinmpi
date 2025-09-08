import os, argparse, numpy as np
from PIL import Image
import torch

EPS = 1e-8

def load_sinmpi_depth(exp_dir):
    """
    Try best source first: extrapolate_RGBDs.pkl -> (img, depth)
    Fallback: canvas_depth.png   (single-channel image)
    Returns float32 depth in meters, shape [H,W].
    """
    pkl = os.path.join(exp_dir, "extrapolate_RGBDs.pkl")
    if os.path.isfile(pkl):
        img, depth = torch.load(pkl, map_location="cpu")
        d = depth.squeeze().detach().cpu().float().numpy()
        return d
    png = os.path.join(exp_dir, "canvas_depth.png")
    if os.path.isfile(png):
        arr = np.array(Image.open(png))
        # if it’s 3-ch, make it gray; then normalize to 0..1 and map to a meter range heuristically
        if arr.ndim == 3:
            arr = 0.299*arr[...,2] + 0.587*arr[...,1] + 0.114*arr[...,0]
        arr = arr.astype(np.float32)
        # exporter expects metric-ish depth; if this is arbitrary, it will still form a consistent ordering
        m = arr.max() if arr.max() > 0 else 1.0
        return arr / m
    raise FileNotFoundError(f"No depth found in {exp_dir} (looked for extrapolate_RGBDs.pkl or canvas_depth.png)")

def resize_nearest(x, H, W):
    """Resize 2D array with nearest-neighbor using PyTorch for simplicity (keeps 0 sparse structure)."""
    t = torch.from_numpy(x).float()[None,None]
    t = torch.nn.functional.interpolate(t, size=(H,W), mode='nearest')
    return t[0,0].numpy()

def depth_bins(near, far, bins):
    step = (far - near) / bins
    centers = near + (np.arange(bins) + 0.5) * step        # [B]
    return centers.astype(np.float32), step

def depth_to_probs(depth_hw, centers, sigma_m):
    """
    Turn a per-pixel depth map [H,W] into a per-bin probability [H,W,B]
    using a Gaussian over bin centers; softmax-normalized across bins.
    """
    H, W = depth_hw.shape
    B = centers.shape[0]
    d = depth_hw[..., None]                                # [H,W,1]
    dist2 = (d - centers[None,None,:])**2                  # [H,W,B]
    logits = -0.5 * dist2 / (sigma_m**2 + EPS)             # unnormalized log-probs
    logits -= logits.max(axis=2, keepdims=True)            # for stability
    p = np.exp(logits)
    p /= (p.sum(axis=2, keepdims=True) + EPS)
    return p

def fuse_probs(p_sinmpi, p_lidar, mask, alpha=0.5):
    """
    Logit-space fusion: fused = softmax( log(p_s) + alpha*log(p_l) ), only where LiDAR exists.
    Where LiDAR missing, fall back to p_s.
    """
    H,W,B = p_sinmpi.shape
    fused = p_sinmpi.copy()
    if mask.sum() == 0:
        return fused
    m = mask.astype(bool)
    log_s = np.log(p_sinmpi[m] + EPS)
    log_l = np.log(p_lidar[m] + EPS)
    logits = log_s + alpha * log_l
    logits -= logits.max(axis=1, keepdims=True)
    pf = np.exp(logits)
    pf /= (pf.sum(axis=1, keepdims=True) + EPS)
    fused[m] = pf
    return fused

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="ckpts/<experiment> folder (where SinMPI wrote outputs)")
    ap.add_argument("--out", required=True, help="path to write *_ext_depth_probs.npy")
    ap.add_argument("--near", type=float, default=4.0)
    ap.add_argument("--far",  type=float, default=44.0)
    ap.add_argument("--bins", type=int,   default=68)
    ap.add_argument("--lidar_sparse", type=str, default=None, help="optional sparse depth .npy (H,W)")
    ap.add_argument("--lidar_alpha",  type=float, default=0.5, help="fusion strength (0..1~2). 0 = ignore LiDAR")
    ap.add_argument("--sigma_bins",   type=float, default=1.0, help="Gaussian σ in *bins* units (≈ 1 bin)")
    args = ap.parse_args()

    exp_dir = args.exp if args.exp.startswith("ckpts") else os.path.join("ckpts", args.exp)
    d_s = load_sinmpi_depth(exp_dir)                        # [H,W], float32

    H, W = d_s.shape
    centers, step = depth_bins(args.near, args.far, args.bins)
    # Convert sigma from “bins” to meters (≈ bin width)
    sigma_m = max(args.sigma_bins, 1e-3) * step

    # SinMPI probs
    p_s = depth_to_probs(d_s, centers, sigma_m)             # [H,W,B]

    # Optional LiDAR fusion
    if args.lidar_sparse and os.path.isfile(args.lidar_sparse):
        d_l = np.load(args.lidar_sparse).astype(np.float32) # zeros where no return
        if d_l.shape != (H,W):
            d_l = resize_nearest(d_l, H, W)
        mask = d_l > 0
        p_l = depth_to_probs(d_l, centers, sigma_m)
        p_fused = fuse_probs(p_s, p_l, mask, alpha=args.lidar_alpha)
    else:
        p_fused = p_s

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.save(args.out, p_fused.astype(np.float32))
    print(f"[OK] wrote {args.out}  shape={p_fused.shape}  near={args.near} far={args.far} bins={args.bins}")

if __name__ == "__main__":
    main()
