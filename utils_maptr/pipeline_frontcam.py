# utils_maptr/pipeline_frontcam.py
import os
import shutil
import subprocess
import argparse
import torch
import numpy as np
import glob
import cv2
from PIL import Image

try:
    # we only need this if --img_path is NOT provided
    from utils_maptr.get_camera_info import get_cam_front_image  # noqa
except Exception:
    get_cam_front_image = None

def run_and_clear(cmd, desc):
    print(f"Running {desc}...")
    print("> " + " ".join(cmd))
    subprocess.run(cmd, check=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("Cleared CUDA cache.")

def try_export_existing_depth(ckpt_path: str, out_path: str) -> bool:
    """
    Try to find a depth file produced during outpaint/training and copy it to out_path.
    Returns True if something was saved.
    """
    cand_dirs = [
        os.path.join("ckpts", ckpt_path),
        os.path.join("ckpts", ckpt_path, "init"),
        os.path.join("ckpts", ckpt_path, "rgbd"),
        os.path.join("ckpts", ckpt_path, "ref"),
    ]
    cand_names = ["ref_depth.npy", "depth.npy"]
    for d in cand_dirs:
        for name in cand_names:
            p = os.path.join(d, name)
            if os.path.isfile(p):
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                shutil.copy2(p, out_path)
                print(f"[depth] Copied existing depth: {p} -> {out_path}")
                return True
    # also check test_images next to the input image
    if os.path.isdir("test_images"):
        for fn in os.listdir("test_images"):
            if fn.endswith(("_ref_depth.npy", "_depth.npy")):
                p = os.path.join("test_images", fn)
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                shutil.copy2(p, out_path)
                print(f"[depth] Copied existing depth: {p} -> {out_path}")
                return True
    return False

@torch.no_grad()
def run_midas_depth(img_path: str, out_path: str):
    """
    Fallback: run MiDaS to get a dense depth map and save it as .npy (float32).
    Uses cached weights if present (SinMPI usually downloads them once).
    """
    print("[depth] Running MiDaS fallback...")
    midas = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid")  # cached usually
    midas.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    midas.to(device)

    transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = transforms.dpt_transform  # suitable for DPT_Hybrid

    img = Image.open(img_path).convert("RGB")
    inp = transform(img).to(device)
    pred = midas(inp.unsqueeze(0))  # [1,1,H,W] or [1,H,W]
    depth = pred.squeeze().cpu().float().numpy()  # arbitrary scale

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, depth.astype(np.float32))
    print(f"[depth] Saved MiDaS depth to {out_path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_path", type=str, default=None,
                    help="Path to the front image. If omitted, grabs CAM_FRONT from NuScenes.")
    ap.add_argument("--ckpt_path", type=str, default="Exp-CAM_FRONT",
                    help="Experiment folder name under ckpts/ (e.g., Exp-CAM_FRONT-1024).")
    ap.add_argument("--width", type=int, default=300)
    ap.add_argument("--height", type=int, default=300)
    ap.add_argument("--extrapolate_times", type=int, default=1)
    ap.add_argument("--sd_steps", type=int, default=20)
    ap.add_argument("--sd_offload", action="store_true")
    ap.add_argument("--min_free_gb", type=int, default=4)
    ap.add_argument("--inpaint_epochs", type=int, default=10)
    ap.add_argument("--mpi_epochs", type=int, default=10)
    ap.add_argument("--max_pairs", type=int, default=40,
                    help="cap renderer pairs for inpainting (lower = safer for VRAM)")
    ap.add_argument("--pair_stride", type=int, default=2,
                    help="use every Nth pose when building inpaint pairs")
    ap.add_argument("--save_depth_npy", type=str, default=None,
                    help="If set, save a depth .npy (H,W,float32) for this image to the given path.")
    ap.add_argument("--lidar_npz", type=str, default=None,
                help="Optional LiDAR npz (with 'depth' and 'mask') to rescale final depth.")
    args = ap.parse_args()

    # strings for subprocess CLIs
    width_str, height_str = str(args.width), str(args.height)
    extrapolate_times_str = str(args.extrapolate_times)

    # (optional) help CUDA memory fragmentation
    #os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # Ensure test_images/ has our file and pass just the basename
    os.makedirs("test_images", exist_ok=True)
    if args.img_path is not None:
        src = args.img_path
        if not os.path.isfile(src):
            raise FileNotFoundError(src)
        dst = os.path.join("test_images", os.path.basename(src))
        if os.path.islink(dst) or os.path.exists(dst):
            os.remove(dst)
        os.symlink(src, dst)
        print(f"Symlinked image to {dst}")
        img_arg = os.path.basename(dst)
        img_abs = dst
    else:
        if get_cam_front_image is None:
            raise ImportError("get_cam_front_image is unavailable. Provide --img_path explicitly.")
        dst = os.path.join("test_images", "CAM_FRONT.jpg")
        image = get_cam_front_image()
        image.save(dst, format="JPEG", quality=95)
        print(f"Frontal camera image saved to {dst}")
        img_arg = os.path.basename(dst)
        img_abs = dst

    # 1) RGBD outpaint
    outpaint_cmd = [
        "python", "outpaint_rgbd.py",
        "--width", width_str, "--height", height_str,
        "--img_path", img_arg,
        "--ckpt_path", args.ckpt_path,
        "--extrapolate_times", extrapolate_times_str,
        "--min-free-gb", str(args.min_free_gb),
        "--sd-steps", str(args.sd_steps),
    ]
    if args.sd_offload:
        outpaint_cmd.append("--sd-offload")
    run_and_clear(outpaint_cmd, "outpaint_rgbd.py")

    # 2) Light inpainting finetune (optional)
    if args.inpaint_epochs > 0:
        train_inpaint_cmd = [
            "python", "train_inpainting.py",
            "--width", width_str, "--height", height_str,
            "--img_path", img_arg,
            "--ckpt_path", args.ckpt_path,
            "--num_epochs", str(args.inpaint_epochs),
            "--extrapolate_times", extrapolate_times_str,
            "--batch_size", "1",
            "--max_pairs", str(args.max_pairs),
            "--pair_stride", str(args.pair_stride),
        ]
        run_and_clear(train_inpaint_cmd, "train_inpainting.py")
    else:
        print("Skipping inpainting (inpaint_epochs=0)")

    # 3) Train MPI residuals (optional)
    if args.mpi_epochs > 0:
        train_mpi_cmd = [
            "python", "train_mpi.py",
            "--width", width_str, "--height", height_str,
            "--img_path", img_arg,
            "--ckpt_path", args.ckpt_path,
            "--num_epochs", str(args.mpi_epochs),
            "--extrapolate_times", extrapolate_times_str,
            "--batch_size", "1",
        ]
        run_and_clear(train_mpi_cmd, "train_mpi.py")
    else:
        print("Skipping MPI training (mpi_epochs=0)")

    # ---- export depth if requested ----
    if args.save_depth_npy:
        # 1) try SinMPI NPY if it exists
        saved = try_export_existing_depth(args.ckpt_path, args.save_depth_npy)

        # 2) capture SinMPI's generic canvas depth (PNG overwritten each run)
        if not saved:
            canvas = os.path.join("ckpts", args.ckpt_path, "canvas_depth.png")
            if os.path.isfile(canvas):
                # when converting canvas PNG -> npy
                arr = cv2.imread(canvas, cv2.IMREAD_UNCHANGED)
                if arr is None:
                    arr = np.array(Image.open(canvas))
                if arr.ndim == 3:
                    arr = (0.114*arr[...,0] + 0.587*arr[...,1] + 0.299*arr[...,2]).astype(np.float32)
                else:
                    arr = arr.astype(np.float32)
                np.save(args.save_depth_npy, arr)
                os.makedirs(os.path.dirname(args.save_depth_npy), exist_ok=True)
                np.save(args.save_depth_npy, arr)
                print(f"[depth] Converted canvas {canvas} -> {args.save_depth_npy}")
                saved = True

        # 3) broader search (any depth image for this frame), then MiDaS fallback
        if not saved:
            base = os.path.splitext(os.path.basename(img_abs))[0]
            cand_imgs = [
                os.path.join("ckpts", args.ckpt_path, "**", f"*{base}*depth*.png"),
                os.path.join("ckpts", args.ckpt_path, "**", f"*{base}*depth*.exr"),
            ]
            for pat in cand_imgs:
                for p in glob.glob(pat, recursive=True):
                    arr = cv2.imread(p, cv2.IMREAD_UNCHANGED)
                    if arr is None:
                        arr = np.array(Image.open(p))
                    arr = arr.astype(np.float32)
                    os.makedirs(os.path.dirname(args.save_depth_npy), exist_ok=True)
                    np.save(args.save_depth_npy, arr)
                    print(f"[depth] Converted {p} -> {args.save_depth_npy}")
                    saved = True
                    break
                if saved:
                    break

        # 4) final safety net
        if not saved:
            run_midas_depth(img_abs, args.save_depth_npy)
    else:
        print("[depth] --save_depth_npy not set; skipping export.")


if __name__ == "__main__":
    #os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:64"
    main()
