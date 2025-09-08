import argparse
import torch
import random
import os
import torchvision
import torchvision.transforms as T
import time

# pytorch-lightning
from pytorch_lightning import LightningModule, Trainer

from dataloaders.single_img_data import SinImgDataset
from diffusers import StableDiffusionInpaintPipeline
from utils_for_train import tensor_to_depth
from pytorch_lightning import seed_everything

from gpu_utils import get_free_total_gb, pick_best_device, autocast_if_cuda

from PIL import Image
import torchvision.transforms.functional as TF

class SDOutpainter(LightningModule):
    def __init__(self, opt):
        super(SDOutpainter, self).__init__()

        self.opt = opt
        self.loss = []

        W, H = self.opt.width, self.opt.height
        self.save_base_dir = f'ckpts/{opt.ckpt_path}'
        if not os.path.exists(self.save_base_dir):
            os.makedirs(self.save_base_dir)

        #self.dataset_type = 'SinImgDataset'
        #self.train_dataset = SinImgDataset(img_path=self.opt.img_path, width=W, height=H, repeat_times=1, device=device)

        self.my_device = pick_best_device(self.opt.min_free_gb)  # cpu if GPU is too busy
        self.dataset_type = 'SinImgDataset'
        self.train_dataset = SinImgDataset(
            img_path=self.opt.img_path, width=W, height=H,
            repeat_times=1, device=self.my_device
        )

        self.extrapolate_times = self.opt.extrapolate_times

        if self.extrapolate_times == 3:  # extend w = 3 * w
            self.center_top_left = (self.opt.height, self.opt.width)
        elif self.extrapolate_times == 2:  # extend w = 2 * w
            self.center_top_left = (self.opt.height // 2, self.opt.width // 2)
        elif self.extrapolate_times == 1:
            self.center_top_left = (0, 0)

        # If extrapolate_times is 0, skip SD and produce a placeholder.
        if self.extrapolate_times == 0:
            print("extrapolate_times is 0: Skipping Stable Diffusion processing.")
            ref_img = self.train_dataset.ref_img.cpu()
            #depth = tensor_to_depth(ref_img.cuda()).cpu()
            depth = tensor_to_depth(ref_img).cpu()
            #self.extrapolate_RGBDs = (ref_img.cuda(), depth.cuda())
            self.extrapolate_RGBDs = (ref_img, depth)
            torch.save(self.extrapolate_RGBDs, os.path.join(self.save_base_dir, "extrapolate_RGBDs.pkl"))
            self.sd = None
            return

        # Select device based on free VRAM.
        # Select device based on free VRAM (you already did earlier)
        device = self.my_device                      # <- reuse the one above
        if device.type == "cuda":
            free, total = get_free_total_gb(device.index or 0)
            print(f"CUDA VRAM Total: {total:.2f} GB, Free: {free:.2f} GB")

        dtype = torch.float16 if device.type == "cuda" else torch.float32

        try:
            self.sd = StableDiffusionInpaintPipeline.from_pretrained(
                self.opt.sd_model,
                torch_dtype=dtype,
                #use_safetensors=True
            )
            # memory savers on both paths
            #self.sd.enable_attention_slicing()
            #self.sd.enable_vae_slicing()
            # --- memory savers (compatible across diffusers versions) ---
            if hasattr(self.sd, "enable_attention_slicing"):
                self.sd.enable_attention_slicing()

            # VAE slicing/tiling moved in some versions (pipeline -> vae)
            if hasattr(self.sd, "enable_vae_slicing"):
                self.sd.enable_vae_slicing()
            elif hasattr(self.sd, "vae") and hasattr(self.sd.vae, "enable_slicing"):
                self.sd.vae.enable_slicing()

            if hasattr(self.sd, "enable_vae_tiling"):
                self.sd.enable_vae_tiling()
            elif hasattr(self.sd, "vae") and hasattr(self.sd.vae, "enable_tiling"):
                self.sd.vae.enable_tiling()

            if device.type == "cuda":
                if self.opt.sd_offload:
                    # offload needs CUDA visible
                    self.sd.enable_sequential_cpu_offload()
                else:
                    self.sd.to(device)
            else:
                # PURE CPU: do NOT call enable_sequential_cpu_offload()
                self.sd.to("cpu")

        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            # hard fallback to pure CPU
            self.sd = StableDiffusionInpaintPipeline.from_pretrained(
                self.opt.sd_model,
                torch_dtype=torch.float32,
                #use_safetensors=True
            ).to("cpu")
        
        self.extrapolate_RGBDs = self.gen_extrapolate_RGBDs()
        torch.save(self.extrapolate_RGBDs, os.path.join(self.save_base_dir, "extrapolate_RGBDs.pkl"))



    def gen_extrapolate_RGBDs(self):

        print("[SinMPI] gen_extrapolate_RGBDs() start")
        os.makedirs(self.save_base_dir, exist_ok=True) 

        self.prompt = ["continuous sky, without animal, without text, without copy",  # for up
                       "continuous scene, without text, without copy",                 # for mid
                       "continuous sea, without text"                                   # for down
                       ]

        ref_img = self.train_dataset.ref_img.cpu()
        #depth = tensor_to_depth(ref_img.cuda()).cpu()
        depth = tensor_to_depth(ref_img).cpu()
        ref_depth = depth

        _, _, h, w = ref_img.shape
        canvas = torch.zeros(1, 3, h * self.extrapolate_times, w * self.extrapolate_times)
        mask = torch.zeros(1, 1, h * self.extrapolate_times, w * self.extrapolate_times)

        if self.extrapolate_times == 3:  # extend w = 3 * w
            top_left_points = [
                (h // 2, w), (0, w),  # top
                (h + h // 2, w), (h + h, w),  # down
                (h, w // 2), (h, 0),  # left
                (h, w + w // 2), (h, w + w),  # right
                (h // 2, w // 2), (0, w // 2), (h // 2, 0), (0, 0),  # top left
                (h + h // 2, w // 2), (h + h // 2, 0), (h + h, w // 2), (h + h, 0),  # down left
                (h // 2, w + w // 2), (0, w + w // 2), (h // 2, w + w), (0, w + w),  # top right
                (h + h // 2, w + w // 2), (h + h // 2, w + w), (h + h, w + w // 2), (h + h, w + w)   # down right 
            ]
            up = [0, 1, 8, 9, 10, 11, 16, 17, 18, 19]
            mid = [4, 5, 6, 7]
            down = [2, 3, 12, 13, 14, 15, 20, 21, 22, 23]
        elif self.extrapolate_times == 2:  # extend w = 2 * w
            top_left_points = [
                (0, w // 2),  # top
                (h, w // 2),  # down
                (h // 2, 0),  # left
                (h // 2, w),  # right
                (0, 0),  # top left
                (h, 0),  # down left
                (0, w),  # top right
                (h, w)   # down right 
            ]
            up = [0, 4, 6]
            mid = [2, 3]
            down = [1, 3, 5, 7]
        elif self.extrapolate_times == 1:
            top_left_points = []
            # return rgbd without SD processing

        canvas[:, :, self.center_top_left[0]:self.center_top_left[0] + h,
               self.center_top_left[1]:self.center_top_left[1] + w] = ref_img
        mask[:, :, self.center_top_left[0]:self.center_top_left[0] + h,
             self.center_top_left[1]:self.center_top_left[1] + w] = torch.ones(1, 1, h, w)

        for i, point in enumerate(top_left_points):
            canvas_part = canvas[:, :, point[0]:point[0] + h, point[1]:point[1] + w]
            mask_part = mask[:, :, point[0]:point[0] + h, point[1]:point[1] + w]
            if i in up:
                prompt = self.prompt[0]
            elif i in mid:
                prompt = self.prompt[1]
            else:
                prompt = self.prompt[2]
            canvas[:, :, point[0]:point[0]+h, point[1]:point[1]+w] = self.run_sd(canvas_part, mask_part, prompt, h, w)
            mask[:, :, point[0]:point[0] + h, point[1]:point[1] + w] = torch.ones(1, 1, h, w)

        # Get depth from the final canvas using MiDaS
        #depth = tensor_to_depth(canvas.cuda())
        depth = tensor_to_depth(canvas)

        align_depth = True
        if align_depth:
            # Adjust indexing: depth is of shape [1, H, W]
            extrapolate_center_depth = depth[0, self.center_top_left[0]:self.center_top_left[0] + h,
                                               self.center_top_left[1]:self.center_top_left[1] + w]
            # Normalize full depth map using the statistics of the center patch
            depth = (depth - extrapolate_center_depth.min()) / (extrapolate_center_depth.max() - extrapolate_center_depth.min()) \
                    * (ref_depth.max() - ref_depth.min()) + ref_depth.min()

        #extrapolate_RGBDs = (canvas.cuda(), depth.cuda())
        extrapolate_RGBDs = (canvas, depth)
        torchvision.utils.save_image(canvas[0], os.path.join(self.save_base_dir, "canvas.png"))
        torchvision.utils.save_image(depth[0], os.path.join(self.save_base_dir, "canvas_depth.png"))

        os.makedirs(self.save_base_dir, exist_ok=True)


        return extrapolate_RGBDs

    def run_sd(self, canvas, mask, prompt, tile_h, tile_w):
        from PIL import Image
        transform = T.ToPILImage()

        # feed the SAME size to image, mask, and pipeline height/width
        target_w = int(self.opt.sd_width)
        target_h = int(self.opt.sd_height)

        warp_rgb_PIL  = transform(canvas[0]).convert("RGB").resize((target_w, target_h), Image.BICUBIC)
        # grayscale mask is fine (diffusers supports L or RGB). Keep NEAREST for masks.
        warp_mask_PIL = transform(255 * (1 - mask[0].to(torch.uint8))).convert("L").resize((target_w, target_h), Image.NEAREST)

        with autocast_if_cuda(self.my_device):
            out_img = self.sd(
                prompt=prompt,
                image=warp_rgb_PIL,
                mask_image=warp_mask_PIL,
                height=target_h,
                width=target_w,
                num_inference_steps=self.opt.sd_num_inference_steps,
                guidance_scale=self.opt.sd_guidance_scale
            ).images[0]

        # paste back into the tile’s original size
        out_img = out_img.resize((tile_w, tile_h), Image.BICUBIC)
        out_img = T.ToTensor()(out_img).unsqueeze(0)

        # composite with the original canvas region using the tile mask
        out_img = canvas * mask + out_img * (1 - mask)
        return out_img


if __name__ == '__main__':
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--img_path', type=str, default="images/0810.png")
    parser.add_argument('--disp_path', type=str, default="images/depth/0810.png")
    parser.add_argument('--width', type=int, default=384)
    parser.add_argument('--height', type=int, default=256)
    parser.add_argument('--ckpt_path', type=str, default="ExpX")
    parser.add_argument('--debugging', default=False, action="store_true")
    parser.add_argument('--extrapolate_times', type=int, default=1)
    parser.add_argument('--sd-model', type=str, default="runwayml/stable-diffusion-inpainting")
    parser.add_argument('--min-free-gb', type=float, default=4.0)
    parser.add_argument('--sd-offload', action='store_true')
    parser.add_argument('--sd-steps', type=int, default=20)
    # New flags
    parser.add_argument('--sd-guidance-scale', type=float, default=7.5)
    parser.add_argument('--sd-width', type=int, default=None)
    parser.add_argument('--sd-height', type=int, default=None)
    parser.add_argument('--sd-num-inference-steps', type=int, default=None)

    opt, _ = parser.parse_known_args()

    # Plumb defaults: if not specified, use main width/height and sd-steps.
    if opt.sd_width is None:
        opt.sd_width = opt.width
    if opt.sd_height is None:
        opt.sd_height = opt.height
    if opt.sd_num_inference_steps is None:
        opt.sd_num_inference_steps = opt.sd_steps

    seed = 50
    seed_everything(seed)

    sd_outpainter = SDOutpainter(opt)