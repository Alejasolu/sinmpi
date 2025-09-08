import argparse
import torch
import torch.nn.functional as F
import math
import random

from pytorch_lightning import LightningModule, Trainer
from torch.utils.data import DataLoader

from dataloaders.single_img_data import SinImgDataset
from model.Inpainter import InpaintingModule
from torchvision.utils import save_image
from utils_for_train import VGGPerceptualLoss
from model.VitExtractor import VitExtractor
from utils_for_train import tensor_to_depth
from warpback.utils import (
    RGBDRenderer, 
    image_to_tensor, 
    transformation_from_parameters,
)
from pytorch_lightning import seed_everything
import os
import torch.backends.cudnn as cudnn

class TrainInpaintingModule(LightningModule):
    def __init__(self, opt):
        super(TrainInpaintingModule, self).__init__()
        
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:64")
        cudnn.benchmark = True

        # runtime knobs to keep memory in check
        self.max_pairs   = int(getattr(opt, "max_pairs", 60))
        self.pair_stride = max(1, int(getattr(opt, "pair_stride", 2)))

        # pick device (CPU if <4GB free VRAM)
        if torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info()
            free_gb = free_bytes / (1024**3)
        else:
            free_gb = 0.0
        use_cuda = free_gb >= 4.0
        self.dev = torch.device('cuda:0' if use_cuda else 'cpu')

        self.opt = opt
        self.loss = []

        W, H = self.opt.width, self.opt.height
        self.save_base_dir = f'ckpts/{opt.ckpt_path}'

        # Inpainter on chosen device
        self.inpaint_module = InpaintingModule().to(self.dev)
        if self.opt.resume:
            self.inpaint_module.load_state_dict(
                torch.load(f'ckpts/{self.opt.ckpt_path}/inpaint_latest.pt',
                        map_location=self.dev),
                strict=True
            )

        # keep device-agnostic
        self.models = [self.inpaint_module]

        # dataset & view sampling
        self.extrapolate_times = self.opt.extrapolate_times
        self.train_dataset = SinImgDataset(
            img_path=self.opt.img_path, width=W, height=H, repeat_times=1
        )

        if self.extrapolate_times == 3:
            self.center_top_left = (self.opt.height, self.opt.width)
        elif self.extrapolate_times == 2:
            self.center_top_left = (self.opt.height // 2, self.opt.width // 2)
        else:
            self.center_top_left = (0, 0)

        # normalized intrinsics (scaled later per resolution)
        self.K = torch.tensor(
            [[0.58, 0.00, 0.50],
            [0.00, 0.58, 0.50],
            [0.00, 0.00, 1.00]],
            dtype=torch.float32
        )

        with torch.no_grad():
            # Load reference RGB & depth produced by outpaint step
            if self.extrapolate_times == 1:
                # will read ckpts/<ckpt>/canvas.png and estimate depth
                ref_img = image_to_tensor(self.save_base_dir + "/canvas.png",
                                        unsqueeze=False)  # [3,H,W]
                ref_img = ref_img.unsqueeze(0).to(self.dev)  # [1,3,H,W]
                if ref_img.shape[1] == 4:
                    ref_img = ref_img[:, :3, :, :]

                ref_depth = tensor_to_depth(ref_img)  # [1,1,H,W] or [1,H,W]

                # save a 1-ch preview for debugging
                depth_vis = ref_depth
                if depth_vis.ndim == 4:
                    depth_vis = depth_vis[0]           # [C,H,W]
                elif depth_vis.ndim == 3:
                    depth_vis = depth_vis[0].unsqueeze(0)
                elif depth_vis.ndim == 2:
                    depth_vis = depth_vis.unsqueeze(0)
                save_image(depth_vis.cpu(), self.save_base_dir + "/canvas_depth.png")
            else:
                # for extrapolate_times >= 2 we reuse the saved pack
                ref_img, ref_depth = torch.load(
                    self.save_base_dir + "/extrapolate_RGBDs.pkl",
                    map_location="cpu"
                )

            # normalize depth to [0,1] for stable disparity/warping later
            ref_depth = (ref_depth - ref_depth.min()) / (ref_depth.max() - ref_depth.min() + 1e-6)

            # keep CPU copies to reduce VRAM pressure; move when needed
            self.extrapolate_RGBDs = (ref_img.cpu(), ref_depth.cpu())

            # build or load warp pairs
            if self.opt.load_warp_pairs:
                self.inpaint_pairs = torch.load(
                    self.save_base_dir + "/inpaint_pairs.pkl",
                    map_location="cpu"
                )
            else:
                self.renderer = RGBDRenderer(str(self.dev))
                self.inpaint_pairs = self.get_pairs()
                torch.save(self.inpaint_pairs, self.save_base_dir + "/inpaint_pairs.pkl")

            # losses / features on the right device
            self.perceptual_loss = VGGPerceptualLoss().to(self.dev)
            self.VitExtractor = VitExtractor(model_name='dino_vits16', device=str(self.dev))

            self.renderer_pair_saved = False


    def configure_optimizers(self):
        from torch.optim import SGD, Adam

        parameters = []
        for model in self.models:
            parameters += list(model.parameters())
        self.optimizer = Adam(parameters, lr=5e-4, eps=1e-8, weight_decay=0)

        return [self.optimizer], []


    def train_dataloader(self):
        # fewer workers + pin_memory only when CUDA to reduce pressure
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            num_workers=0 if self.dev.type == "cuda" else 2,
            batch_size=self.opt.batch_size,
            pin_memory=(self.dev.type == "cuda"),
        )


    def get_rand_ext(self, bs=1):
        def rand_tensor(r, l):
            if r < 0:  
                return torch.zeros((l, 1, 1))
            rand = torch.rand((l, 1, 1))        
            sign = 2 * (torch.randn_like(rand) > 0).float() - 1
            return sign * (r / 2 + r / 2 * rand)

        trans_range={"x":0.2, "y":-0.2, "z":-0.2, "a":-0.2, "b":-0.2, "c":-0.2}
        x, y, z = trans_range['x'], trans_range['y'], trans_range['z']
        a, b, c = trans_range['a'], trans_range['b'], trans_range['c']
        cix = rand_tensor(x, bs)
        ciy = rand_tensor(y, bs)
        ciz = rand_tensor(z, bs)
        aix = rand_tensor(math.pi / a, bs)
        aiy = rand_tensor(math.pi / b, bs)
        aiz = rand_tensor(math.pi / c, bs)
        
        axisangle = torch.cat([aix, aiy, aiz], dim=-1)  # [b,1,3]
        translation = torch.cat([cix, ciy, ciz], dim=-1)
        
        cam_ext = transformation_from_parameters(axisangle, translation)  # [b,4,4]
        cam_ext_inv = torch.inverse(cam_ext)  # [b,4,4]
        return cam_ext, cam_ext_inv

    def _pack_rgbd(self, ref_img, ref_depth):
        """ref_img:[1,3,H,W] in [0,1]; ref_depth:[1,1,H,W] or [1,H,W] -> rgbd:[1,4,H,W]"""
        rgb = ref_img.to(self.dev)
        d = ref_depth
        if d.ndim == 3:   # [1,H,W]
            d = d.unsqueeze(1)
        elif d.ndim == 2:  # [H,W]
            d = d.unsqueeze(0).unsqueeze(0)
        d = d.to(self.dev)

        # normalize depth and convert to disparity (avoid divide-by-zero)
        d = (d - d.min()) / (d.max() - d.min() + 1e-6)
        disp = 1.0 / (d + 1e-3)

        return torch.cat([rgb, disp], dim=1)   #K, [1,4,H,W]

    def _cam_int(self, W, H):
        """Build intrinsics [1,3,3] at pixel resolution (W,H)."""
        K = self.K.clone().to(self.dev)
        K[0,0] *= W;  K[1,1] *= H
        K[0,2] *= W;  K[1,2] *= H
        return K.unsqueeze(0)


    def get_pairs(self):
        """
        Build inpaint warp pairs, but:
        - take every `pair_stride`-th pose to reduce count
        - stop at `max_pairs`
        - move each generated tensor to CPU immediately
        - free CUDA cache to avoid fragmentation/OOM
        """
        pairs = []
        all_items = self.train_dataset.all_poses  # we only use its length/stride

        # --- grab the reference RGBD saved in __init__ ---
        ref_img, ref_depth = self.extrapolate_RGBDs  # (CPU tensors)
        if ref_img.ndim == 3:
            ref_img = ref_img.unsqueeze(0)           # [1,3,H,W]
        if ref_depth.ndim == 2:
            ref_depth = ref_depth.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
        elif ref_depth.ndim == 3:
            ref_depth = ref_depth.unsqueeze(1)               # [1,1,H,W]

        # move to device
        ref_img   = ref_img.to(self.dev)     # [1,3,H,W]
        ref_depth = ref_depth.to(self.dev)   # [1,1,H,W]

        # get spatial size from the actual tensor (this fixes the NameError)
        _, _, H, W = ref_img.shape

        # disparity: normalize depth and invert (avoid zeros)
        eps = 1e-6
        ref_depth = (ref_depth - ref_depth.min()) / (ref_depth.max() - ref_depth.min() + eps)
        ref_disp  = 1.0 / (ref_depth + 1e-3)

        # intrinsics at this exact resolution
        cam_int = self._cam_int(W, H)  # [1,3,3]

        # pack RGBD for meshing and build mesh once
        rgbd = torch.cat([ref_img, ref_disp], dim=1)  # [1,4,H,W]
        mesh = self.renderer.construct_mesh(rgbd, cam_int)

        with torch.no_grad():
            for idx in range(0, len(all_items), self.pair_stride):
                # random target pose (and its inverse for warp-back)
                cam_ext, cam_ext_inv = self.get_rand_ext(bs=1)  # [1,4,4] each
                cam_ext     = cam_ext.to(self.dev)
                cam_ext_inv = cam_ext_inv.to(self.dev)

                # --- ADD THESE TWO LINES ---
                cam_ext_34     = cam_ext[:, :3, :]      # [1,3,4]
                cam_ext_inv_34 = cam_ext_inv[:, :3, :]  # [1,3,4]

                # forward warp
                warp_img, warp_disp, warp_mask = self.renderer.render_mesh(mesh, cam_int, cam_ext_34)
                # warp-back
                warp_back_image, warp_back_disp, warp_back_mask = self.renderer.render_mesh(mesh, cam_int, cam_ext_inv_34)

                # push outputs to CPU immediately to free VRAM
                pairs.append((
                    ref_img.detach().cpu().half(),
                    ref_depth.detach().cpu().half(),
                    cam_ext.detach().cpu(),
                    warp_img.detach().cpu().half(),
                    warp_disp.detach().cpu().half(),
                    (warp_mask.detach().cpu() > 0.5).to(torch.uint8),
                    warp_back_image.detach().cpu().half(),
                    warp_back_disp.detach().cpu().half(),
                    (warp_back_mask.detach().cpu() > 0.5).to(torch.uint8),
                ))

                # clear intermediates from GPU
                del warp_img, warp_disp, warp_mask, warp_back_image, warp_back_disp, warp_back_mask
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if len(pairs) >= self.max_pairs:
                    break

        print(f"[inpainting] collected {len(pairs)} pairs (stride={self.pair_stride})")
        return pairs


    def forward(self, renderer_pair):
        (ref_img, ref_depth, cur_pose,
        warp_rgb, warp_disp, warp_mask,
        warp_back_image, warp_back_disp, warp_back_mask) = renderer_pair

        # -> asegúrate de dtype/device correctos para el inpainter
        warp_rgb  = warp_rgb.to(self.dev, dtype=torch.float32)
        warp_disp = warp_disp.to(self.dev, dtype=torch.float32)
        warp_mask = warp_mask.to(self.dev, dtype=torch.float32)

        warp_back_image = warp_back_image.to(self.dev, dtype=torch.float32)
        warp_back_disp  = warp_back_disp.to(self.dev, dtype=torch.float32)
        warp_back_mask  = warp_back_mask.to(self.dev, dtype=torch.float32)

        inpainted_warp_image, inpainted_warp_disp = self.inpaint_module(
            warp_rgb, warp_disp, warp_mask
        )
        inpainted_warp_back_image, inpainted_warp_back_disp = self.inpaint_module(
            warp_back_image, warp_back_disp, warp_back_mask
        )

        return {
            "ref_img": ref_img,             # estos pueden quedarse en CPU aquí
            "ref_depth": ref_depth,
            "warp_image": warp_rgb,
            "warp_disp": warp_disp,
            "inpainted_warp_image": inpainted_warp_image,
            "inpainted_warp_disp": inpainted_warp_disp,
            "warp_back_image": warp_back_image,
            "warp_back_disp": warp_back_disp,
            "inpainted_warp_back_image": inpainted_warp_back_image,
            "inpainted_warp_back_disp": inpainted_warp_back_disp,
        }



    def training_step(self, batch, batch_idx, optimizer_idx=0):
        renderer_pair = random.choice(self.inpaint_pairs)
        batch = self(renderer_pair)

        #ref_img = batch["ref_img"].cuda()
        #ref_depth = batch["ref_depth"].cuda()

        ref_img  = batch["ref_img"].to(self.dev)
        ref_depth = batch["ref_depth"].to(self.dev)

        warp_image = batch["warp_image"]
        warp_disp = batch["warp_disp"]

        inpainted_warp_image = batch["inpainted_warp_image"]
        inpainted_warp_disp = batch["inpainted_warp_disp"]

        warp_back_image = batch["warp_back_image"]
        warp_back_disp = batch["warp_back_disp"]

        inpainted_warp_back_image = batch["inpainted_warp_back_image"]
        inpainted_warp_back_disp = batch["inpainted_warp_back_disp"]
        
        # Losses
        loss_total = 0
        loss_L1 = 0
        lambda_loss_L1 = 10

        loss_perc = 0
        lambda_loss_perc = 5

        loss_L1 += F.l1_loss(ref_img, inpainted_warp_back_image) 
        loss_total += loss_L1 * lambda_loss_L1

        loss_perc += self.perceptual_loss(inpainted_warp_image, ref_img) + self.perceptual_loss(inpainted_warp_back_image, ref_img)
        loss_total += loss_perc * lambda_loss_perc

        loss_inpainted_vit = 0.0
        lambda_loss_vit = getattr(self.opt, "lambda_loss_vit", 0.0)

        if lambda_loss_vit > 0:
            ref_vit_feature = self.get_vit_feature(ref_img)
            inpainted_vit_feature = self.get_vit_feature(inpainted_warp_image)
            inpainted_warp_back_vit_feature = self.get_vit_feature(inpainted_warp_back_image)
            loss_inpainted_vit = (
                F.mse_loss(inpainted_vit_feature, ref_vit_feature)
                + F.mse_loss(inpainted_warp_back_vit_feature, ref_vit_feature)
            )
            loss_total += loss_inpainted_vit * lambda_loss_vit

        loss_depth = 0
        lambda_loss_depth = 1
        loss_depth += F.l1_loss(ref_depth, inpainted_warp_back_disp) 
        loss_total += lambda_loss_depth * loss_depth

        if self.opt.debugging:
            self.training_epoch_end(None)
            assert 0

        return {'loss': loss_total}


    def training_epoch_end(self, outputs):
        with torch.no_grad():
            self.renderer_pairs = []
            for i, inpaint_pair in enumerate(self.inpaint_pairs):
                (ref_img, ref_depth, cur_pose,
                warp_image, warp_disp, warp_mask,
                warp_back_image, warp_back_disp, warp_back_mask) = inpaint_pair

                # corre el inpainter en el device elegido
                inpainted_warp_image, inpainted_warp_disp = self.inpaint_module(
                    warp_image.to(self.dev), warp_disp.to(self.dev), warp_mask.to(self.dev)
                )

                # guarda lo mínimo necesario; pasa a CPU para persistencia
                self.renderer_pairs.append((
                    cur_pose,                    # puede ser tensor o matriz
                    ref_img,                     # ya está en CPU
                    inpainted_warp_image.detach().cpu()
                ))

            # guarda el modelo y los pares una sola vez
            torch.save(self.inpaint_module.state_dict(), self.save_base_dir + "/inpaint_latest.pt")
            if not self.renderer_pair_saved:
                torch.save(self.renderer_pairs, self.save_base_dir + "/renderer_pairs.pkl")
                self.renderer_pair_saved = True


    def get_vit_feature(self, x):
        mean = torch.tensor([0.485, 0.456, 0.406],
                            device=x.device).reshape(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225],
                           device=x.device).reshape(1, 3, 1, 1)
        x = F.interpolate(x, size=(224, 224))
        x = (x - mean) / std
        return self.VitExtractor.get_feature_from_input(x)[-1][0, 0, :]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--img_path', type=str, default="test_images/Syndney.jpg")
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--height', type=int, default=512)
    parser.add_argument('--ckpt_path', type=str, default="Exp-X")
    parser.add_argument('--num_epochs', type=int, default=1)
    parser.add_argument('--resume_path', type=str, default=None)
    parser.add_argument('--resume', default=False, action="store_true")
    parser.add_argument('--batch_size', type=int, default=1)   
    parser.add_argument('--debugging', default=False, action="store_true") 
    parser.add_argument('--extrapolate_times', type=int, default=1)
    parser.add_argument('--load_warp_pairs', default=False, action="store_true")
    parser.add_argument('--max_pairs', type=int, default=120,
                help='Limit how many warp pairs we precompute (reduces VRAM).')
    parser.add_argument('--pair_stride', type=int, default=2,
                    help='Use every Nth pose when collecting pairs.')

    opt, _ = parser.parse_known_args()

    seed = 50
    seed_everything(seed)

    system = TrainInpaintingModule(opt)

    trainer = Trainer(
        max_epochs=opt.num_epochs,
        progress_bar_refresh_rate=1,
        gpus=(1 if system.dev.type == 'cuda' else 0),
        precision=(16 if system.dev.type == 'cuda' else 32),
        amp_backend='native',
        num_sanity_val_steps=1,
    )

    trainer.fit(system)