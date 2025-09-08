from PIL import Image, ImageOps
import cv2
import torch
import torchvision
from torchvision import transforms
import torch
import torch.nn as nn
import torch.nn.functional as F


def _pick_device(min_free_gb: float = 2.0) -> torch.device:
    if torch.cuda.is_available():
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes / (1024**3) >= min_free_gb:
            return torch.device("cuda")
    return torch.device("cpu")


class VGGPerceptualLoss(nn.Module):
    def __init__(self, resize=True):
        super().__init__()
        blocks = []
        vgg = torchvision.models.vgg16(pretrained=True).features
        blocks.append(vgg[:4].eval())
        blocks.append(vgg[4:9].eval())
        blocks.append(vgg[9:16].eval())
        blocks.append(vgg[16:23].eval())
        for bl in blocks:
            for p in bl.parameters():
                p.requires_grad = False
        self.blocks = nn.ModuleList(blocks)
        self.resize = resize

        # mean/std become buffers that move with .to(device)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
        self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))

    def forward(self, syn_imgs, gt_imgs):
        syn_imgs = (syn_imgs - self.mean) / self.std
        gt_imgs  = (gt_imgs  - self.mean) / self.std
        if self.resize:
            syn_imgs = F.interpolate(syn_imgs, mode="bilinear", size=(224, 224), align_corners=False)
            gt_imgs  = F.interpolate(gt_imgs,  mode="bilinear", size=(224, 224), align_corners=False)

        loss = 0.0
        x, y = syn_imgs, gt_imgs
        for block in self.blocks:
            with torch.no_grad():
                x = block(x)
                y = block(y)
            loss += F.l1_loss(x, y)
        return loss

def mse(image_pred, image_gt, valid_mask=None, reduction='mean'):
    value = (image_pred-image_gt)**2
    if valid_mask is not None:
        value = value[valid_mask]
    if reduction == 'mean':
        return torch.mean(value)
    return value

def image_to_tensor(img_path, unsqueeze=True):
    im = Image.open(img_path).convert('RGB')
    if img_path[-3:] == 'jpg':
        im = ImageOps.exif_transpose(im)
    rgb = transforms.ToTensor()(im)
    if unsqueeze:
        rgb = rgb.unsqueeze(0)
    return rgb

def disparity_to_tensor(disp_path, unsqueeze=True):
    disp = cv2.imread(disp_path, -1) / (2 ** 16 - 1)
    disp = torch.from_numpy(disp)[None, ...]
    if unsqueeze:
        disp = disp.unsqueeze(0)
    return disp.float()

def tensor_to_depth(tensor: torch.Tensor,
                    model_type: str = "DPT_Large",
                    min_free_gb: float = 2.0) -> torch.Tensor:
    """
    tensor: BCHW o CHW in [0,1] (RGB)
    return: [1, H, W] depth normalized to [0, 1] (on CPU)
    """
    device = _pick_device(min_free_gb=min_free_gb)

    # Load MiDaS model and transforms from GitHub Hub
    midas_model = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
    midas_model.to(device).eval()
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    transform = (midas_transforms.dpt_transform
                 if model_type in ("DPT_Large", "DPT_Hybrid")
                 else midas_transforms.small_transform)

    # Ensure CHW on CPU to convert to PIL image
    img_chw = tensor[0].detach().cpu() if tensor.dim() == 4 else tensor.detach().cpu()
    if img_chw.shape[0] == 1:            # grayscale -> RGB
        img_chw = img_chw.repeat(3, 1, 1)
    elif img_chw.shape[0] != 3:
        raise ValueError(f"Expected CHW with 3 channels, got {img_chw.shape}")

    H, W = img_chw.shape[1], img_chw.shape[2]
    pil_img = transforms.ToPILImage()(img_chw)
    
    # Convert PIL image to NumPy array so that division works in the transform lambda
    import numpy as np
    img_np = np.array(pil_img)

    # MiDaS transform produces the ready batch
    input_batch = transform(img_np).to(device)

    with torch.no_grad():
        pred = midas_model(input_batch)
        if isinstance(pred, (tuple, list)):
            pred = pred[0]
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=(H, W), mode="bicubic", align_corners=False
        ).squeeze(1)

    # Normalize to [0,1] avoiding division by zero
    pred = pred - pred.min()
    pred = pred / pred.max().clamp(min=1e-8)
    return pred.cpu()  # [1, H, W]