"""Frozen V5 slice model and five-view Grad-CAM from the Colab export."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pydicom
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, resnet34

ASSETS = Path(__file__).resolve().parents[1] / "outputs" / "v5"
CHECKSUM = "5b8ce26bf2945845882a39749b31c753782e2521d6f41b3e5f6821133bc907d6"
SIZE = 320
device = "cpu"

def block(cin,cout):
    return nn.Sequential(nn.Conv2d(cin,cout,3,padding=1,bias=False),
                         nn.GroupNorm(8,cout),nn.ReLU())

def join(x,skip):
    up = F.interpolate(x,size=skip.shape[-2:],mode="bilinear",align_corners=False)
    return torch.cat([up,skip],dim=1)

class Locator(nn.Module):
    def __init__(self,depth=18):
        super().__init__()
        builder = resnet18 if depth == 18 else resnet34
        net = builder(weights=None)
        self.stem = nn.Sequential(net.conv1,net.bn1,net.relu,net.maxpool)
        self.enc = nn.ModuleList([net.layer1,net.layer2,net.layer3,net.layer4])
        self.up16 = block(512+256,128)
        self.up8 = block(128+128,96)
        self.context = nn.Sequential(block(96,32),nn.Dropout2d(.15))
        self.detail = nn.Sequential(block(96+64,48),nn.Dropout2d(.25),block(48,32))
        self.classifier = nn.Conv2d(64,1,1,bias=False)
        self.segment = nn.Sequential(block(96+64,64),block(64,32),nn.Conv2d(32,1,1))

    @staticmethod
    def pool(grid):
        return grid.flatten(1).topk(24,dim=1).values.mean(1)

    def decode(self,x):
        a = self.enc[0](self.stem(x.expand(-1,3,-1,-1)))
        b = self.enc[1](a)
        c = self.enc[2](b)
        d = self.enc[3](c)
        mid = self.up8(join(self.up16(join(d,c)),b))
        skip = join(mid,a)
        evidence = join(self.context(mid),self.detail(skip))
        return evidence,self.segment(skip)

    def forward(self,x):
        features,mask = self.decode(x)
        if not self.training:
            # Align both orientations before scoring, including for Grad-CAM.
            flipped,other_mask = self.decode(x.flip(-1))
            features = (features+flipped.flip(-1))*.5
            mask = (mask+other_mask.flip(-1))*.5
        grid = self.classifier(features)
        mask = F.interpolate(mask,size=x.shape[-2:],mode="bilinear",align_corners=False)
        return self.pool(grid),mask,grid,features

class Ensemble(nn.Module):
    pool = staticmethod(Locator.pool)
    def __init__(self,members=None):
        super().__init__()
        self.members = nn.ModuleList(members if members is not None else [Locator(depth=d) for d in (18,34)])
    def classifier(self,features):
        chunks = features.chunk(len(self.members),dim=1)
        return torch.stack([m.classifier(x) for m,x in zip(self.members,chunks)]).mean(0)
    def forward(self,x):
        results = [m(x) for m in self.members]
        features = torch.cat([r[3] for r in results],dim=1)
        grid = self.classifier(features)
        mask = torch.stack([r[1] for r in results]).mean(0)
        return self.pool(grid),mask,grid,features


MEMBER_HASHES = {
    18: "8e7c49f76356c48db8742086e979d85600b51a27107dc2a6781b7da5e99ef514",
    34: "bcbf70d7a67351060b9d67c8fa6642db20191be7e94c34f596c7a6fb5ba6cf3f",
}


def checked_weights(path, expected):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("Unexpected V5 checkpoint")
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


@lru_cache(maxsize=1)
def load_locator():
    # Map the original tensors without allocating a second copy on Streamlit Cloud.
    with torch.device("meta"):
        model = Ensemble()
    if (ASSETS / "resnet18.pth").exists():
        config = None
        for member, (depth, expected) in zip(model.members, MEMBER_HASHES.items()):
            saved = checked_weights(ASSETS / f"resnet{depth}.pth", expected)
            if config is not None and config != saved["config"]:
                raise ValueError("Mismatched V5 settings")
            config = saved["config"]
            member.load_state_dict(saved["model"], strict=True, assign=True)
    else:
        saved = checked_weights(ASSETS / "ct_locator_v5.pth", CHECKSUM)
        model.load_state_dict(saved["model_state_dict"], strict=True, assign=True)
        config = saved["config"]
    return model.eval().requires_grad_(False), config


def read_export(data):
    """Use displayed intensities directly. Windowing a second time would distort them."""
    with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as im:
        if (not all(64 <= n <= 4096 for n in im.size) or getattr(im, "n_frames", 1) != 1
                or im.mode not in ("L", "LA", "RGB", "RGBA", "P")):
            raise ValueError("Expected one 8-bit CT export")
        im = ImageOps.exif_transpose(im)
        if "A" in im.getbands() or "transparency" in im.info:
            if im.convert("RGBA").getchannel("A").getextrema()[0] < 255:
                raise ValueError("Transparent pixels")
        image = np.asarray(im.convert("L"))
    return cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def read_dicom(data):
    ct = pydicom.dcmread(BytesIO(data))
    if (ct.Modality != "CT" or int(getattr(ct,"NumberOfFrames",1)) != 1
        or "LOCALIZER" in getattr(ct,"ImageType",[]) or getattr(ct,"BurnedInAnnotation","")=="YES"
        or not (64 <= ct.Rows <= 2048 and 64 <= ct.Columns <= 2048)):
        raise ValueError("Expected one axial CT slice")
    orientation = np.asarray(ct.ImageOrientationPatient,dtype=float).reshape(2,3)
    if not np.isfinite(orientation).all() or np.max(abs(orientation[:,2])) >= .15:
        raise ValueError("Expected axial orientation")
    if not np.allclose(orientation @ orientation.T,np.eye(2),atol=.01):
        raise ValueError("Invalid orientation")
    if not np.isfinite([float(ct.RescaleSlope),float(ct.RescaleIntercept)]).all() or not float(ct.RescaleSlope):
        raise ValueError("Missing CT rescale information")
    return cv2.resize(window_ct(ct),(SIZE,SIZE),interpolation=cv2.INTER_AREA)


def window_ct(ct):
    if ct.Modality!="CT" or ct.PhotometricInterpretation!="MONOCHROME2" or ct.pixel_array.ndim!=2:
        raise ValueError("Expected one MONOCHROME2 CT slice")
    hu = ct.pixel_array.astype("float32")*float(ct.RescaleSlope)+float(ct.RescaleIntercept)
    return np.clip((hu+1350)*255/1500,0,255).astype("uint8")

def normalize(x):
    return (x.astype(np.float32)/255.-.5)/.25

def explain(model,x,outputs=None):
    # Freeze the encoder for explanation only. Differentiate the same score used in forward().
    model.eval()
    with torch.no_grad():
        score,mask,_,features = model(x) if outputs is None else outputs
    with torch.enable_grad():
        features = features.detach().requires_grad_(True)
        grid = model.classifier(features)
        positive = model.pool(grid)
        grad = torch.autograd.grad(positive.sum(),features)[0]
    torch.testing.assert_close(positive.detach(),score,rtol=1e-4,atol=1e-5)
    cam = (grad.mean((2,3),keepdim=True)*features.detach()).sum(1,keepdim=True).relu()
    cam = F.interpolate(cam,x.shape[-2:],mode="bilinear",align_corners=False)

    return score.sigmoid(),mask.sigmoid(),cam

def peak_point(h):
    if h.max()<=0: return None
    points = np.argwhere(h==h.max())
    center = points.mean(0)
    return tuple(points[((points-center)**2).sum(1).argmin()])


def scaled(h):
    return h/h.amax((2,3),keepdim=True).clamp_min(1e-12)

def predict(batch):
    model,config = load_locator()
    mask_cut = config['mask_threshold']
    assert batch.dtype==np.uint8 and batch.shape[1:]==(SIZE,SIZE)
    x = torch.from_numpy(normalize(batch))[:,None].to(device)
    prob,seg,original = explain(model,x)
    total = original.clone()
    count = torch.ones_like(original)
    views = [prob]
    for dy,dx in [(3,0),(-3,0),(0,3),(0,-3)]:
        shifted = F.pad(x,(3,3,3,3),mode="reflect")[:,:,3-dy:3-dy+SIZE,3-dx:3-dx+SIZE]
        q,_,h = explain(model,shifted)
        views.append(q)
        dst = (slice(None),slice(None),slice(max(0,-dy),SIZE-max(0,dy)),slice(max(0,-dx),SIZE-max(0,dx)))
        src = (slice(None),slice(None),slice(max(0,dy),SIZE-max(0,-dy)),slice(max(0,dx),SIZE-max(0,-dx)))
        total[dst] += h[src]
        count[dst] += 1
    def arr(t): return t[:,0].cpu().numpy()
    return dict(score=prob.cpu().numpy(),mask=arr(seg>=mask_cut),original=arr(scaled(original)),
                shifted=arr(scaled(total/count)),views=torch.stack(views,1).cpu().numpy())
def mask_point(mask):
    # A separate segmentation-based location estimate, independent of Grad-CAM.
    count,labels,stats,_ = cv2.connectedComponentsWithStats(mask.astype("uint8"),connectivity=8)
    if count<=1: return None
    largest = 1 + stats[1:,cv2.CC_STAT_AREA].argmax()
    inside = (labels==largest).astype("uint8")
    distance = cv2.distanceTransform(np.pad(inside,1),cv2.DIST_L2,5)[1:-1,1:-1]
    return peak_point(distance)


def render(image, mask, heat, marker):
    """Combine independent outputs without masking or modifying the heatmap."""
    rgb = cv2.cvtColor(image,cv2.COLOR_GRAY2RGB)
    colors = cv2.applyColorMap((heat*255).astype(np.uint8),cv2.COLORMAP_INFERNO)[:,:,::-1]
    alpha = .78*heat[:,:,None]
    blended = (rgb*(1-alpha)+colors*alpha).astype(np.uint8)
    contours,_ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)

    def annotate(canvas):
        canvas = cv2.resize(canvas,(640,640),interpolation=cv2.INTER_LINEAR)
        cv2.drawContours(canvas,[c*2+1 for c in contours],-1,(44,214,255),2,cv2.LINE_AA)
        if marker is not None:
            y,x = marker
            point = (int(2*x+1),int(2*y+1))
            cv2.circle(canvas,point,8,(10,26,40),-1,cv2.LINE_AA)
            cv2.circle(canvas,point,6,(255,218,60),-1,cv2.LINE_AA)
        return canvas

    return {"Original":rgb, "Combined":annotate(blended), "Grad-CAM":blended, "Mask":annotate(rgb)}
