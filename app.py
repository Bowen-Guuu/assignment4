from fastapi import FastAPI
from fastapi.responses import Response
import torch
from PIL import Image
import io

from models.ebm import SimpleConvEBM
from models.diffusion import SimpleUNet
from sampling import sample_from_ebm, sample_from_diffusion

app = FastAPI()
device = "cpu"

# 初始化模型（这里先用随机权重，之后你可以换成训练好的权重）
ebm_model = SimpleConvEBM().to(device)
diff_model = SimpleUNet().to(device)


def tensor_to_png_bytes(tensor: torch.Tensor) -> bytes:
    """
    把 [-1,1] 或 [0,1] 区间的图片 tensor 转成 PNG 的二进制数据
    tensor: [1,3,H,W] 或 [3,H,W]
    """
    # 去掉 batch 维度
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)

    # 限制到 [-1,1] 再映射到 [0,1]
    tensor = tensor.clamp(-1, 1)
    tensor = (tensor + 1) / 2.0

    # 维度从 [C,H,W] 变成 [H,W,C]
    array = tensor.permute(1, 2, 0).detach().cpu().numpy()
    array = (array * 255).astype("uint8")

    img = Image.fromarray(array)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@app.get("/")
def read_root():
    return {"status": "ok", "message": "Hello from assignment4"}


@app.get("/generate/ebm")
def generate_ebm():
    img = sample_from_ebm(ebm_model, device=device)
    png_bytes = tensor_to_png_bytes(img)
    return Response(content=png_bytes, media_type="image/png")


@app.get("/generate/diffusion")
def generate_diffusion():
    img = sample_from_diffusion(diff_model, device=device)
    png_bytes = tensor_to_png_bytes(img)
    return Response(content=png_bytes, media_type="image/png")
