import json
from pathlib import Path
import sys

import torch

REPO_DIR = Path(__file__).resolve().parents[1] / "rk-yolov5-pose"
sys.path.insert(0, str(REPO_DIR))

from models.experimental import attempt_load  # noqa: E402
from models.yolo import Detect  # noqa: E402


class PoseHeadWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model.model
        self.save = model.save

    def forward(self, x):
        y = []
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            if isinstance(m, Detect):
                outs = []
                for i in range(m.nl):
                    # 分别处理检测头和关键点头
                    det_output = m.m[i](x[i])
                    if hasattr(m, 'm_kpt') and m.m_kpt is not None:
                        kpt_output = m.m_kpt[i](x[i])
                        # 将检测输出和关键点输出连接
                        combined_output = torch.cat((det_output, kpt_output), dim=1)
                    else:
                        # 如果没有关键点头，只使用检测输出
                        combined_output = det_output
                    
                    outs.append(combined_output)
                return tuple(outs)
            x = m(x)
            y.append(x if m.i in self.save else None)
        return x


def main():
    weights = REPO_DIR / "weights" / "yolov5lite-pose.pt"  # 修改为您的姿态估计模型文件名
    out_dir = Path(__file__).resolve().parent / "onnx_model"
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "yolov5lite-pose.onnx"
    meta_path = out_dir / "yolov5lite-pose_meta.json"

    device = torch.device("cpu")
    model = attempt_load(weights, map_location=device, inplace=True)
    model.eval()

    for m in model.modules():
        if isinstance(m, torch.nn.Upsample):
            if not hasattr(m, "recompute_scale_factor"):
                m.recompute_scale_factor = None

    detect = model.model[-1] 
    detect.dw_conv_kpt = True
    # if hasattr(detect, 'nkpt') and detect.nkpt is not None:
    #     ch = [x.weight.shape[1] for x in detect.m]  # 获取输入通道数
    #     detect.m_kpt = torch.nn.ModuleList(
    #         torch.nn.Conv2d(x, detect.no_kpt * detect.na, 1) for x in ch
    # )
    # 获取关键点检测相关信息
    no_det = detect.no_det  # 检测部分输出数 (nc + 5)
    no_kpt = detect.no_kpt if hasattr(detect, 'no_kpt') else 0  # 关键点部分输出数
    total_outputs = detect.no  # 总输出数 (no_det + no_kpt)
    
    meta = {
        "nc": int(detect.nc),  # 类别数
        "nl": int(detect.nl),  # 检测层数
        "na": int(detect.na),  # 锚框数
        "no_det": int(no_det),  # 检测输出数
        "no_kpt": int(no_kpt),  # 关键点输出数
        "no": int(total_outputs),  # 总输出数
        "nkpt": detect.nkpt if hasattr(detect, 'nkpt') else 0,  # 关键点数量
        "dw_conv_kpt": detect.dw_conv_kpt if hasattr(detect, 'dw_conv_kpt') else False,  # 是否使用深度可分离卷积关键点头
        "anchors": detect.anchors.cpu().numpy().tolist(),
        "stride": detect.stride.cpu().numpy().tolist(),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))

    wrapper = PoseHeadWrapper(model)
    dummy = torch.zeros(1, 3, 640, 640)  # 输入尺寸可以根据需要调整

    # 根据检测层数量动态生成输出名称
    output_names = [f"output{i}" for i in range(detect.nl)]

    torch.onnx.export(
        wrapper,
        (dummy,),
        str(onnx_path),
        input_names=["images"],
        output_names=output_names,
        opset_version=18,
        dynamic_axes=None,
    )

    print(f"exported pose-head onnx: {onnx_path}")
    print(f"saved meta: {meta_path}")


if __name__ == "__main__":
    main()