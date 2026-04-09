## 导出适用RKNN的ONNX

**使用yolov5_pose

```bash
python export_onnx_v5_pose.py
```

选择pt模型：

```
weights = REPO_DIR / "yolov5lite-pose.pt"
```

更改模型名称：

```
onnx_path = out_dir / "yolov5lite-pose.onnx"
```

```
meta_path = out_dir / "yolov5lite-pose.json"
```

输出：

- `onnx_model/yolov5lite-pose.onnx`
- `onnx_model/yolov5lite-pose.json`

本转换工具只适用于导出适用rknn的onnx模型，对输出头做了修改，详情在导出onnx后使用netron查看

本工具修改自：https://github.com/TexasInstruments/edgeai-yolov5/tree/yolo-pose

预训练模型下载链接见：

![image](./image.png)

