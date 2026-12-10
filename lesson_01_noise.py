"""第一课：图像是数组；用高斯噪声生成三种带噪图。

运行：.venv/bin/python lesson_01_noise.py
先阅读 main() 中标有 ①②③ 的代码，再看辅助函数。
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
SIGMAS = [15, 25, 50]  # 噪声标准差，按 0～255 的亮度尺度表示。
SEED = 42  # 固定种子，让重复运行可以得到同样的随机数。


def make_clean_image():
    """创建教学图：包含平坦区域、清晰边缘、细线和渐变。

    这张图只用于学习加噪，不作为正式模型评测的数据集。
    """
    img = Image.new("L", (320, 320), color=128)
    draw = ImageDraw.Draw(img)
    draw.rectangle((25, 25, 140, 140), fill=55)
    draw.ellipse((180, 25, 295, 140), fill=210)
    for offset in range(0, 112, 8):
        draw.line((25 + offset, 180, 25 + offset, 290), fill=210, width=2)
    for offset in range(116):
        value = round(40 + 175 * offset / 115)
        draw.line((180 + offset, 180, 180 + offset, 290), fill=value)
    return img


def to_display_image(array):
    """仅在保存/显示时截断到 [0,1]，不修改实验中的原始数组。"""
    pixels = np.rint(np.clip(array, 0.0, 1.0) * 255).astype(np.uint8)
    return Image.fromarray(pixels)


def main():
    output = ROOT / "outputs" / "lesson_01"
    output.mkdir(parents=True, exist_ok=True)

    # ① 灰度图 → 二维浮点数组 → 亮度范围从 [0,255] 变为 [0,1]。
    image = make_clean_image()
    clean = np.asarray(image, dtype=np.float32) / 255.0
    print(f"图像形状：{clean.shape}；数据类型：{clean.dtype}")

    # ② 生成与图片同样大小的标准正态随机数：均值 0、标准差 1。
    rng = np.random.default_rng(SEED)
    standard_noise = rng.normal(0.0, 1.0, size=clean.shape).astype(np.float32)

    panels = [("Clean", image)]
    np.save(output / "clean.npy", clean)
    image.save(output / "clean.png")

    for sigma in SIGMAS:
        # ③ 把噪声标准差也换算到 [0,1] 的亮度尺度，再进行 y = x + n。
        noise = standard_noise * (sigma / 255.0)
        noisy = clean + noise

        # 三种强度共用同一份标准噪声，便于观察仅改变强度的效果。
        view = to_display_image(noisy)
        view.save(output / f"noisy_sigma_{sigma}.png")
        np.save(output / f"noisy_sigma_{sigma}.npy", noisy)
        panels.append((f"Gaussian noise: sigma = {sigma}", view))
        print(f"sigma={sigma:2d}：噪声实际标准差（0～255 尺度）={noise.std() * 255:.2f}")

    # 将四张图排成两行两列，并添加标签。
    comparison = Image.new("RGB", (680, 760), "white")
    draw = ImageDraw.Draw(comparison)
    for index, (label, panel) in enumerate(panels):
        left = 10 + (index % 2) * 340
        top = 10 + (index // 2) * 375
        draw.text((left, top + 5), label, fill="black")
        comparison.paste(panel, (left, top + 30))
    comparison.save(output / "comparison.png")
    print(f"对比图已保存：{output / 'comparison.png'}")


if __name__ == "__main__":
    main()
