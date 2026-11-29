"""Prepare an opaque image for preview, CLIP and OCR."""
from PIL import Image


def on_white(image: Image.Image) -> Image.Image:
    if "A" not in image.getbands() and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    return rgb


def figure_preview(image: Image.Image) -> Image.Image:
    preview = on_white(image)
    preview.thumbnail((1600, 1600))
    return preview
