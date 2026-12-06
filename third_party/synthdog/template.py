"""
Donut
Copyright (c) 2022-present NAVER Corp.
MIT License

Modified for PILOT: besides the image, every sample records its text lines with line and word boxes
(in image pixels) and the index of the layout region they belong to. Samples are appended to
``pages.jsonl`` in the output directory; ``to_pilot.py`` turns that file into PILOT training records.
"""
import json
import os

import numpy as np
from elements import Background, Document
from PIL import Image
from synthtiger import components, layers, templates


def line_annotation(text_layer, glyphs, region):
    """Word and line boxes of a placed text layer; boxes trim 1/8 of the line height top and bottom."""
    left, top, height = text_layer.left, text_layer.top, text_layer.height
    y1, y2 = int(top + height / 8), int(top + height - height / 8)
    words, current = [], None
    for char, x, w in glyphs + [(" ", None, None)]:
        if char == " ":
            if current:
                text, x1, x2 = current
                words.append({"text": text, "box": [int(left + x1), y1, int(np.ceil(left + x2)), y2]})
            current = None
        elif current is None:
            current = [char, x, x + w]
        else:
            current = [current[0] + char, current[1], x + w]
    if not words:
        return None
    box = [words[0]["box"][0], y1, max(word["box"][2] for word in words), y2]
    return {"text": " ".join(word["text"] for word in words), "box": box, "words": words, "block": f"region_{region}"}


class SynthDoG(templates.Template):
    def __init__(self, config=None):
        super().__init__(config)
        if config is None:
            config = {}

        self.quality = config.get("quality", [50, 95])
        self.landscape = config.get("landscape", 0.5)
        self.short_size = config.get("short_size", [720, 1024])
        self.aspect_ratio = config.get("aspect_ratio", [1, 2])
        self.background = Background(config.get("background", {}))
        self.document = Document(config.get("document", {}))
        self.effect = components.Iterator(
            [
                components.Switch(components.RGB()),
                components.Switch(components.Shadow()),
                components.Switch(components.Contrast()),
                components.Switch(components.Brightness()),
                components.Switch(components.MotionBlur()),
                components.Switch(components.GaussianBlur()),
            ],
            **config.get("effect", {}),
        )

    def generate(self):
        landscape = np.random.rand() < self.landscape
        short_size = np.random.randint(self.short_size[0], self.short_size[1] + 1)
        aspect_ratio = np.random.uniform(self.aspect_ratio[0], self.aspect_ratio[1])
        long_size = int(short_size * aspect_ratio)
        size = (long_size, short_size) if landscape else (short_size, long_size)

        bg_layer = self.background.generate(size)
        paper_layer, text_layers, texts, lines = self.document.generate(size)

        document_group = layers.Group([*text_layers, paper_layer])
        document_space = np.clip(size - document_group.size, 0, None)
        document_group.left = np.random.randint(document_space[0] + 1)
        document_group.top = np.random.randint(document_space[1] + 1)

        # Text layers have moved with the document group: boxes are read from their final position.
        annotations = [line_annotation(*line) for line in lines]

        layer = layers.Group([*document_group.layers, bg_layer]).merge()
        self.effect.apply([layer])

        image = layer.output(bbox=[0, 0, *size])
        quality = np.random.randint(self.quality[0], self.quality[1] + 1)
        return {"image": image, "lines": [a for a in annotations if a], "quality": quality, "size": list(size)}

    def init_save(self, root):
        os.makedirs(os.path.join(root, "images"), exist_ok=True)

    def save(self, root, data, idx):
        image_filename = f"images/{idx:07d}.jpg"
        image = Image.fromarray(data["image"][..., :3].astype(np.uint8))
        image.save(os.path.join(root, image_filename), quality=data["quality"])

        record = {"image": image_filename, "size": data["size"], "lines": data["lines"], "fields": {}}
        with open(os.path.join(root, "pages.jsonl"), "a", encoding="utf-8") as fp:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")

    def end_save(self, root):
        pass
