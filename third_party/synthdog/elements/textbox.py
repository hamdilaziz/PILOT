"""
Donut
Copyright (c) 2022-present NAVER Corp.
MIT License

Modified for PILOT: lines break at word boundaries, characters are transliterated to ASCII,
the font can be shrunk on retries, and the horizontal position of every glyph is returned so that
word and line boxes can be computed.
"""
import numpy as np
from synthtiger import layers
from unidecode import unidecode


class TextBox:
    def __init__(self, config):
        self.fill = config.get("fill", [1, 1])

    def generate(self, size, reader, font, shrink=0):
        """Fill one text line from ``reader``.

        Returns ``(text_layer, text, glyphs, clean)``: ``glyphs`` lists ``(char, left, width)`` relative
        to the layer and ``clean`` is False when a word had to be cut because it did not fit.
        The reader is left at the first character that was not used.
        """
        width, height = size
        fill = np.random.uniform(self.fill[0], self.fill[1])
        width = np.clip(width * fill, height, width)
        height = height / 1.2 ** shrink
        font = {**font, "size": int(height)}

        char_layers, chars = [], []
        left = 0
        last_break = None  # (number of kept characters, reader index) at the latest space
        clean = True
        while True:
            start = reader.idx
            char = reader.get()
            reader.next()
            if char in "\r\n\t":
                char = " "
            if char == " ":
                last_break = (len(chars), start)
            char = unidecode(char) or " "
            char_layer = layers.TextLayer(char, **font)
            char_layer.bbox = [left, 0, *(char_layer.size * height / char_layer.height)]
            if char_layer.right > width:
                if last_break and "".join(chars[:last_break[0]]).strip():
                    char_layers, chars = char_layers[:last_break[0]], chars[:last_break[0]]
                    reader.move(last_break[1])
                else:
                    clean = False
                    reader.move(start)
                break
            char_layers.append(char_layer)
            chars.append(char)
            left = char_layer.right

        while chars and chars[-1] == " ":
            chars.pop()
            char_layers.pop()
        first = next((i for i, c in enumerate(chars) if c != " "), None)
        if first is None:
            return None, None, None, clean
        char_layers, chars = char_layers[first:], chars[first:]
        origin = char_layers[0].left
        glyphs = [(c, layer.left - origin, layer.width) for c, layer in zip(chars, char_layers)]
        text_layer = layers.Group(char_layers).merge()
        return text_layer, "".join(chars), glyphs, clean
