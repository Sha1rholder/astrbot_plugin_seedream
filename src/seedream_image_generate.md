# seedream_image_generate

Generate an image from text with Seedream 5.5. For a request to change an existing image or use a reference image, call `seedream_image_edit`.

- `prompt`: Describe the subject, composition, style and constraints. Specify the aspect ratio and intended use in the prompt. Resolution defaults to 2K. Required, up to 32,000 characters.
- `description`: A short caption to send with the image. Required, up to 1,000 characters.
- `background` (optional): `auto` (default), `transparent` for an alpha channel, or `opaque`.

```json
{"prompt":"A watercolor cat by a window, landscape composition, 16:9 aspect ratio","description":"Watercolor cat by a window"}
```

```json
{"prompt":"一只橘猫趴在雨天的窗台上，窗外是模糊的城市灯光，温暖的水彩风格，横向16:9构图","description":"雨天窗台上的橘猫"}
```

The tool acknowledges submission. The caption and one lossless WebP are delivered automatically if generation succeeds.
