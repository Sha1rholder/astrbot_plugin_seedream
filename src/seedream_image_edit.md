# seedream_image_edit

Edit an existing image or create a new image based on visual references with Seedream 5.5. Always pass a nonempty `reference_images` list, even when the image is already visible in the conversation. If you cannot identify or access the source, ask the user to attach or quote it.

- `prompt`: Describe what to change and what to preserve. In the prompt, "image 1" means the first entry in `reference_images`. Required, up to 32,000 characters.
- `description`: A short caption to send with the image. Required, up to 1,000 characters.
- `reference_images`: Required, 1 to 10 distinct references in prompt order. Accepts a mix of zero-based attachment indices, absolute local image paths on the AstrBot host, and publicly accessible HTTPS image URLs.
- `background` (optional): `auto` (default), `transparent` for an alpha channel, or `opaque`.

Attachment indices start at `0`. Current message images come first, followed by quoted images. Earlier conversation images have no attachment index. If the message shows an original absolute image path, use it directly, including for quoted images without an available index.

```json
{"prompt":"Remove the background from image 1, preserving the cat and its fine fur edges","description":"Cat with a transparent background","reference_images":[0],"background":"transparent"}
```

To edit a previous Seedream output, use its archived `0.webp` absolute path or the HTTPS URL at `data[0].url` in `response.yaml`. The URL is valid for 24 hours. Use the archive path returned by the previous call. With filesystem search tools, find the intended request under `{{ARCHIVE_DIR}}` using `rg -n -i -F -g request.yaml -- 'keyword' '{{ARCHIVE_DIR}}'` and use `0.webp` from the matching directory.

Replace `42` with the archive number of the intended image.

```json
{"prompt":"把图1里的红色雨伞改成深蓝色，保留人物姿势、街景和光线","description":"换成深蓝色雨伞","reference_images":["{{ARCHIVE_DIR}}/42/0.webp"]}
```

Replace the example URL with a publicly accessible direct image link and preserve signed query parameters.

```json
{"prompt":"把图1的背景换成浅灰色，保留产品原来的颜色、大小和角度","description":"浅灰背景的产品图","reference_images":["https://example.com/images/product.png"]}
```

Mixed reference sources.

```json
{"prompt":"保留图1中产品的形状、颜色和拍摄角度，采用图2的背景构图，并参考图3的柔和侧光","description":"使用参考构图与光线的产品图","reference_images":[0,"{{ARCHIVE_DIR}}/42/0.webp","https://example.com/images/studio-lighting.png"]}
```

References must be valid JPEG, PNG or WebP images, up to 30,000,000 bytes each, with both dimensions above 14 pixels, at most 36 million pixels total and an aspect ratio between 1:16 and 16:1. Local paths must end in `.jpg`, `.jpeg`, `.png` or `.webp`. For HTTPS URLs, preserve any signed query parameters.

The tool acknowledges submission. The caption and one lossless WebP are delivered automatically if the edit succeeds.
