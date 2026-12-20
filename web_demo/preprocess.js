/* Image preprocessing shared by index.html and check.html.
   Same result as the training code: load_image() (EXIF rotation, RGB) + torchvision Resize((224, 224)). */
// Resize to 224×224 exactly like the training code: torchvision Resize((224, 224)) on a PIL image,
// i.e. Pillow's BILINEAR resize (squash, no crop). The browser decodes the JPEG to the same pixels as
// Pillow and applies the EXIF rotation like ImageOps.exif_transpose; the resize below is a port of Pillow.
// Exact port of Pillow's Image.resize(size, BILINEAR) for 8-bit RGB, which torchvision's
// Resize((224, 224)) calls on a PIL image: a triangle filter widened by the scale (antialiasing),
// the two passes in Pillow's order, fixed-point weights with 22 fraction bits, uint8 in between.
function pilCoeffs(inSize, outSize) {
  const scale = inSize / outSize, filterscale = Math.max(scale, 1), support = filterscale;
  const bounds = [], kk = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale, ss = 1 / filterscale;
    let xmin = Math.trunc(center - support + 0.5); if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5); if (xmax > inSize) xmax = inSize; xmax -= xmin;
    const k = new Float64Array(xmax); let ww = 0;
    for (let x = 0; x < xmax; x++) { const t = Math.abs((x + xmin - center + 0.5) * ss); const w = t < 1 ? 1 - t : 0; k[x] = w; ww += w; }
    const ki = new Float64Array(xmax);
    for (let x = 0; x < xmax; x++) { const v = ww !== 0 ? k[x] / ww : k[x]; ki[x] = v < 0 ? Math.trunc(-0.5 + v * 4194304) : Math.trunc(0.5 + v * 4194304); }
    bounds.push([xmin, xmax]); kk.push(ki);
  }
  return [bounds, kk];
}
const clip8 = v => { v = Math.floor(v / 4194304); return v < 0 ? 0 : v > 255 ? 255 : v; };
function pass(src, stride, w, h, ow, horizontal, off) {  // one 1-D pass over RGB(A) bytes -> RGB bytes
  const [bnd, kk] = pilCoeffs(horizontal ? w : h, ow);
  const oW = horizontal ? ow : w, oH = horizontal ? h : ow, out = new Uint8Array(oW * oH * 3);
  for (let y = 0; y < oH; y++) for (let x = 0; x < oW; x++) {
    const [m, n] = bnd[horizontal ? x : y], k = kk[horizontal ? x : y];
    let r = 2097152, g = 2097152, b = 2097152;
    for (let t = 0; t < n; t++) {
      const i = horizontal ? stride * (y * w + m + t) : stride * ((m + t) * w + x);
      r += src[i] * k[t]; g += src[i + 1] * k[t]; b += src[i + 2] * k[t];
    }
    const o = 3 * (y * oW + x); out[o] = clip8(r); out[o + 1] = clip8(g); out[o + 2] = clip8(b);
  }
  return out;
}
function pilResizeRGB(src, w, h, ow, oh) {   // src: RGBA bytes from getImageData; returns RGB bytes ow x oh
  // Pillow does the vertical pass first only when height shrinks by more than twice as much as width
  const horizontalFirst = !((h - oh) > 0 && (h - oh) > (w - ow) * 2);
  if (horizontalFirst) { const t = pass(src, 4, w, h, ow, true); return pass(t, 3, ow, h, oh, false); }
  const t = pass(src, 4, w, h, oh, false); return pass(t, 3, w, oh, ow, true);
}

// Decode the photo the way Pillow does: EXIF rotation applied, colour profile IGNORED (Pillow does not
// convert ICC profiles, and the test set was converted without them). An <img> would convert an iPhone's
// Display P3 colours to sRGB, which changes pixels by up to ~70/255.
async function decode(file) {
  try {
    const bm = await createImageBitmap(file, { imageOrientation: "from-image", colorSpaceConversion: "none" });
    return { src: bm, w: bm.width, h: bm.height, raw: true };
  } catch (e) {                                     // very old browsers: fall back to <img>
    const img = new Image(); img.src = URL.createObjectURL(file); await img.decode();
    return { src: img, w: img.naturalWidth, h: img.naturalHeight, raw: false };
  }
}


// decode + resize -> RGB bytes (size x size x 3), the exact input the model saw in training
async function preprocessRGB(file, size) {
  const pic = await decode(file);
  const full = document.createElement("canvas"); full.width = pic.w; full.height = pic.h;
  const fg = full.getContext("2d"); fg.drawImage(pic.src, 0, 0);
  const rgb = pilResizeRGB(fg.getImageData(0, 0, pic.w, pic.h).data, pic.w, pic.h, size, size);
  if (!pic.raw) URL.revokeObjectURL(pic.src.src);
  return { rgb, raw: pic.raw };
}
