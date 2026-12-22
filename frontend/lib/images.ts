/** Above either limit the server refuses the picture (MAX_UPLOAD_MB, MAX_IMAGE_MEGAPIXELS). */
const MAX_BYTES = 9 * 1024 * 1024;
const MAX_PIXELS = 48_000_000;
/** The models look at 384 px, so nothing useful is lost at this size. */
const SHRUNK_SIDE = 2048;

/** Returns the picture as it is, or a smaller JPEG copy when it is too large to upload. */
export async function fitForUpload(file: File): Promise<File> {
  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch {
    // The browser cannot open it; the server may, or will say why not.
    if (file.size > MAX_BYTES) throw new Error("Ảnh quá lớn hoặc không đọc được. Hãy thử ảnh JPG hay PNG dưới 9 MB.");
    return file;
  }
  try {
    if (file.size <= MAX_BYTES && bitmap.width * bitmap.height <= MAX_PIXELS) return file;
    const scale = Math.min(1, SHRUNK_SIDE / Math.max(bitmap.width, bitmap.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(bitmap.width * scale);
    canvas.height = Math.round(bitmap.height * scale);
    canvas.getContext("2d")?.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
    if (!blob) throw new Error("Không thu nhỏ được ảnh. Hãy thử ảnh dưới 9 MB.");
    return new File([blob], file.name.replace(/\.\w+$/, "") + ".jpg", { type: "image/jpeg" });
  } finally {
    bitmap.close();
  }
}
