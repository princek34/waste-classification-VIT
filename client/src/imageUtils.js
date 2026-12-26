/**
 * Resizes image client-side to max 512px JPEG before uploading.
 * Makes mobile uploads fast and reduces Render Free Tier bandwidth/RAM usage.
 */
export async function compressImageFile(file, maxDim = 512, quality = 0.85) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    const url = URL.createObjectURL(file);
    img.onload = () => {
      URL.revokeObjectURL(url);
      const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
      const w = Math.max(1, Math.round(img.width * scale));
      const h = Math.max(1, Math.round(img.height * scale));
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      canvas.getContext('2d').drawImage(img, 0, 0, w, h);
      canvas.toBlob(
        (blob) => {
          if (!blob) return reject(new Error('Image compression failed.'));
          const safeName = (file.name || 'capture.jpg').replace(/\.[^.]+$/, '.jpg');
          resolve(new File([blob], safeName, { type: 'image/jpeg' }));
        },
        'image/jpeg',
        quality
      );
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Unsupported or corrupted image file.'));
    };
    img.src = url;
  });
}
