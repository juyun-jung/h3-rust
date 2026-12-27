// Pillow 11.3 _webp.c _anim_encoder_new/_add/_assemble + WebPImagePlugin._save_all defaults
// (no ICC/EXIF/XMP, so no re-mux), for RGB frames.
#include <stdint.h>
#include <stddef.h>
#include <webp/encode.h>
#include <webp/mux.h>

int h3_webp_anim(const uint8_t *rgb, int n, int w, int h, int duration, float quality, uint8_t **out, size_t *out_size) {
    WebPAnimEncoderOptions o;
    if (!WebPAnimEncoderOptionsInit(&o)) return -1;
    o.anim_params.bgcolor = 0;
    o.anim_params.loop_count = 0;
    o.minimize_size = 0;
    o.kmin = 3;
    o.kmax = 5;
    o.allow_mixed = 0;
    o.verbose = 0;
    WebPPicture fr;
    if (!WebPPictureInit(&fr)) return -2;
    WebPAnimEncoder *enc = WebPAnimEncoderNew(w, h, &o);
    if (!enc) { WebPPictureFree(&fr); return -3; }
    int ts = 0, rc = 0;
    for (int k = 0; k < n && !rc; k++) {
        WebPConfig c;
        if (!WebPConfigInit(&c)) { rc = -4; break; }
        c.lossless = 0;
        c.quality = quality;
        c.alpha_quality = 100.0f;
        c.method = 0;
        if (!WebPValidateConfig(&c)) { rc = -5; break; }
        fr.width = w; fr.height = h; fr.use_argb = 1;
        if (!WebPPictureAlloc(&fr)) { rc = -6; break; }
        const uint8_t *src = rgb + (size_t)k * w * h * 3;
        for (int y = 0; y < h; ++y) {
            uint32_t *dst = fr.argb + fr.argb_stride * y;
            const uint8_t *s = src + (size_t)y * w * 3;
            for (int x = 0; x < w; ++x)
                dst[x] = (uint32_t)s[x * 3 + 2] | ((uint32_t)s[x * 3 + 1] << 8) | ((uint32_t)s[x * 3] << 16) | (0xffu << 24);
        }
        if (!WebPAnimEncoderAdd(enc, &fr, ts, &c)) { rc = -7; break; }
        ts += duration;
    }
    if (!rc) {
        if (!WebPAnimEncoderAdd(enc, NULL, ts, NULL)) rc = -9;
        else {
            WebPData d;
            WebPDataInit(&d);
            if (!WebPAnimEncoderAssemble(enc, &d)) rc = -8;
            else { *out = (uint8_t *)d.bytes; *out_size = d.size; }
        }
    }
    WebPAnimEncoderDelete(enc);
    WebPPictureFree(&fr);
    return rc;
}

void h3_webp_free(void *p) { WebPFree(p); }
