// DLSS Super Resolution on this host: skipped (77) where it is not available, else every
// quality's render size at 1080p and 4K, each within the display and none empty; then a
// Balanced feature at 1080p upscales a constant grey sky twice, the second evaluation
// raising any failure of the first, into a constant image of that grey.

#include "earth_native.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float half_to_float(uint16_t half) {
    const uint32_t sign = half >> 15, exponent = (half >> 10) & 0x1f, mantissa = half & 0x3ff;
    const float magnitude = exponent == 0    ? ldexpf((float)mantissa, -24)
                            : exponent == 31 ? INFINITY
                                             : ldexpf((float)(mantissa | 0x400), (int)exponent - 25);
    return sign ? -magnitude : magnitude;
}

static en_texture *texture(en_device *device, en_format format, uint32_t width, uint32_t height,
                           uint32_t usage, const void *fill, uint32_t texel_size) {
    const en_texture_desc desc = {EN_TEXTURE_2D, format, width, height, 1, usage, "test dlss"};
    en_texture *out = NULL;
    if (en_texture_create(device, &desc, &out) != EN_OK) {
        fprintf(stderr, "en_texture_create: %s\n", en_last_error());
        exit(1);
    }
    if (fill) {
        unsigned char *texels = malloc((size_t)width * height * texel_size);
        for (size_t i = 0; i < (size_t)width * height; ++i)
            memcpy(texels + i * texel_size, fill, texel_size);
        const en_texture_region region = {0, 0, 0, width, height, 1};
        if (en_texture_upload(device, out, &region, texels, (uint64_t)width * texel_size) != EN_OK) {
            fprintf(stderr, "en_texture_upload: %s\n", en_last_error());
            exit(1);
        }
        free(texels);
    }
    return out;
}

// A Balanced feature at 1080p over a constant input: the number of failures.
static int upscale(en_device *device) {
    const uint32_t display[2] = {1920, 1080};
    uint32_t render[2];
    if (en_dlss_render_size(device, EN_DLSS_BALANCED, display[0], display[1], &render[0],
                            &render[1]) != EN_OK)
        return 1;
    const en_dlss_feature_desc desc = {EN_DLSS_BALANCED, EN_DLSS_PRESET_DEFAULT, render[0],
                                       render[1], display[0], display[1]};
    en_dlss_feature *feature = NULL;
    if (en_dlss_feature_create(device, &desc, &feature) != EN_OK) {
        fprintf(stderr, "en_dlss_feature_create: %s\n", en_last_error());
        return 1;
    }
    const uint32_t read = EN_TEXTURE_SHADER_RESOURCE | EN_TEXTURE_COPY_DESTINATION;
    const uint16_t grey[4] = {0x3800, 0x3800, 0x3800, 0x3c00}; // 0.5, 0.5, 0.5, 1 as halves
    const float zero[2] = {0, 0}, one = 1;
    en_texture *color = texture(device, EN_FORMAT_RGBA16_FLOAT, render[0], render[1], read, grey, 8);
    en_texture *depth = texture(device, EN_FORMAT_R32_FLOAT, render[0], render[1], read, zero, 4);
    en_texture *motion = texture(device, EN_FORMAT_RG16_FLOAT, render[0], render[1], read, zero, 4);
    en_texture *exposure = texture(device, EN_FORMAT_R32_FLOAT, 1, 1, read, &one, 4);
    en_texture *output = texture(device, EN_FORMAT_RGBA16_FLOAT, display[0], display[1],
                                 EN_TEXTURE_UNORDERED_ACCESS | EN_TEXTURE_COPY_SOURCE |
                                     EN_TEXTURE_COPY_DESTINATION,
                                 NULL, 8);
    int failures = 0;
    for (int frame = 0; frame < 2; ++frame) {
        const en_dlss_inputs inputs = {color, depth, motion, exposure, output, 0.25f, -0.25f,
                                       frame == 0};
        en_cmd *cmd = NULL;
        if (en_cmd_begin(device, &cmd) != EN_OK || en_cmd_dlss(cmd, feature, &inputs) != EN_OK ||
            en_cmd_submit(cmd, NULL, 0) != EN_OK) {
            fprintf(stderr, "frame %d: %s\n", frame, en_last_error());
            ++failures;
        }
    }
    en_device_wait_idle(device);
    uint16_t *upscaled = malloc((size_t)display[0] * display[1] * 8);
    if (en_texture_read(device, output, 0, upscaled, (size_t)display[0] * display[1] * 8) != EN_OK) {
        fprintf(stderr, "en_texture_read: %s\n", en_last_error());
        ++failures;
    } else {
        float least = INFINITY, most = -INFINITY;
        for (size_t i = 0; i < (size_t)display[0] * display[1]; ++i) {
            const float value = half_to_float(upscaled[4 * i]);
            least = fminf(least, value);
            most = fmaxf(most, value);
        }
        printf("upscaled %ux%u -> %ux%u: red from %g to %g\n", render[0], render[1], display[0],
               display[1], least, most);
        if (!(fabsf(least - 0.5f) < 0.01f && fabsf(most - 0.5f) < 0.01f))
            ++failures;
    }
    free(upscaled);
    en_texture_destroy(output);
    en_texture_destroy(exposure);
    en_texture_destroy(motion);
    en_texture_destroy(depth);
    en_texture_destroy(color);
    en_dlss_feature_destroy(feature);
    return failures;
}

int main(void) {
    en_device_desc desc = {EN_BACKEND_DEFAULT, 1, NULL, 0, NULL, 1};
    en_device *device = NULL;
    if (en_device_create(&desc, &device) != EN_OK) {
        fprintf(stderr, "en_device_create: %s\n", en_last_error());
        return 1;
    }
    en_device_info info;
    en_device_get_info(device, &info);
    en_dlss_info dlss;
    en_dlss_get_info(device, &dlss);
    printf("adapter: %s\nDLSS: %s%s\n", info.adapter_name,
           dlss.available ? "available" : "unavailable: ", dlss.reason);
    if (!dlss.available) {
        en_device_destroy(device);
        return 77;
    }
    static const char *const names[] = {"DLAA", "Quality", "Balanced", "Performance",
                                        "Ultra Performance"};
    static const uint32_t displays[][2] = {{1920, 1080}, {3840, 2160}};
    int failures = 0;
    for (int d = 0; d < 2; ++d) {
        for (int q = EN_DLSS_DLAA; q <= EN_DLSS_ULTRA_PERFORMANCE; ++q) {
            uint32_t width = 0, height = 0;
            if (en_dlss_render_size(device, (en_dlss_quality)q, displays[d][0], displays[d][1],
                                    &width, &height) != EN_OK) {
                fprintf(stderr, "en_dlss_render_size: %s\n", en_last_error());
                ++failures;
                continue;
            }
            printf("%ux%u %s: %ux%u\n", displays[d][0], displays[d][1], names[q], width, height);
            if (width == 0 || height == 0 || width > displays[d][0] || height > displays[d][1])
                ++failures;
        }
    }
    failures += upscale(device);
    en_device_destroy(device);
    return failures != 0;
}
