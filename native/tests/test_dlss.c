// DLSS Super Resolution's start on this host: skipped (77) where it is not available, else
// every quality's render size at 1080p and 4K, each within the display and none empty.

#include "earth_native.h"

#include <stdio.h>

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
    en_device_destroy(device);
    return failures != 0;
}
