// DLSS Super Resolution through NVIDIA's NGX SDK, on the Vulkan backend. Built only with
// the SDK (EN_DLSS); without it every device reports DLSS as left out of the build.

#include "internal.h"

#if defined(EN_DLSS)
#include <vulkan/vulkan.h>

#include <nvsdk_ngx_helpers.h>
#include <nvsdk_ngx_vk.h>

#include <dlfcn.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>

#if defined(EN_DLSS)

namespace en {
namespace {

// Names this program to NGX as a custom engine's project: any fixed string shaped like a
// GUID, which no one issues.
constexpr const char *project_id = "5f0c2d7e-8a41-4b9e-a36d-1c7e94b02f58";
constexpr uint32_t nvidia_vendor_id = 0x10de;

std::string describe(NVSDK_NGX_Result result) {
    return std::format("NGX result {:#x}", uint32_t(result));
}

// Where NGX writes its logs and keeps downloaded models: it must be writable, or NGX fails
// silently.
std::filesystem::path data_dir() {
    const char *cache = std::getenv("XDG_CACHE_HOME");
    const char *home = std::getenv("HOME");
    std::filesystem::path dir = cache && *cache ? std::filesystem::path(cache)
                                : home         ? std::filesystem::path(home) / ".cache"
                                               : std::filesystem::temp_directory_path();
    dir /= "earth/ngx";
    std::filesystem::create_directories(dir);
    return dir;
}

// The directory of this library, where the install puts NGX's Super Resolution library.
std::filesystem::path library_dir() {
    Dl_info info{};
    if (!dladdr(reinterpret_cast<const void *>(&library_dir), &info) || !info.dli_fname)
        return {};
    return std::filesystem::path(info.dli_fname).parent_path();
}

// What NGX is told before and at its start: the project, its data directory and where its
// feature libraries lie. Points into itself, so it stays where it is made.
struct Discovery {
    std::wstring data = data_dir().wstring();
    std::wstring libraries = library_dir().wstring();
    const wchar_t *paths[1] = {libraries.c_str()};
    NVSDK_NGX_FeatureCommonInfo common{};
    NVSDK_NGX_FeatureDiscoveryInfo info{};

    Discovery() {
        common.PathListInfo = {paths, 1};
        info.SDKVersion = NVSDK_NGX_Version_API;
        info.FeatureID = NVSDK_NGX_Feature_SuperSampling;
        info.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Project_Id;
        info.Identifier.v.ProjectDesc = {project_id, NVSDK_NGX_ENGINE_TYPE_CUSTOM, "0"};
        info.ApplicationDataPath = data.c_str();
        info.FeatureInfo = &common;
    }
    Discovery(const Discovery &) = delete;
    Discovery &operator=(const Discovery &) = delete;
};

// The Vulkan loader's entry point. slang-rhi loads the same library on its own.
PFN_vkGetInstanceProcAddr vulkan_entry() {
    static void *const library = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    return library ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(
                         dlsym(library, "vkGetInstanceProcAddr"))
                   : nullptr;
}

std::vector<std::string> extension_names(uint32_t count, const VkExtensionProperties *properties) {
    std::vector<std::string> names;
    for (uint32_t i = 0; i < count; ++i)
        names.emplace_back(properties[i].extensionName);
    return names;
}

// Whether `device` is the one slang-rhi lists as `adapter`: by the LUID where the driver
// gives one, else the UUID, as slang-rhi keys its adapters.
bool is_adapter(PFN_vkGetInstanceProcAddr entry, VkInstance instance, VkPhysicalDevice device,
                const rhi::AdapterInfo &adapter) {
    auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        entry(instance, "vkGetPhysicalDeviceProperties2"));
    VkPhysicalDeviceIDProperties ids{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &ids};
    properties2(device, &properties);
    rhi::AdapterLUID luid{};
    if (ids.deviceLUIDValid)
        std::memcpy(luid.luid, ids.deviceLUID, VK_LUID_SIZE);
    else
        std::memcpy(luid.luid, ids.deviceUUID, VK_UUID_SIZE);
    return luid == adapter.luid;
}

// The device extensions NGX needs on `adapter`. The query takes a VkPhysicalDevice, which only
// an instance gives, and slang-rhi's comes with the device: a throwaway instance finds it.
std::vector<std::string> device_extensions(const Discovery &discovery,
                                           const rhi::AdapterInfo &adapter, std::string &reason) {
    PFN_vkGetInstanceProcAddr entry = vulkan_entry();
    if (!entry) {
        reason = "the Vulkan loader libvulkan.so.1 is missing";
        return {};
    }
    auto create_instance =
        reinterpret_cast<PFN_vkCreateInstance>(entry(nullptr, "vkCreateInstance"));
    VkApplicationInfo application{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    application.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo create{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    create.pApplicationInfo = &application;
    VkInstance instance = VK_NULL_HANDLE;
    if (create_instance(&create, nullptr, &instance) != VK_SUCCESS) {
        reason = "a Vulkan instance to query NGX's extensions failed";
        return {};
    }
    auto destroy_instance =
        reinterpret_cast<PFN_vkDestroyInstance>(entry(instance, "vkDestroyInstance"));
    auto enumerate = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
        entry(instance, "vkEnumeratePhysicalDevices"));
    uint32_t count = 0;
    enumerate(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    enumerate(instance, &count, devices.data());
    std::vector<std::string> names;
    reason = "the adapter is not among the Vulkan instance's devices";
    for (VkPhysicalDevice device : devices) {
        if (!is_adapter(entry, instance, device, adapter))
            continue;
        uint32_t extension_count = 0;
        VkExtensionProperties *properties = nullptr;
        const NVSDK_NGX_Result result = NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(
            instance, device, &discovery.info, &extension_count, &properties);
        if (NVSDK_NGX_FAILED(result)) {
            reason = "NGX's device extension query failed: " + describe(result);
        } else {
            names = extension_names(extension_count, properties);
            reason.clear();
        }
        break;
    }
    destroy_instance(instance, nullptr);
    return names;
}

} // namespace

class Dlss {
  public:
    Dlss(VkDevice device, NVSDK_NGX_Parameter *capabilities)
        : device_(device), capabilities_(capabilities) {}
    Dlss(const Dlss &) = delete;
    Dlss &operator=(const Dlss &) = delete;
    ~Dlss() {
        NVSDK_NGX_VULKAN_DestroyParameters(capabilities_);
        NVSDK_NGX_VULKAN_Shutdown1(device_);
    }

    NVSDK_NGX_Parameter &capabilities() const { return *capabilities_; }

  private:
    VkDevice device_;
    NVSDK_NGX_Parameter *capabilities_;
};

void DlssDeleter::operator()(Dlss *dlss) const { delete dlss; }

void DlssRequest::prepare(rhi::DeviceDesc &desc) {
    if (desc.deviceType != rhi::DeviceType::Default && desc.deviceType != rhi::DeviceType::Vulkan) {
        reason = "DLSS here runs on Vulkan alone";
        return;
    }
    desc.deviceType = rhi::DeviceType::Vulkan;
    for (uint32_t i = 0; !desc.adapter; ++i) {
        rhi::IAdapter *adapter = rhi::getRHI()->getAdapter(rhi::DeviceType::Vulkan, i);
        if (!adapter)
            break;
        if (adapter->getInfo().vendorID == nvidia_vendor_id)
            desc.adapter = adapter;
    }
    if (!desc.adapter) {
        reason = "no NVIDIA adapter";
        return;
    }
    if (desc.adapter->getInfo().vendorID != nvidia_vendor_id) {
        reason = "EARTH_GPU names an adapter that is not NVIDIA's";
        return;
    }
    const Discovery discovery;
    uint32_t count = 0;
    VkExtensionProperties *properties = nullptr;
    const NVSDK_NGX_Result result =
        NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(&discovery.info, &count, &properties);
    if (NVSDK_NGX_FAILED(result)) {
        reason = "NGX's instance extension query failed: " + describe(result);
        return;
    }
    instance_extensions = extension_names(count, properties);
    device_extensions = en::device_extensions(discovery, desc.adapter->getInfo(), reason);
    if (!reason.empty())
        return;
    for (const std::string &name : instance_extensions)
        instance_names.push_back(name.c_str());
    for (const std::string &name : device_extensions)
        device_names.push_back(name.c_str());
    vulkan.instanceExtensionCount = uint32_t(instance_names.size());
    vulkan.instanceExtensions = instance_names.data();
    vulkan.deviceExtensionCount = uint32_t(device_names.size());
    vulkan.deviceExtensions = device_names.data();
    vulkan.next = desc.next;
    desc.next = &vulkan;
}

std::unique_ptr<Dlss, DlssDeleter> start_dlss(rhi::IDevice &device, DlssRequest &request) {
    if (!request.reason.empty())
        return {};
    rhi::DeviceNativeHandles handles;
    check(device.getNativeDeviceHandles(&handles), "getNativeDeviceHandles");
    const auto instance = reinterpret_cast<VkInstance>(handles.handles[0].value);
    const auto physical = reinterpret_cast<VkPhysicalDevice>(handles.handles[1].value);
    const auto logical = reinterpret_cast<VkDevice>(handles.handles[2].value);
    PFN_vkGetInstanceProcAddr entry = vulkan_entry();
    auto device_entry =
        reinterpret_cast<PFN_vkGetDeviceProcAddr>(entry(instance, "vkGetDeviceProcAddr"));
    const Discovery discovery;
    NVSDK_NGX_Result result = NVSDK_NGX_VULKAN_Init_with_ProjectID(
        project_id, NVSDK_NGX_ENGINE_TYPE_CUSTOM, "0", discovery.data.c_str(), instance, physical,
        logical, entry, device_entry, &discovery.common, NVSDK_NGX_Version_API);
    if (NVSDK_NGX_FAILED(result)) {
        request.reason = "NGX did not start: " + describe(result);
        return {};
    }
    NVSDK_NGX_Parameter *capabilities = nullptr;
    result = NVSDK_NGX_VULKAN_GetCapabilityParameters(&capabilities);
    if (NVSDK_NGX_FAILED(result)) {
        NVSDK_NGX_VULKAN_Shutdown1(logical);
        request.reason = "NGX's capabilities are unreadable: " + describe(result);
        return {};
    }
    std::unique_ptr<Dlss, DlssDeleter> dlss(new Dlss(logical, capabilities));
    int available = 0;
    NVSDK_NGX_Parameter_GetI(capabilities, NVSDK_NGX_Parameter_SuperSampling_Available, &available);
    if (available)
        return dlss;
    int needs_driver = 0;
    unsigned int major = 0, minor = 0;
    int init_result = 0;
    NVSDK_NGX_Parameter_GetI(capabilities, NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver,
                             &needs_driver);
    NVSDK_NGX_Parameter_GetUI(capabilities,
                              NVSDK_NGX_Parameter_SuperSampling_MinDriverVersionMajor, &major);
    NVSDK_NGX_Parameter_GetUI(capabilities,
                              NVSDK_NGX_Parameter_SuperSampling_MinDriverVersionMinor, &minor);
    NVSDK_NGX_Parameter_GetI(capabilities, NVSDK_NGX_Parameter_SuperSampling_FeatureInitResult,
                             &init_result);
    request.reason =
        needs_driver ? std::format("Super Resolution needs driver {}.{} or newer", major, minor)
                     : "Super Resolution is unavailable: " +
                           describe(NVSDK_NGX_Result(init_result));
    return {};
}

} // namespace en

#else

namespace en {

class Dlss {};

void DlssDeleter::operator()(Dlss *dlss) const { delete dlss; }

void DlssRequest::prepare(rhi::DeviceDesc &) { reason = "left out of this build"; }

std::unique_ptr<Dlss, DlssDeleter> start_dlss(rhi::IDevice &, DlssRequest &) { return {}; }

} // namespace en

#endif

void en_dlss_get_info(const en_device *device, en_dlss_info *out) {
    if (!device || !out)
        return;
    *out = {};
    out->available = device->dlss != nullptr;
    std::snprintf(out->reason, sizeof out->reason, "%s", device->dlss_reason.c_str());
}

en_status en_dlss_render_size(const en_device *device, en_dlss_quality quality,
                              uint32_t display_width, uint32_t display_height,
                              uint32_t *out_width, uint32_t *out_height) {
    return en::guard([&] {
        const auto &d = en::deref(device, "device");
        uint32_t &width = en::deref(out_width, "out_width");
        uint32_t &height = en::deref(out_height, "out_height");
        if (!d.dlss)
            en::raise(EN_ERR_UNSUPPORTED, "DLSS is not available: " + d.dlss_reason);
#if defined(EN_DLSS)
        static constexpr NVSDK_NGX_PerfQuality_Value values[] = {
            NVSDK_NGX_PerfQuality_Value_DLAA, NVSDK_NGX_PerfQuality_Value_MaxQuality,
            NVSDK_NGX_PerfQuality_Value_Balanced, NVSDK_NGX_PerfQuality_Value_MaxPerf,
            NVSDK_NGX_PerfQuality_Value_UltraPerformance};
        if (uint32_t(quality) >= std::size(values))
            en::raise(EN_ERR_INVALID_ARGUMENT, "unknown en_dlss_quality");
        unsigned int max_width = 0, max_height = 0, min_width = 0, min_height = 0;
        float sharpness = 0;
        const NVSDK_NGX_Result result = NGX_DLSS_GET_OPTIMAL_SETTINGS(
            &d.dlss->capabilities(), display_width, display_height, values[quality], &width,
            &height, &max_width, &max_height, &min_width, &min_height, &sharpness);
        if (NVSDK_NGX_FAILED(result))
            en::raise(EN_ERR_INTERNAL, "DLSS's render size query failed: " + en::describe(result));
#endif
    });
}
