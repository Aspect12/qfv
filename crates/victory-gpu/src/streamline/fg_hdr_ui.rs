//! HDR10 UI extraction pass for DLSS Frame Generation.
//!
//! In Series X HDR10, the title blends its SDR UI (`R8G8B8A8_UNORM`) onto the
//! linear scene in `PS_BlitUISDRToBackbuffer` using its own in-game HDR UI
//! brightness slider and LUT (`CS_BakeHDRUIColorLUT_Custom`), then tone-maps
//! and PQ-encodes to `A2B10G10R10` in `PS_BlitHDRACES`. Recomposing the raw
//! SDR UI onto generated PQ frames at a fixed `VICTORY_HDR_PAPER_WHITE` causes
//! HUD brightness pulsing whenever the title's UI nits differ from our
//! paper-white setting.
//!
//! Because we have the title's real PQ back buffer (`title_pq`), our HUD-less
//! PQ copy (`hudless_pq`), and the SDR UI's alpha channel (`ui_io.a`), this
//! compute pass recovers the title's exact premultiplied linear BT.2020 UI
//! contribution in place:
//!
//! `ui_lin = max(pq_decode(title_pq) - pq_decode(hudless_pq) * (1 - a), 0)`
//! `ui_io  = vec4(pq_encode(ui_lin / a) * a, a)`
//!
//! `victory_vk::device::composite::Composite::prepare_hdr` then composites
//! `ui_io` with `COLOR_SPACE_HDR10` (`HDR_UI_PQ`), matching the title's real
//! HUD brightness and color grading regardless of in-game HDR settings, with
//! zero extra VRAM.
//!
//! Source (glslang 16.6 on t3, `~/vb/vktools/native/bin/glslang -V
//! --target-env vulkan1.3 -S comp`):
//!
//! ```glsl
//! #version 460
//! #extension GL_EXT_samplerless_texture_functions : require
//! layout(local_size_x = 8, local_size_y = 8) in;
//! layout(set = 0, binding = 0) uniform texture2D title_pq;
//! layout(set = 0, binding = 1) uniform texture2D hudless_pq;
//! layout(set = 0, binding = 2, rgba8) uniform image2D ui_io;
//! layout(push_constant) uniform P { uvec2 size; } p;
//! const float M1 = 0.1593017578125;
//! const float M2 = 78.84375;
//! const float C1 = 0.8359375;
//! const float C2 = 18.8515625;
//! const float C3 = 18.6875;
//! vec3 pq_decode(vec3 e) {
//!     vec3 ep = pow(clamp(e, 0.0, 1.0), vec3(1.0 / M2));
//!     return pow(max(ep - C1, 0.0) / (C2 - C3 * ep), vec3(1.0 / M1));
//! }
//! vec3 pq_encode(vec3 l) {
//!     vec3 lp = pow(clamp(l, 0.0, 1.0), vec3(M1));
//!     return pow((C1 + C2 * lp) / (1.0 + C3 * lp), vec3(M2));
//! }
//! void main() {
//!     uvec2 xy = gl_GlobalInvocationID.xy;
//!     if (xy.x >= p.size.x || xy.y >= p.size.y) { return; }
//!     ivec2 ic = ivec2(xy);
//!     float a = imageLoad(ui_io, ic).a;
//!     if (a <= 0.0) { return; }
//!     vec3 t_lin = pq_decode(texelFetch(title_pq, ic, 0).rgb);
//!     vec3 h_lin = pq_decode(texelFetch(hudless_pq, ic, 0).rgb);
//!     vec3 ui_lin = max(t_lin - h_lin * (1.0 - a), vec3(0.0));
//!     vec3 straight_pq = pq_encode(ui_lin / a);
//!     imageStore(ui_io, ic, vec4(straight_pq * a, a));
//! }
//! ```

use std::sync::Arc;

use ash::vk;
use victory_vk::device::Device;

/// Push-descriptor compute pipeline for extracting the title's exact PQ UI
/// into our `R8G8B8A8_UNORM` UI ring image in place.
pub(crate) struct HdrUiPass {
    dev: Arc<Device>,
    push_set: vk::PFN_vkCmdPushDescriptorSetKHR,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    module: vk::ShaderModule,
    pipeline: vk::Pipeline,
}

impl Drop for HdrUiPass {
    fn drop(&mut self) {
        let d = &self.dev.device;
        // SAFETY: ours; destroyed once nothing in flight uses it (or on
        // partial-init failure).
        unsafe {
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_shader_module(self.module, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

impl HdrUiPass {
    pub(crate) fn new(dev: &Arc<Device>) -> Result<Self, &'static str> {
        let push = dev
            .push_desc
            .as_ref()
            .ok_or("VK_KHR_push_descriptor unavailable")?;
        let push_set = push.fp().cmd_push_descriptor_set_khr;
        let d = &dev.device;
        let mut p = Self {
            dev: dev.clone(),
            push_set,
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            module: vk::ShaderModule::null(),
            pipeline: vk::Pipeline::null(),
        };
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        // SAFETY: valid create infos; `Drop` cleans up any partial objects on
        // early return.
        unsafe {
            p.set_layout = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default()
                        .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                        .bindings(&bindings),
                    None,
                )
                .map_err(|_| "vkCreateDescriptorSetLayout failed")?;
            let sets = [p.set_layout];
            let ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(8)];
            p.layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&sets)
                        .push_constant_ranges(&ranges),
                    None,
                )
                .map_err(|_| "vkCreatePipelineLayout failed")?;
            p.module = d
                .create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(HDR_UI_EXTRACT_CS),
                    None,
                )
                .map_err(|_| "vkCreateShaderModule failed")?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(p.module)
                .name(c"main");
            let ci = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(p.layout)];
            p.pipeline = d
                .create_compute_pipelines(vk::PipelineCache::null(), &ci, None)
                .map_err(|_| "vkCreateComputePipelines failed")?[0];
        }
        Ok(p)
    }

    /// Creates a transient 2D sampled view of the title's PQ back buffer.
    pub(crate) fn title_view(&self, image: vk::Image, format: vk::Format) -> Option<vk::ImageView> {
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
        let ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1),
            )
            .push_next(&mut usage);
        // SAFETY: `image` is live for the flip's command buffer.
        unsafe { self.dev.device.create_image_view(&ci, None) }.ok()
    }

    /// Records the extraction dispatch: `title_view` (`GENERAL`),
    /// `hudless_view` (`SHADER_READ_ONLY_OPTIMAL`), `ui_view` (`GENERAL`,
    /// updated in place).
    pub(crate) fn record(
        &self,
        cb: vk::CommandBuffer,
        title_view: vk::ImageView,
        hudless_view: vk::ImageView,
        ui_view: vk::ImageView,
        extent: [u32; 2],
    ) {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let d = &self.dev.device;
        let before = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::ALL_COMMANDS)
            .src_access_mask(A::MEMORY_WRITE)
            .dst_stage_mask(S::COMPUTE_SHADER)
            .dst_access_mask(
                A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE,
            )];
        let after = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::COMPUTE_SHADER)
            .src_access_mask(A::SHADER_STORAGE_WRITE)
            .dst_stage_mask(S::ALL_COMMANDS)
            .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
        let title_info = [vk::DescriptorImageInfo::default()
            .image_view(title_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let hudless_info = [vk::DescriptorImageInfo::default()
            .image_view(hudless_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let ui_info = [vk::DescriptorImageInfo::default()
            .image_view(ui_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&title_info),
            vk::WriteDescriptorSet::default()
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&hudless_info),
            vk::WriteDescriptorSet::default()
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&ui_info),
        ];
        let mut push = [0u8; 8];
        push[..4].copy_from_slice(&extent[0].to_le_bytes());
        push[4..8].copy_from_slice(&extent[1].to_le_bytes());
        // SAFETY: `cb` is recording outside a pass; all views are live in the
        // layouts stated above; `push_set` is valid for this device.
        unsafe {
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&before));
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            (self.push_set)(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                writes.len() as u32,
                writes.as_ptr(),
            );
            d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            d.cmd_dispatch(cb, extent[0].div_ceil(8), extent[1].div_ceil(8), 1);
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&after));
        }
    }
}

/// RAII guard for a transient `vk::ImageView` until it is handed off to the
/// submitter's retire queue.
pub(crate) struct ViewGuard {
    dev: Arc<Device>,
    pub(crate) view: vk::ImageView,
}

impl ViewGuard {
    pub(crate) fn new(dev: Arc<Device>, view: vk::ImageView) -> Self {
        Self { dev, view }
    }

    pub(crate) fn take(mut self) -> (Arc<Device>, vk::ImageView) {
        let v = std::mem::replace(&mut self.view, vk::ImageView::null());
        (self.dev.clone(), v)
    }
}

impl Drop for ViewGuard {
    fn drop(&mut self) {
        if self.view != vk::ImageView::null() {
            // SAFETY: never handed off to a submitted command buffer.
            unsafe { self.dev.device.destroy_image_view(self.view, None) };
        }
    }
}

/// Compiled SPIR-V (`glslang -V --target-env vulkan1.3 -S comp`).
#[rustfmt::skip]
const HDR_UI_EXTRACT_CS: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x000000a9, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x000a000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x00000048, 0x00000052, 0x0000006f,
    0x0000007e, 0x00000086, 0x00060010, 0x00000004, 0x00000011, 0x00000008, 0x00000008, 0x00000001,
    0x00030003, 0x00000002, 0x000001cc, 0x000b0004, 0x455f4c47, 0x735f5458, 0x6c706d61, 0x656c7265,
    0x745f7373, 0x75747865, 0x665f6572, 0x74636e75, 0x736e6f69, 0x00000000, 0x00040005, 0x00000004,
    0x6e69616d, 0x00000000, 0x00060005, 0x0000000b, 0x645f7170, 0x646f6365, 0x66762865, 0x00003b33,
    0x00030005, 0x0000000a, 0x00000065, 0x00060005, 0x0000000e, 0x655f7170, 0x646f636e, 0x66762865,
    0x00003b33, 0x00030005, 0x0000000d, 0x0000006c, 0x00030005, 0x00000010, 0x00007065, 0x00030005,
    0x0000002c, 0x0000706c, 0x00030005, 0x00000045, 0x00007978, 0x00080005, 0x00000048, 0x475f6c67,
    0x61626f6c, 0x766e496c, 0x7461636f, 0x496e6f69, 0x00000044, 0x00030005, 0x00000050, 0x00000050,
    0x00050006, 0x00000050, 0x00000000, 0x657a6973, 0x00000000, 0x00030005, 0x00000052, 0x00000070,
    0x00030005, 0x00000068, 0x00006369, 0x00030005, 0x0000006c, 0x00000061, 0x00040005, 0x0000006f,
    0x695f6975, 0x0000006f, 0x00040005, 0x0000007b, 0x696c5f74, 0x0000006e, 0x00050005, 0x0000007e,
    0x6c746974, 0x71705f65, 0x00000000, 0x00040005, 0x00000082, 0x61726170, 0x0000006d, 0x00040005,
    0x00000085, 0x696c5f68, 0x0000006e, 0x00050005, 0x00000086, 0x6c647568, 0x5f737365, 0x00007170,
    0x00040005, 0x0000008a, 0x61726170, 0x0000006d, 0x00040005, 0x0000008d, 0x6c5f6975, 0x00006e69,
    0x00050005, 0x00000096, 0x61727473, 0x74686769, 0x0071705f, 0x00040005, 0x0000009b, 0x61726170,
    0x0000006d, 0x00040047, 0x00000048, 0x0000000b, 0x0000001c, 0x00030047, 0x00000050, 0x00000002,
    0x00050048, 0x00000050, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x0000006f, 0x00000021,
    0x00000002, 0x00040047, 0x0000006f, 0x00000022, 0x00000000, 0x00040047, 0x0000007e, 0x00000021,
    0x00000000, 0x00040047, 0x0000007e, 0x00000022, 0x00000000, 0x00040047, 0x00000086, 0x00000021,
    0x00000001, 0x00040047, 0x00000086, 0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006,
    0x00000003, 0x00040020, 0x00000008, 0x00000007, 0x00000007, 0x00040021, 0x00000009, 0x00000007,
    0x00000008, 0x0004002b, 0x00000006, 0x00000012, 0x00000000, 0x0004002b, 0x00000006, 0x00000013,
    0x3f800000, 0x0004002b, 0x00000006, 0x00000017, 0x3c4fcdac, 0x0006002c, 0x00000007, 0x00000018,
    0x00000017, 0x00000017, 0x00000017, 0x0004002b, 0x00000006, 0x0000001b, 0x3f560000, 0x0004002b,
    0x00000006, 0x00000020, 0x4196d000, 0x0004002b, 0x00000006, 0x00000021, 0x41958000, 0x0004002b,
    0x00000006, 0x00000027, 0x40c8e06b, 0x0006002c, 0x00000007, 0x00000028, 0x00000027, 0x00000027,
    0x00000027, 0x0004002b, 0x00000006, 0x00000031, 0x3e232000, 0x0006002c, 0x00000007, 0x00000032,
    0x00000031, 0x00000031, 0x00000031, 0x0004002b, 0x00000006, 0x0000003d, 0x429db000, 0x0006002c,
    0x00000007, 0x0000003e, 0x0000003d, 0x0000003d, 0x0000003d, 0x00040015, 0x00000042, 0x00000020,
    0x00000000, 0x00040017, 0x00000043, 0x00000042, 0x00000002, 0x00040020, 0x00000044, 0x00000007,
    0x00000043, 0x00040017, 0x00000046, 0x00000042, 0x00000003, 0x00040020, 0x00000047, 0x00000001,
    0x00000046, 0x0004003b, 0x00000047, 0x00000048, 0x00000001, 0x00020014, 0x0000004b, 0x0004002b,
    0x00000042, 0x0000004c, 0x00000000, 0x00040020, 0x0000004d, 0x00000007, 0x00000042, 0x0003001e,
    0x00000050, 0x00000043, 0x00040020, 0x00000051, 0x00000009, 0x00000050, 0x0004003b, 0x00000051,
    0x00000052, 0x00000009, 0x00040015, 0x00000053, 0x00000020, 0x00000001, 0x0004002b, 0x00000053,
    0x00000054, 0x00000000, 0x00040020, 0x00000055, 0x00000009, 0x00000042, 0x0004002b, 0x00000042,
    0x0000005c, 0x00000001, 0x00040017, 0x00000066, 0x00000053, 0x00000002, 0x00040020, 0x00000067,
    0x00000007, 0x00000066, 0x00040020, 0x0000006b, 0x00000007, 0x00000006, 0x00090019, 0x0000006d,
    0x00000006, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000002, 0x00000004, 0x00040020,
    0x0000006e, 0x00000000, 0x0000006d, 0x0004003b, 0x0000006e, 0x0000006f, 0x00000000, 0x00040017,
    0x00000072, 0x00000006, 0x00000004, 0x0004002b, 0x00000042, 0x00000074, 0x00000003, 0x00090019,
    0x0000007c, 0x00000006, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000,
    0x00040020, 0x0000007d, 0x00000000, 0x0000007c, 0x0004003b, 0x0000007d, 0x0000007e, 0x00000000,
    0x0004003b, 0x0000007d, 0x00000086, 0x00000000, 0x0006002c, 0x00000007, 0x00000094, 0x00000012,
    0x00000012, 0x00000012, 0x0004002b, 0x00000042, 0x000000a7, 0x00000008, 0x0006002c, 0x00000046,
    0x000000a8, 0x000000a7, 0x000000a7, 0x0000005c, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000044, 0x00000045, 0x00000007, 0x0004003b,
    0x00000067, 0x00000068, 0x00000007, 0x0004003b, 0x0000006b, 0x0000006c, 0x00000007, 0x0004003b,
    0x00000008, 0x0000007b, 0x00000007, 0x0004003b, 0x00000008, 0x00000082, 0x00000007, 0x0004003b,
    0x00000008, 0x00000085, 0x00000007, 0x0004003b, 0x00000008, 0x0000008a, 0x00000007, 0x0004003b,
    0x00000008, 0x0000008d, 0x00000007, 0x0004003b, 0x00000008, 0x00000096, 0x00000007, 0x0004003b,
    0x00000008, 0x0000009b, 0x00000007, 0x0004003d, 0x00000046, 0x00000049, 0x00000048, 0x0007004f,
    0x00000043, 0x0000004a, 0x00000049, 0x00000049, 0x00000000, 0x00000001, 0x0003003e, 0x00000045,
    0x0000004a, 0x00050041, 0x0000004d, 0x0000004e, 0x00000045, 0x0000004c, 0x0004003d, 0x00000042,
    0x0000004f, 0x0000004e, 0x00060041, 0x00000055, 0x00000056, 0x00000052, 0x00000054, 0x0000004c,
    0x0004003d, 0x00000042, 0x00000057, 0x00000056, 0x000500ae, 0x0000004b, 0x00000058, 0x0000004f,
    0x00000057, 0x000400a8, 0x0000004b, 0x00000059, 0x00000058, 0x000300f7, 0x0000005b, 0x00000000,
    0x000400fa, 0x00000059, 0x0000005a, 0x0000005b, 0x000200f8, 0x0000005a, 0x00050041, 0x0000004d,
    0x0000005d, 0x00000045, 0x0000005c, 0x0004003d, 0x00000042, 0x0000005e, 0x0000005d, 0x00060041,
    0x00000055, 0x0000005f, 0x00000052, 0x00000054, 0x0000005c, 0x0004003d, 0x00000042, 0x00000060,
    0x0000005f, 0x000500ae, 0x0000004b, 0x00000061, 0x0000005e, 0x00000060, 0x000200f9, 0x0000005b,
    0x000200f8, 0x0000005b, 0x000700f5, 0x0000004b, 0x00000062, 0x00000058, 0x00000005, 0x00000061,
    0x0000005a, 0x000300f7, 0x00000064, 0x00000000, 0x000400fa, 0x00000062, 0x00000063, 0x00000064,
    0x000200f8, 0x00000063, 0x000100fd, 0x000200f8, 0x00000064, 0x0004003d, 0x00000043, 0x00000069,
    0x00000045, 0x0004007c, 0x00000066, 0x0000006a, 0x00000069, 0x0003003e, 0x00000068, 0x0000006a,
    0x0004003d, 0x0000006d, 0x00000070, 0x0000006f, 0x0004003d, 0x00000066, 0x00000071, 0x00000068,
    0x00050062, 0x00000072, 0x00000073, 0x00000070, 0x00000071, 0x00050051, 0x00000006, 0x00000075,
    0x00000073, 0x00000003, 0x0003003e, 0x0000006c, 0x00000075, 0x0004003d, 0x00000006, 0x00000076,
    0x0000006c, 0x000500bc, 0x0000004b, 0x00000077, 0x00000076, 0x00000012, 0x000300f7, 0x00000079,
    0x00000000, 0x000400fa, 0x00000077, 0x00000078, 0x00000079, 0x000200f8, 0x00000078, 0x000100fd,
    0x000200f8, 0x00000079, 0x0004003d, 0x0000007c, 0x0000007f, 0x0000007e, 0x0004003d, 0x00000066,
    0x00000080, 0x00000068, 0x0007005f, 0x00000072, 0x00000081, 0x0000007f, 0x00000080, 0x00000002,
    0x00000054, 0x0008004f, 0x00000007, 0x00000083, 0x00000081, 0x00000081, 0x00000000, 0x00000001,
    0x00000002, 0x0003003e, 0x00000082, 0x00000083, 0x00050039, 0x00000007, 0x00000084, 0x0000000b,
    0x00000082, 0x0003003e, 0x0000007b, 0x00000084, 0x0004003d, 0x0000007c, 0x00000087, 0x00000086,
    0x0004003d, 0x00000066, 0x00000088, 0x00000068, 0x0007005f, 0x00000072, 0x00000089, 0x00000087,
    0x00000088, 0x00000002, 0x00000054, 0x0008004f, 0x00000007, 0x0000008b, 0x00000089, 0x00000089,
    0x00000000, 0x00000001, 0x00000002, 0x0003003e, 0x0000008a, 0x0000008b, 0x00050039, 0x00000007,
    0x0000008c, 0x0000000b, 0x0000008a, 0x0003003e, 0x00000085, 0x0000008c, 0x0004003d, 0x00000007,
    0x0000008e, 0x0000007b, 0x0004003d, 0x00000007, 0x0000008f, 0x00000085, 0x0004003d, 0x00000006,
    0x00000090, 0x0000006c, 0x00050083, 0x00000006, 0x00000091, 0x00000013, 0x00000090, 0x0005008e,
    0x00000007, 0x00000092, 0x0000008f, 0x00000091, 0x00050083, 0x00000007, 0x00000093, 0x0000008e,
    0x00000092, 0x0007000c, 0x00000007, 0x00000095, 0x00000001, 0x00000028, 0x00000093, 0x00000094,
    0x0003003e, 0x0000008d, 0x00000095, 0x0004003d, 0x00000007, 0x00000097, 0x0000008d, 0x0004003d,
    0x00000006, 0x00000098, 0x0000006c, 0x00060050, 0x00000007, 0x00000099, 0x00000098, 0x00000098,
    0x00000098, 0x00050088, 0x00000007, 0x0000009a, 0x00000097, 0x00000099, 0x0003003e, 0x0000009b,
    0x0000009a, 0x00050039, 0x00000007, 0x0000009c, 0x0000000e, 0x0000009b, 0x0003003e, 0x00000096,
    0x0000009c, 0x0004003d, 0x0000006d, 0x0000009d, 0x0000006f, 0x0004003d, 0x00000066, 0x0000009e,
    0x00000068, 0x0004003d, 0x00000007, 0x0000009f, 0x00000096, 0x0004003d, 0x00000006, 0x000000a0,
    0x0000006c, 0x0005008e, 0x00000007, 0x000000a1, 0x0000009f, 0x000000a0, 0x0004003d, 0x00000006,
    0x000000a2, 0x0000006c, 0x00050051, 0x00000006, 0x000000a3, 0x000000a1, 0x00000000, 0x00050051,
    0x00000006, 0x000000a4, 0x000000a1, 0x00000001, 0x00050051, 0x00000006, 0x000000a5, 0x000000a1,
    0x00000002, 0x00070050, 0x00000072, 0x000000a6, 0x000000a3, 0x000000a4, 0x000000a5, 0x000000a2,
    0x00040063, 0x0000009d, 0x0000009e, 0x000000a6, 0x000100fd, 0x00010038, 0x00050036, 0x00000007,
    0x0000000b, 0x00000000, 0x00000009, 0x00030037, 0x00000008, 0x0000000a, 0x000200f8, 0x0000000c,
    0x0004003b, 0x00000008, 0x00000010, 0x00000007, 0x0004003d, 0x00000007, 0x00000011, 0x0000000a,
    0x00060050, 0x00000007, 0x00000014, 0x00000012, 0x00000012, 0x00000012, 0x00060050, 0x00000007,
    0x00000015, 0x00000013, 0x00000013, 0x00000013, 0x0008000c, 0x00000007, 0x00000016, 0x00000001,
    0x0000002b, 0x00000011, 0x00000014, 0x00000015, 0x0007000c, 0x00000007, 0x00000019, 0x00000001,
    0x0000001a, 0x00000016, 0x00000018, 0x0003003e, 0x00000010, 0x00000019, 0x0004003d, 0x00000007,
    0x0000001a, 0x00000010, 0x00060050, 0x00000007, 0x0000001c, 0x0000001b, 0x0000001b, 0x0000001b,
    0x00050083, 0x00000007, 0x0000001d, 0x0000001a, 0x0000001c, 0x00060050, 0x00000007, 0x0000001e,
    0x00000012, 0x00000012, 0x00000012, 0x0007000c, 0x00000007, 0x0000001f, 0x00000001, 0x00000028,
    0x0000001d, 0x0000001e, 0x0004003d, 0x00000007, 0x00000022, 0x00000010, 0x0005008e, 0x00000007,
    0x00000023, 0x00000022, 0x00000021, 0x00060050, 0x00000007, 0x00000024, 0x00000020, 0x00000020,
    0x00000020, 0x00050083, 0x00000007, 0x00000025, 0x00000024, 0x00000023, 0x00050088, 0x00000007,
    0x00000026, 0x0000001f, 0x00000025, 0x0007000c, 0x00000007, 0x00000029, 0x00000001, 0x0000001a,
    0x00000026, 0x00000028, 0x000200fe, 0x00000029, 0x00010038, 0x00050036, 0x00000007, 0x0000000e,
    0x00000000, 0x00000009, 0x00030037, 0x00000008, 0x0000000d, 0x000200f8, 0x0000000f, 0x0004003b,
    0x00000008, 0x0000002c, 0x00000007, 0x0004003d, 0x00000007, 0x0000002d, 0x0000000d, 0x00060050,
    0x00000007, 0x0000002e, 0x00000012, 0x00000012, 0x00000012, 0x00060050, 0x00000007, 0x0000002f,
    0x00000013, 0x00000013, 0x00000013, 0x0008000c, 0x00000007, 0x00000030, 0x00000001, 0x0000002b,
    0x0000002d, 0x0000002e, 0x0000002f, 0x0007000c, 0x00000007, 0x00000033, 0x00000001, 0x0000001a,
    0x00000030, 0x00000032, 0x0003003e, 0x0000002c, 0x00000033, 0x0004003d, 0x00000007, 0x00000034,
    0x0000002c, 0x0005008e, 0x00000007, 0x00000035, 0x00000034, 0x00000020, 0x00060050, 0x00000007,
    0x00000036, 0x0000001b, 0x0000001b, 0x0000001b, 0x00050081, 0x00000007, 0x00000037, 0x00000036,
    0x00000035, 0x0004003d, 0x00000007, 0x00000038, 0x0000002c, 0x0005008e, 0x00000007, 0x00000039,
    0x00000038, 0x00000021, 0x00060050, 0x00000007, 0x0000003a, 0x00000013, 0x00000013, 0x00000013,
    0x00050081, 0x00000007, 0x0000003b, 0x0000003a, 0x00000039, 0x00050088, 0x00000007, 0x0000003c,
    0x00000037, 0x0000003b, 0x0007000c, 0x00000007, 0x0000003f, 0x00000001, 0x0000001a, 0x0000003c,
    0x0000003e, 0x000200fe, 0x0000003f, 0x00010038,
];
