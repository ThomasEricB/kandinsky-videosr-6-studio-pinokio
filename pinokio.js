const profiles = [
  { profile: "full", text: "Full GPU (24 GB+)", icon: "fa-solid fa-bolt" },
  { profile: "low", text: "Low VRAM (12 GB+, one model on the GPU at a time)", icon: "fa-solid fa-feather" },
  { profile: "minimum", text: "Minimum (8 GB+, streamed from system RAM)", icon: "fa-solid fa-battery-quarter" },
  { profile: "cpu", text: "CPU only (very slow)", icon: "fa-solid fa-microchip" }
]

module.exports = {
  version: "8.0.0",
  title: "Kandinsky VideoSR 6.0 Studio",
  description: "Video upscaler (×2 / ×2.25 / ×4) by KandinskyLab that runs on your own PC instead of a 96 GB cloud GPU: memory profiles for GPUs with 24 GB, 12 GB or 8 GB of VRAM, Apple Silicon and CPU-only, with batch mode and audio kept. https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers",
  icon: "icon.png",
  menu: async (kernel, info) => {
    let installed = info.exists("app/env")
    let running = {
      install: info.running("install.js"),
      start: info.running("start.js"),
      update: info.running("update.js"),
      reset: info.running("reset.js")
    }
    if (running.install) {
      return [{
        default: true,
        icon: "fa-solid fa-plug",
        text: "Installing",
        href: "install.js",
      }]
    } else if (installed) {
      if (running.start) {
        let local = info.local("start.js")
        if (local && local.url) {
          return [{
            default: true,
            icon: "fa-solid fa-rocket",
            text: "Open Web UI",
            href: local.url,
          }, {
            icon: "fa-solid fa-terminal",
            text: "Terminal",
            href: "start.js",
          }, {
            icon: "fa-solid fa-folder-open",
            text: "Open outputs",
            href: "outputs?fs=true",
          }]
        } else {
          return [{
            default: true,
            icon: "fa-solid fa-terminal",
            text: "Terminal",
            href: "start.js",
          }]
        }
      } else if (running.update) {
        return [{
          default: true,
          icon: "fa-solid fa-terminal",
          text: "Updating",
          href: "update.js",
        }]
      } else if (running.reset) {
        return [{
          default: true,
          icon: "fa-solid fa-terminal",
          text: "Resetting",
          href: "reset.js",
        }]
      } else {
        return [{
          default: true,
          icon: "fa-solid fa-power-off",
          text: "Start",
          href: "start.js",
        }, {
          icon: "fa-solid fa-sliders",
          text: "Start with memory profile",
          menu: profiles.map((p) => ({
            icon: p.icon,
            text: p.text,
            href: "start.js",
            params: { profile: p.profile }
          }))
        }, {
          icon: "fa-solid fa-folder-open",
          text: "Open outputs",
          href: "outputs?fs=true",
        }, {
          icon: "fa-solid fa-plug",
          text: "Update",
          href: "update.js",
        }, {
          icon: "fa-solid fa-plug",
          text: "Install",
          href: "install.js",
        }, {
          icon: "fa-regular fa-circle-xmark",
          text: "Reset",
          href: "reset.js",
        }]
      }
    } else {
      return [{
        default: true,
        icon: "fa-solid fa-plug",
        text: "Install",
        href: "install.js",
      }]
    }
  }
}
