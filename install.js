module.exports = {
  requires: {
    bundle: "ai"
  },
  run: [
    // Intel Macs have no PyTorch >= 2.10 wheels. Fail early with a readable message.
    {
      when: "{{platform === 'darwin' && arch !== 'arm64'}}",
      method: "shell.run",
      params: {
        message: "printf \"Error%s\\n\" \": Intel Macs are not supported (PyTorch 2.10+ has no x86_64 macOS build).\""
      }
    },
    // The official demo Space: its Gradio UI and the two example clips.
    {
      when: "{{!exists('app')}}",
      method: "shell.run",
      params: {
        message: [
          "git clone https://huggingface.co/spaces/kandinskylab/Kandinsky-6.0-VSR-Demo app"
        ]
      }
    },
    // The example clips and the logo are Git LFS files.
    {
      method: "shell.run",
      params: {
        path: "app",
        message: [
          "git lfs install --local",
          "git lfs pull"
        ]
      }
    },
    // Create the venv on Python 3.12, the version the Space runs on.
    {
      method: "shell.run",
      params: {
        venv: "env",
        venv_python: "3.12",
        path: "app",
        message: "python --version"
      }
    },
    // PyTorch first, so the requirements below keep this build instead of pulling PyPI's.
    {
      method: "script.start",
      params: {
        uri: "torch.js",
        params: {
          venv: "env",
          path: "app"
        }
      }
    },
    // Not the Space's requirements.txt: that one adds the ZeroGPU `spaces` package, and the
    // Space installs the private kandinsky-6-sr build at startup. The public one is used here.
    {
      method: "shell.run",
      params: {
        venv: "env",
        path: "app",
        message: [
          "uv pip install -r ../server/requirements.txt"
        ]
      }
    },
    // Weights (~16.6 GB) go to Pinokio's shared Hugging Face cache. The promo video is skipped.
    {
      method: "hf.download",
      params: {
        _: ["kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers"],
        exclude: "assets/*"
      }
    },
    // Report what this machine will run on, and fail loudly if torch can't import.
    {
      method: "shell.run",
      params: {
        venv: "env",
        path: "app",
        message: "python ../server/check.py"
      }
    },
    {
      method: "fs.link",
      params: {
        venv: "app/env"
      }
    }
  ]
}
