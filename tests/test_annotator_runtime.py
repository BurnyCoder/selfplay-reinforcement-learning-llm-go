"""Discover both Windows NVIDIA wheel layouts without executing any engine."""
from go_study.katago import runtime_dirs


def test_cuda_13_runtime_libraries_under_architecture_subfolder(tmp_path):
    root = tmp_path/"nvidia"
    libraries = [root/"cu13/bin/x86_64/nvrtc64_130_0.dll",root/"cu13/bin/x86_64/cublas64_13.dll",
                 root/"cudnn/bin/cudnn64_9.dll"]
    for file in libraries:
        file.parent.mkdir(parents=True,exist_ok=True)
        file.write_bytes(b"fixture")
    (tmp_path/"other.dll").write_bytes(b"fixture")
    folders = runtime_dirs(root)
    assert folders==sorted(set(str(f.parent) for f in libraries))
    assert runtime_dirs(tmp_path/"missing")==[]
