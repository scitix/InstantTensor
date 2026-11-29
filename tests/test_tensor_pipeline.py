from pathlib import Path
import subprocess
import tempfile


def test_native_tensor_pipeline():
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as directory:
        binary = Path(directory) / 'pipeline'
        subprocess.run(['g++', '-std=c++17', '-O2', '-pthread',
            f'-I{root / "csrc"}', f'-I{root / "csrc/third_party/atomic_queue/include"}',
            str(root / 'tests/cpp/test_tensor_pipeline.cpp'), '-ldl', '-o', str(binary)],
            check=True, capture_output=True, text=True, timeout=60)
        subprocess.run([str(binary)], check=True, capture_output=True, text=True, timeout=30)
