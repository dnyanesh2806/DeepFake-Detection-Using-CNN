"""Deploy the DeepFake Detection app to Hugging Face Spaces."""

import os
import sys
from huggingface_hub import HfApi, get_token

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FILES_TO_UPLOAD = [
    "app.py",
    "requirements.txt",
    "README.md",
    "Model/custom_cnn.h5",
    "Model/densenet121.h5",
    "Model/vggface.h5",
]


def deploy(space_name: str = "deepfake-detection", token: str | None = None) -> str:
    token = token or os.getenv("HF_TOKEN") or get_token()
    if not token:
        print(
            "No Hugging Face token found.\n"
            "1. Create a Write token at https://huggingface.co/settings/tokens\n"
            "2. Run: set HF_TOKEN=hf_xxx && python deploy_hf.py"
        )
        sys.exit(1)

    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = space_name if "/" in space_name else f"{user}/{space_name}"

    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="gradio",
        exist_ok=True,
    )

    for rel_path in FILES_TO_UPLOAD:
        full_path = os.path.join(BASE_DIR, rel_path)
        if not os.path.exists(full_path):
            print(f"Skipping missing file: {rel_path}")
            continue
        print(f"Uploading {rel_path} -> {repo_id}...")
        api.upload_file(
            path_or_fileobj=full_path,
            path_in_repo=rel_path,
            repo_id=repo_id,
            repo_type="space",
        )

    url = f"https://huggingface.co/spaces/{repo_id}"
    print(f"\nDeployed successfully: {url}")
    return url


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "deepfake-detection"
    deploy(space_name=name)
