import os

from huggingface_hub import hf_hub_download
from loguru import logger

datasets_config = {
    "Disease-Gene": {
        "base_path": "Disease-Gene/DisGeNet_cv",
        "files": ["train.txt", "valid.txt", "test.txt"],
        "extra_files": {
            "facts/chemical-gene.txt": "facts/chemical-gene.txt",
            "facts/disease-drug.txt": "facts/disease-drug.txt",
        },
    },
    "Protein-Chemical": {
        "base_path": "Protein-Chemical/STITCH",
        "files": ["train.txt", "valid.txt", "test.txt"],
        "extra_files": {
            "facts/disease-drug.txt": "facts/disease-drug.txt",
            "facts/disease-gene.txt": "facts/disease-gene.txt",
        },
    },
    "umls": {
        "base_path": "umls",
        "files": ["train.txt", "valid.txt", "test.txt", "entities.txt", "relations.txt", "facts.txt"],
        "extra_files": {},
    },
}

REPO_ID = "Y-TARL/BioGraphFusion"

for dataset_name, config in datasets_config.items():
    logger.info(f"Downloading {dataset_name}...")

    target_dir = f"data/{dataset_name}"
    os.makedirs(target_dir, exist_ok=True)

    # Download main files
    for file_name in config["files"]:
        repo_path = f"{config['base_path']}/{file_name}"
        logger.info(f"  Downloading {repo_path}...")

        hf_hub_download(
            repo_id=REPO_ID, filename=repo_path, repo_type="dataset", local_dir="data", local_dir_use_symlinks=False
        )

        # Flatten the structure: move files from subdirs to the dataset root if necessary
        # hf_hub_download with local_dir preserves the path, so we move it to data/{dataset_name}/
        downloaded_path = os.path.join("data", repo_path)
        final_path = os.path.join(target_dir, file_name)

        if downloaded_path != final_path:
            os.rename(downloaded_path, final_path)

    # Download extra fact files if any
    if config["extra_files"]:
        facts_dir = os.path.join(target_dir, "facts")
        os.makedirs(facts_dir, exist_ok=True)

        for local_name, repo_path in config["extra_files"].items():
            # Adjust repo path for Disease-Gene/Protein-Chemical
            full_repo_path = f"{dataset_name}/{repo_path}"
            logger.info(f"  Downloading extra fact: {full_repo_path}...")

            hf_hub_download(
                repo_id=REPO_ID,
                filename=full_repo_path,
                repo_type="dataset",
                local_dir="data",
                local_dir_use_symlinks=False,
            )

            # Move to data/{dataset_name}/facts/
            downloaded_path = os.path.join("data", full_repo_path)
            final_path = os.path.join(target_dir, local_name)
            os.rename(downloaded_path, final_path)

    # Clean up empty subdirectories left by hf_hub_download
    for root, dirs, _files in os.walk("data", topdown=False):
        for name in dirs:
            dir_path = os.path.join(root, name)
            if not os.listdir(dir_path):
                os.rmdir(dir_path)

logger.info("All datasets have been downloaded and organized in the 'data/' directory.")
