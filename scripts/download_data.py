"""
Script to download and setup datasets for 3D pose estimation.
Supports Human3.6M and MPI-INF-3DHP datasets.
"""

import os
import sys
import urllib.request
import zipfile
import tarfile
import argparse
from pathlib import Path


def download_file(url, filename, chunk_size=1024*1024):
    """Download a file with progress bar."""
    try:
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filename)
        print(f"Downloaded {filename}")
        return True
    except Exception as e:
        print(f"Error downloading {filename}: {e}")
        return False


def extract_archive(archive_path, extract_to):
    """Extract archive file."""
    try:
        print(f"Extracting {archive_path}...")
        
        if archive_path.endswith('.zip'):
            with zipfile.ZipFile(archive_path, 'r') as zip_ref:
                zip_ref.extractall(extract_to)
        elif archive_path.endswith(('.tar.gz', '.tgz')):
            with tarfile.open(archive_path, 'r:gz') as tar_ref:
                tar_ref.extractall(extract_to)
        elif archive_path.endswith('.tar'):
            with tarfile.open(archive_path, 'r') as tar_ref:
                tar_ref.extractall(extract_to)
        
        print(f"Extracted to {extract_to}")
        return True
    except Exception as e:
        print(f"Error extracting {archive_path}: {e}")
        return False


def setup_human36m():
    """
    Setup Human3.6M dataset.
    Note: This requires manual download due to license requirements.
    """
    print("Setting up Human3.6M dataset...")
    
    data_dir = Path("data/human36m")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    print("""
    HUMAN3.6M DATASET SETUP
    ======================
    
    Due to license restrictions, Human3.6M dataset must be downloaded manually.
    
    Steps:
    1. Visit: http://vision.imar.ro/human3.6m/
    2. Create an account and agree to the license terms
    3. Download the following files:
       - Poses_D2_Positions_S1.tgz
       - Poses_D2_Positions_S5.tgz
       - Poses_D2_Positions_S6.tgz
       - Poses_D2_Positions_S7.tgz
       - Poses_D2_Positions_S8.tgz
       - Poses_D2_Positions_S9.tgz
       - Poses_D2_Positions_S11.tgz
       
       - Poses_D3_Positions_S1.tgz
       - Poses_D3_Positions_S5.tgz
       - Poses_D3_Positions_S6.tgz
       - Poses_D3_Positions_S7.tgz
       - Poses_D3_Positions_S8.tgz
       - Poses_D3_Positions_S9.tgz
       - Poses_D3_Positions_S11.tgz
    
    4. Place all downloaded files in: {data_dir.absolute()}
    5. Run: python scripts/extract_human36m.py
    
    Alternatively, you can use MPI-INF-3DHP dataset which is freely available.
    Run: python scripts/download_data.py --dataset mpi_inf_3dhp
    """)


def setup_mpi_inf_3dhp():
    """
    Setup MPI-INF-3DHP dataset (free alternative to Human3.6M).
    """
    print("Setting up MPI-INF-3DHP dataset...")
    
    data_dir = Path("data/mpi_inf_3dhp")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # MPI-INF-3DHP dataset URLs (example - replace with actual URLs)
    urls = {
        "train_set": "https://vcai.mpi-inf.mpg.de/3dhp-dataset/mpi_inf_3dhp_train_set.tar.gz",
        "test_set": "https://vcai.mpi-inf.mpg.de/3dhp-dataset/mpi_inf_3dhp_test_set.tar.gz",
    }
    
    print("""
    MPI-INF-3DHP DATASET SETUP
    ==========================
    
    This is a free alternative to Human3.6M dataset.
    
    Note: The actual download URLs may require registration at:
    https://vcai.mpi-inf.mpg.de/3dhp-dataset/
    
    Manual steps:
    1. Visit: https://vcai.mpi-inf.mpg.de/3dhp-dataset/
    2. Register and download the dataset files
    3. Extract them to: {data_dir.absolute()}
    4. Run preprocessing: python data_preprocessing.py --dataset mpi_inf_3dhp
    """)
    
    # Create dummy structure for development
    create_dummy_dataset(data_dir, "mpi_inf_3dhp")


def create_dummy_dataset(data_dir, dataset_name):
    """Create dummy dataset structure for development/testing."""
    print(f"Creating dummy {dataset_name} dataset structure...")
    
    if dataset_name == "human36m":
        # Create Human3.6M structure
        subjects = [1, 5, 6, 7, 8, 9, 11]
        actions = ["walking", "eating", "smoking", "discussion"]
        
        for subject in subjects:
            subj_dir = data_dir / f"S{subject}"
            subj_dir.mkdir(exist_ok=True)
            
            # Create dummy annotation files
            (subj_dir / "Poses_D2_Positions.txt").touch()
            (subj_dir / "Poses_D3_Positions_mono.txt").touch()
    
    elif dataset_name == "mpi_inf_3dhp":
        # Create MPI-INF-3DHP structure
            (data_dir / "train").mkdir(exist_ok=True)
    (data_dir / "test").mkdir(exist_ok=True)

    # create a few dummy files to emulate frames/annotations
    for split in ("train", "test"):
        split_dir = data_dir / split
        (split_dir / "images").mkdir(exist_ok=True)
        (split_dir / "keypoints").mkdir(exist_ok=True)
        # create a few fake images and keypoint files
        for i in range(3):
            (split_dir / "images" / f"frame_{i:03d}.jpg").write_bytes(b"\x00")
            (split_dir / "keypoints" / f"frame_{i:03d}.npy").write_bytes(b"\x00")

    print("Dummy dataset structure created.")


def extract_all_archives_in_dir(data_dir: Path):
    """Extract all common archives in a directory (zip, tar, tgz)."""
    patterns = ("*.zip", "*.tar.gz", "*.tgz", "*.tar")
    found = False
    for pat in patterns:
        for archive in data_dir.glob(pat):
            found = True
            extract_archive(str(archive), str(data_dir))
    if not found:
        print(f"No archives found in {data_dir}. Place downloaded archives there and re-run extraction.")


def extract_human36m_archives(data_dir: Path):
    """
    Attempt to extract Human3.6M archives placed in data_dir.
    This will try to extract any .tgz/.tar/.zip files present.
    """
    print(f"Looking for Human3.6M archives in {data_dir} ...")
    extract_all_archives_in_dir(data_dir)


def download_with_confirmation(url: str, dest: Path):
    """
    Download helper that asks user to confirm large downloads.
    Returns True on success.
    """
    print(f"About to download: {url}")
    print("Make sure you have the right to download this file and enough disk space.")
    ok = input("Proceed? (y/N): ").strip().lower()
    if ok != "y":
        print("Download cancelled by user.")
        return False
    return download_file(url, str(dest))


def main():
    parser = argparse.ArgumentParser(description="Dataset download & setup helper for 3D pose estimation")
    parser.add_argument("--dataset", type=str, choices=["human36m", "mpi_inf_3dhp", "all"], default="mpi_inf_3dhp",
                        help="Which dataset to prepare.")
    parser.add_argument("--data_dir", type=str, default="data",
                        help="Base data directory (default: ./data)")
    parser.add_argument("--create-dummy", action="store_true",
                        help="Create dummy dataset structure for development/testing.")
    parser.add_argument("--extract", action="store_true",
                        help="Try to extract archives found in the dataset directory.")
    args = parser.parse_args()

    base = Path(args.data_dir)
    base.mkdir(parents=True, exist_ok=True)

    if args.dataset in ("human36m", "all"):
        if args.create_dummy:
            create_dummy_dataset(base / "human36m", "human36m")
        else:
            setup_human36m()
        if args.extract:
            extract_human36m_archives(base / "human36m")

    if args.dataset in ("mpi_inf_3dhp", "all"):
        if args.create_dummy:
            create_dummy_dataset(base / "mpi_inf_3dhp", "mpi_inf_3dhp")
        else:
            setup_mpi_inf_3dhp()
        if args.extract:
            extract_all_archives_in_dir(base / "mpi_inf_3dhp")

    print("Done. Check the printed instructions above for next steps.")


if __name__ == "__main__":
    main()
