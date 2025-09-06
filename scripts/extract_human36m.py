"""
Extract Human3.6M dataset files after manual download.
This script processes the downloaded .tgz files and organizes them properly.
"""

import os
import sys
import tarfile
import argparse
from pathlib import Path
import shutil


def extract_human36m_files(data_dir):
    """Extract Human3.6M .tgz files."""
    data_dir = Path(data_dir)
    
    if not data_dir.exists():
        print(f"Data directory {data_dir} does not exist!")
        return False
    
    # Find all .tgz files
    tgz_files = list(data_dir.glob("*.tgz"))
    
    if not tgz_files:
        print(f"No .tgz files found in {data_dir}")
        print("Please download Human3.6M dataset files first.")
        return False
    
    print(f"Found {len(tgz_files)} .tgz files to extract")
    
    # Extract each file
    for tgz_file in tgz_files:
        print(f"Extracting {tgz_file.name}...")
        
        try:
            with tarfile.open(tgz_file, 'r:gz') as tar:
                tar.extractall(data_dir)
            print(f"Extracted {tgz_file.name}")
            
            # Optionally remove the .tgz file to save space
            # tgz_file.unlink()
            
        except Exception as e:
            print(f"Error extracting {tgz_file}: {e}")
            continue
    
    # Organize extracted files
    organize_extracted_files(data_dir)
    
    print("Human3.6M extraction complete!")
    return True


def organize_extracted_files(data_dir):
    """Organize extracted Human3.6M files into proper structure."""
    print("Organizing extracted files...")
    
    # Create subjects directories
    subjects = [1, 5, 6, 7, 8, 9, 11]
    
    for subject in subjects:
        subj_dir = data_dir / f"S{subject}"
        subj_dir.mkdir(exist_ok=True)
        
        # Move pose files to subject directories
        pose_files = list(data_dir.glob(f"*S{subject}*"))
        
        for pose_file in pose_files:
            if pose_file.is_file():
                dest = subj_dir / pose_file.name
                if not dest.exists():
                    shutil.move(str(pose_file), str(dest))
                    print(f"Moved {pose_file.name} to S{subject}/")


def verify_extraction(data_dir):
    """Verify that all required files are present."""
    data_dir = Path(data_dir)
    subjects = [1, 5, 6, 7, 8, 9, 11]
    
    print("Verifying extracted files...")
    
    all_good = True
    for subject in subjects:
        subj_dir = data_dir / f"S{subject}"
        
        if not subj_dir.exists():
            print(f"Missing subject directory: S{subject}")
            all_good = False
            continue
        
        # Check for required files
        required_files = [
            f"Poses_D2_Positions_S{subject}.txt",
            f"Poses_D3_Positions_mono_S{subject}.txt"
        ]
        
        for req_file in required_files:
            file_path = subj_dir / req_file
            if not file_path.exists():
                # Try alternative naming
                alt_files = list(subj_dir.glob("*D2_Positions*")) + list(subj_dir.glob("*D3_Positions*"))
                if not alt_files:
                    print(f"Missing file: {req_file}")
                    all_good = False
    
    if all_good:
        print("All required files found!")
    else:
        print("Some files are missing. Please check your download.")
    
    return all_good


def main():
    parser = argparse.ArgumentParser(description='Extract Human3.6M dataset files')
    parser.add_argument('--data_dir', type=str, default='data/human36m',
                        help='Directory containing downloaded .tgz files')
    parser.add_argument('--verify', action='store_true',
                        help='Only verify extraction, do not extract')
    
    args = parser.parse_args()
    
    if args.verify:
        verify_extraction(args.data_dir)
    else:
        success = extract_human36m_files(args.data_dir)
        if success:
            verify_extraction(args.data_dir)
            print("\nNext step: Run preprocessing with:")
            print("python data_preprocessing.py --dataset human36m")


if __name__ == '__main__':
    main()