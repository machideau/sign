import os
import argparse
from lsfb_dataset.download.downloader import Downloader

def download_lsfb_isol(root_dir='data/lsfb_isol', split='mini_sample'):
    """
    Download the LSFB-ISOL dataset using the lsfb-dataset downloader.
    """
    print(f"Initializing LSFB-ISOL download to {root_dir} (Split: {split})...")
    
    # Create the root directory if it doesn't exist
    os.makedirs(root_dir, exist_ok=True)
    
    try:
        # Initialize the downloader
        downloader = Downloader(
            dataset='isol',
            destination=root_dir,
            splits=[split],
            include_videos=True,
            include_cleaned_poses=False,
            include_raw_poses=False,
            skip_existing_files=True,
            check_ssl=False,
            timeout=600,
            max_parallel_connections=2
        )
        
        print(f"Starting download of {split} subset...")
        downloader.download()
        print(f"Download complete.")
        
    except Exception as e:
        print(f"Error during dataset download: {e}")
        print("Please ensure you have a stable internet connection and sufficient disk space.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download LSFB-ISOL dataset")
    parser.add_argument("--root", type=str, default="data/lsfb_isol", help="Root directory for the dataset")
    parser.add_argument("--split", type=str, default="mini_sample", 
                        choices=['all', 'mini_sample', 'test', 'train', 'fold_0', 'fold_1', 'fold_2', 'fold_3', 'fold_4'],
                        help="Split to download (default: mini_sample)")
    
    args = parser.parse_args()
    
    download_lsfb_isol(root_dir=args.root, split=args.split)
