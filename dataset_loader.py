import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from video_preprocessing import extract_frames

class LSFBVideoDataset(Dataset):
    """
    LSFB Video Dataset for PyTorch.
    Loads videos and labels from a specified split.
    """
    def __init__(self, root_dir: str, split: str = 'mini_sample', num_frames: int = 32, resize_shape: tuple = (224, 224), transform=None):
        self.root_dir = root_dir
        self.num_frames = num_frames
        self.resize_shape = resize_shape
        self.transform = transform
        
        # Load instances and sign information
        # The downloader saves metadata in root_dir/metadata
        # and instance information in root_dir/instances.csv
        instances_path = os.path.join(root_dir, 'instances.csv')
        sign_to_index_path = os.path.join(root_dir, 'metadata', 'sign_to_index.csv')
        split_path = os.path.join(root_dir, 'metadata', 'splits', f'{split}.json')
        
        if not os.path.exists(instances_path) or not os.path.exists(sign_to_index_path) or not os.path.exists(split_path):
            raise FileNotFoundError(f"Required LSFB metadata not found in {root_dir}. Please run download_dataset.py first.")
            
        # Load all instances
        instances_df = pd.read_csv(instances_path)
        
        # Load split instance IDs
        import json
        with open(split_path, 'r') as f:
            split_ids = json.load(f)
            
        # Filter instances belonging to the split
        self.instances = instances_df[instances_df['id'].isin(split_ids)].copy()
        
        # Load sign to index mapping
        sign_to_index_df = pd.read_csv(sign_to_index_path)
        self.sign_to_index = dict(zip(sign_to_index_df['sign'], sign_to_index_df['class']))
        
        print(f"Loaded LSFBVideoDataset ({split}): {len(self.instances)} instances, {len(self.sign_to_index)} classes.")

    def __len__(self):
        return len(self.instances)

    def __getitem__(self, idx):
        row = self.instances.iloc[idx]
        instance_id = row['id']
        sign_label = row['sign']
        
        # The downloader saves videos in root_dir/videos/instance_id.mp4
        video_path = os.path.join(self.root_dir, 'videos', f'{instance_id}.mp4')
        
        # Extract and preprocess frames
        # Return format: (C, T, H, W)
        video_tensor = extract_frames(video_path, num_frames=self.num_frames, resize_shape=self.resize_shape)
        
        if self.transform:
            video_tensor = self.transform(video_tensor)
            
        # Get numeric label
        label = self.sign_to_index.get(sign_label, -1) # -1 if sign not found (shouldn't happen)
        
        return video_tensor, label

if __name__ == "__main__":
    # Test dataset loader (assuming data exists)
    try:
        dataset = LSFBVideoDataset(root_dir='data/lsfb_isol', split='mini_sample')
        if len(dataset) > 0:
            video, label = dataset[0]
            print(f"Video shape: {video.shape}, Label: {label}")
    except FileNotFoundError as e:
        print(e)
