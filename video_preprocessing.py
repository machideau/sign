import cv2
import torch
import numpy as np
from typing import List, Tuple

def extract_frames(video_path: str, num_frames: int = 32, resize_shape: Tuple[int, int] = (224, 224)) -> torch.Tensor:
    """
    Extract a fixed number of frames from a video and preprocess them.
    
    Args:
        video_path: Path to the video file.
        num_frames: Number of frames to extract.
        resize_shape: (height, width) to resize frames.
        
    Returns:
        torch.Tensor: Preprocessed frame sequence of shape (C, T, H, W).
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0:
        return torch.zeros((3, num_frames, *resize_shape))
    
    # Uniformly sample indices
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            # If we can't read a frame, append a black frame or the last one
            frame = np.zeros((*resize_shape, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, resize_shape)
        
        frames.append(frame)
    
    cap.release()
    
    # Convert list of frames to a numpy array (T, H, W, C)
    frames_np = np.stack(frames)
    
    # Normalize to [0, 1] and convert to torch tensor (T, H, W, C)
    frames_torch = torch.from_numpy(frames_np).float() / 255.0
    
    # Reorder dimensions to (C, T, H, W) as expected by many video models (like SlowFast/I3D)
    frames_torch = frames_torch.permute(3, 0, 1, 2)
    
    return frames_torch

def process_frame_buffer(buffer: List[np.ndarray], num_frames: int = 32, resize_shape: Tuple[int, int] = (224, 224)) -> torch.Tensor:
    """
    Process a buffer of frames for real-time inference.
    """
    if len(buffer) == 0:
        return torch.zeros((3, num_frames, *resize_shape))
    
    # If buffer is smaller than num_frames, pad it
    if len(buffer) < num_frames:
        last_frame = buffer[-1]
        while len(buffer) < num_frames:
            buffer.append(last_frame)
            
    # If buffer is larger, take the last num_frames
    clip = buffer[-num_frames:]
    
    processed_frames = []
    for frame in clip:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, resize_shape)
        processed_frames.append(frame_resized)
        
    frames_np = np.stack(processed_frames)
    frames_torch = torch.from_numpy(frames_np).float() / 255.0
    frames_torch = frames_torch.permute(3, 0, 1, 2)
    
    return frames_torch
