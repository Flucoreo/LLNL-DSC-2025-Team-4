'''
Seeing the Unseen: Predicting Amodal Objects using MOVi-MC-AC

Morgan Lavenstein Bendall, Seth Flucas, Garret Castro, Alec Overman, Bryan Yu

coding: utf-8
'''

# PyTorch, Torchvision
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision.transforms import ToPILImage, ToTensor
from torchvision.utils import make_grid
from torchvision.io import write_video
from torch.utils.data import Dataset, DataLoader

# Common
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import random
import json

# Utils from Torchvision
tensor_to_image = ToPILImage()
image_to_tensor = ToTensor()

# Adding a cuda device for GPU acceleration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



"""
    Here are some helper functions.
"""

def get_img_dict(img_dir):
    """
    Transform photos into a dictionary, with keys as file names and values as pictures
    """
    img_files = [x for x in img_dir.iterdir() if x.name.endswith('.png') or x.name.endswith('.tiff')]
    img_files.sort()

    img_dict = {}
    for img_file in img_files:
        img_type = img_file.name.split('_')[0]
        if img_type not in img_dict:
            img_dict[img_type] = []
        img_dict[img_type].append(img_file)
    return img_dict

def get_sample_dict(sample_dir):
    """
    Create a dictionary with camera name as key and all its frames as values
    """
    camera_dirs = [x for x in sample_dir.iterdir() if 'camera' in x.name]
    camera_dirs.sort()

    sample_dict = {}
    for cam_dir in camera_dirs:
        cam_dict = {}
        cam_dict['scene'] = get_img_dict(cam_dir)

        obj_dirs = [x for x in cam_dir.iterdir() if 'obj_' in x.name]
        obj_dirs.sort()

        for obj_dir in obj_dirs:
            cam_dict[obj_dir.name] = get_img_dict(obj_dir)

        sample_dict[cam_dir.name] = cam_dict
    return sample_dict

def make_obj_viz(cam_dict, cam_num=0):
    """
    Return visualizer based on the camera and image dictionaries
    """
    n_frames = 24
    n_cols = 6

    all_obj_ids = [x for x in cam_dict.keys() if 'obj_' in x]
    obj_id_str = random.sample(all_obj_ids, k=1)[0]
    obj_id_int = int(obj_id_str.split('_')[1])

    grid_tensors = []
    for i in range(n_frames):
        grid = []
        scene_rgb_tensor = image_to_tensor(Image.open(cam_dict['scene']['rgba'][i]).convert('RGB'))
        grid.append(scene_rgb_tensor)
        scene_masks_tensor = image_to_tensor(Image.open(cam_dict['scene']['segmentation'][i]).convert('RGB'))
        grid.append(scene_masks_tensor)

        scene_masks_p = Image.open(cam_dict['scene']['segmentation'][i])
        scene_masks_p_tensor = torch.tensor(np.array(scene_masks_p))
        obj_modal_tensor = (scene_masks_p_tensor == obj_id_int)
        blended_obj_modal_tensor = scene_masks_tensor * obj_modal_tensor
        grid.append(blended_obj_modal_tensor)

        obj_amodal_tensor = image_to_tensor(Image.open(cam_dict[obj_id_str]['segmentation'][i]).convert('RGB'))
        blended_obj_amodal_tensor = blended_obj_modal_tensor + (obj_amodal_tensor != obj_modal_tensor)
        grid.append(blended_obj_amodal_tensor)

        obj_rgb_tensor = image_to_tensor(Image.open(cam_dict[obj_id_str]['rgba'][i]).convert('RGB'))
        grid.append(obj_rgb_tensor)

        blended_scene_obj_tensor = (scene_rgb_tensor/3 + 2*blended_obj_amodal_tensor/3)
        grid.append(blended_scene_obj_tensor)

        grid_tensors.append(make_grid(grid, nrow=n_cols, padding=2, pad_value=127))

    return grid_tensors

def make_vid(grid_tensors, save_path):
    """
    Generate video outputs from all the image masks
    """
    vid_tensor = torch.stack(grid_tensors, dim=1).permute(1, 2, 3, 0)
    vid_tensor = (vid_tensor*255).long()
    write_video(save_path, vid_tensor, fps=5, options={'crf':'20'})



"""
    Creating a Dataset based on our Data
"""

class MOVi_Dataset(Dataset):
    def __init__(self, data_root, split='train' or 'test', n_frames=1, n_samples=4000):
        """
        Args:
            data_root (str): Root directory containing train/test folders
            split (str): 'train' or 'test'
            n_frames (int): Number of frames per sample
            n_samples (int): Total samples to generate
        """
        
        print('Dataset init on', split)
        
        self.split = split
        self.n_frames = n_frames
        self.n_samples = n_samples
        
        # Set up paths using pathlib
        self.data_root = Path(data_root)
        self.top_dir = self.data_root / split
        
        # Verify directory exists
        if not self.top_dir.exists():
            raise ValueError(f"Directory not found: {self.top_dir}")
        
        # Get all scene directories
        self.scenes = [d.name for d in self.top_dir.iterdir() if d.is_dir()]
        if not self.scenes:
            raise ValueError(f"No scenes found in {self.top_dir}")
        
        print(f"Initialized {split} dataset with {len(self.scenes)} scenes")

    def __len__(self):
        return self.n_samples
    
    def extract_number(s):
        return int(s.split('_')[-1])

    def all_objects(self, pth):
        """Given a path, get the objects at that path"""
        matches = []
        for fname in sorted(os.listdir(pth)):
            if 'obj_' in fname:
                matches.append(fname)
        return matches

    def load_cam_frames(self, scene, cam_idx, start, stop, modality, object_idx):
        """Load camera-level frames"""
        imgs = []
        totensor = ToTensor()
        
        for i in range(start, stop):
            if modality == 'modal_masks':
                img_path = self.top_dir / scene / cam_idx / f'segmentation_{str(i).zfill(5)}.png'
                tens = totensor(Image.open(img_path)) * 255
                
            elif modality == 'modal_object':
                img_path = self.top_dir / scene / cam_idx / f'segmentation_{str(i).zfill(5)}.png'
                tens = (totensor(Image.open(img_path)) * 255 == int(object_idx.split('_')[-1])).float()
                
            elif modality == 'rgba_full':
                img_path = self.top_dir / scene / cam_idx / f'rgba_{str(i).zfill(5)}.png'
                tens = totensor(Image.open(img_path))
                
            elif modality == 'depth_full':
                img_path = self.top_dir / scene / cam_idx / f'depth_{str(i).zfill(5)}.tiff'
                tens = totensor(Image.open(img_path))
                
            imgs.append(tens)
            
        return torch.stack(imgs, dim=1)

    def load_obj_frames(self, scene, cam_idx, object_idx, start, stop, modality):
        """Load object-level frames"""
        imgs = []
        totensor = ToTensor()
        
        for i in range(start, stop):
            if modality == 'amodal_segs':
                img_path = self.top_dir / scene / cam_idx / object_idx / f'segmentation_{str(i).zfill(5)}.png'
                tens = totensor(Image.open(img_path))
                
            elif modality == 'content':
                img_path = self.top_dir / scene / cam_idx / object_idx / f'rgba_{str(i).zfill(5)}.png'
                tens = totensor(Image.open(img_path).convert('RGB'))
                
            elif modality == 'depth_full':
                img_path = self.top_dir / scene / cam_idx / object_idx / f'rgba_{str(i).zfill(5)}.png'
                tens = totensor(Image.open(img_path).convert('RGB'))
                
            imgs.append(tens)
            
        return torch.stack(imgs, dim=1)

    def __getitem__(self, idx):
        # Select random scene and camera
        scene = random.choice(self.scenes)
        cam_id = f'camera_{random.randint(0, 5):04d}'  # Assuming cameras are 0000-0005
        
        # Get objects in this camera view
        cam_dir = self.top_dir / scene / cam_id
        objects = self.all_objects(cam_dir)
        if not objects:
            return self.__getitem__(idx + 1)  # Skip if no objects
        
        obj_id = random.choice(objects)
        
        # Random frame range
        start = random.randint(0, 24 - self.n_frames)
        stop = start + self.n_frames
        
        # Load all data
        modal_segs = self.load_cam_frames(scene, cam_id, start, stop, 'modal_masks', obj_id)
        modal_obj = self.load_cam_frames(scene, cam_id, start, stop, 'modal_object', obj_id)
        frames = self.load_cam_frames(scene, cam_id, start, stop, 'rgba_full', obj_id)[:-1]
        depths = self.load_cam_frames(scene, cam_id, start, stop, 'depth_full', obj_id)
        amodal_segs = self.load_obj_frames(scene, cam_id, obj_id, start, stop, 'amodal_segs')
        amodal_content = self.load_obj_frames(scene, cam_id, obj_id, start, stop, 'content')
        
        return {
            'frames': frames,
            'depths': depths,
            'modal_masks': modal_segs,
            'amodal_masks': amodal_segs,
            'amodal_content': amodal_content,
            'modal_object': modal_obj
        }
    


"""
    U-Net Neural Network
"""

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=1):
        super(UNet, self).__init__()
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(512, 1024)
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(1024, 512)
        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128, 64)
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        enc4 = self.enc4(self.pool(enc3))
        bottleneck = self.bottleneck(self.pool(enc4))
        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((enc4, dec4), dim=1)
        dec4 = self.dec4(dec4)
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((enc3, dec3), dim=1)
        dec3 = self.dec3(dec3)
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((enc2, dec2), dim=1)
        dec2 = self.dec2(dec2)
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((enc1, dec1), dim=1)
        dec1 = self.dec1(dec1)
        return self.final_conv(dec1)




"""
    Training logic for our model
"""

def train_loop(dataloader, model, loss_fn, optimizer, epoch):

    # Set model to training mode
    model.train()
    total_loss = 0
    counter = 0
    
    try:
        for batch_idx, batch in enumerate(dataloader):
            # Debug: Print memory before processing batch
            # print(f"\nBatch {batch_idx} of {len(dataloader)} - Pre-processing memory:")
            # print(f"Allocated: {torch.cuda.memory_allocated(0)/1024**2:.2f} MB")
            # print(f"Cached: {torch.cuda.memory_reserved(0)/1024**2:.2f} MB")
            
            # Move data to GPU
            scene_batch = batch['frames'].squeeze(2).to(device)
            modal_batch = batch['modal_object'].squeeze(2).to(device)
            amodal_batch = batch['amodal_masks'].squeeze(2).to(device)
            
            # Verify shapes
            # print(f"Shapes - scene: {scene_batch.shape}, modal: {modal_batch.shape}, amodal: {amodal_batch.shape}")
            
            # Combine inputs
            inputs = torch.cat((modal_batch, scene_batch), dim=1)
            # print(f"Combined input shape: {inputs.shape}")
            
            # Forward pass
            preds = model(inputs)
            
            # Calculate loss
            loss = loss_fn(preds, amodal_batch)
            
            # Backward pass with gradient clipping
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            counter += 1
            
            # Clear memory
            # del inputs, preds, loss
            # torch.cuda.empty_cache()
            
            # Debug: Print memory after processing
            # print(f"Post-processing memory:")
            # print(f"Allocated: {torch.cuda.memory_allocated(0)/1024**2:.2f} MB")
            # print(f"Cached: {torch.cuda.memory_reserved(0)/1024**2:.2f} MB")
            
    except RuntimeError as e:
        print(f"\nERROR during training: {str(e)}")
        print(f"Current batch index: {batch_idx}")
        print(f"Current memory usage:")
        print(f"Allocated: {torch.cuda.memory_allocated(0)/1024**2:.2f} MB")
        print(f"Cached: {torch.cuda.memory_reserved(0)/1024**2:.2f} MB")
        raise
    
    return total_loss / counter


def test_loop(dataloader, model, loss_fn, epoch):

    # Set model to evaluation mode
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for batch in dataloader:
            scene_batch = batch['frames'].squeeze(2).to(device)
            modal_batch = batch['modal_object'].squeeze(2).to(device)
            amodal_batch = batch['amodal_masks'].squeeze(2).to(device)
            
            inputs = torch.cat((modal_batch, scene_batch), dim=1)
            preds = model(inputs)
            loss = loss_fn(preds, amodal_batch)
            total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch}, Test Loss: {avg_loss:.4f}")
    return avg_loss

# def visualize_predictions(model, dataset, idx=0):
#     """Visualize model predictions on a sample"""
#     sample = dataset[idx]
    
#     with torch.no_grad():
#         scene = sample['frames'].unsqueeze(0).to(device)
#         modal = sample['modal_object'].unsqueeze(0).to(device)
#         amodal_gt = sample['amodal_masks'].unsqueeze(0).to(device)
        
#         inputs = torch.cat((modal, scene), dim=1)
#         preds = torch.sigmoid(model(inputs))
#         preds = (preds > 0.5).float()
    
#     # Convert to images
#     scene_img = tensor_to_image(scene[0,0])
#     modal_img = tensor_to_image(modal[0,0])
#     amodal_gt_img = tensor_to_image(amodal_gt[0,0])
#     pred_img = tensor_to_image(preds[0,0])
    
#     # Plot
#     fig, axes = plt.subplots(1, 4, figsize=(20, 5))
#     axes[0].imshow(scene_img)
#     axes[0].set_title("Scene")
#     axes[1].imshow(modal_img, cmap='gray')
#     axes[1].set_title("Modal Mask")
#     axes[2].imshow(amodal_gt_img, cmap='gray')
#     axes[2].set_title("Ground Truth Amodal")
#     axes[3].imshow(pred_img, cmap='gray')
#     axes[3].set_title("Predicted Amodal")
#     plt.show()

def main():
    # Configuration - CHANGE THIS to your dataset path
    DATA_ROOT = ""  # Should contain train/ and test/ folders
    BATCH_SIZE = 8
    EPOCHS = 20
    LEARNING_RATE = 3e-3
    
    
    # Initialize with memory debugging
    print("\nInitializing with memory optimization...")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Total memory: {torch.cuda.get_device_properties(0).total_memory/1024**3:.2f} GB")
        torch.cuda.empty_cache()
    
    # Debug: Print before dataset initialization
    print("\nInitializing datasets...")
    print(f"Current memory: {torch.cuda.memory_allocated(0)/1024**2:.2f} MB")
    
    # Initialize datasets
    train_dataset = MOVi_Dataset(data_root=DATA_ROOT, split='train')
    test_dataset = MOVi_Dataset(data_root=DATA_ROOT, split='test')
    
    # Debug: Print after dataset initialization
    print(f"After dataset init - Memory: {torch.cuda.memory_allocated(0)/1024**2:.2f} MB")
    
    # Create dataloaders
    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Initialize model with debugging
    print("\nInitializing model...")
    print(f"Before model init - Memory: {torch.cuda.memory_allocated(0)/1024**2:.2f} MB")
    
    # Initialize model
    model = UNet().to(device)
    
    # Debug: Print model device and memory usage
    print(f"Model is on device: {next(model.parameters()).device}")
    print(f"After model init - Memory: {torch.cuda.memory_allocated(0)/1024**2:.2f} MB")
    
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Training loop
    train_losses = []
    test_losses = []
    
    for epoch in range(EPOCHS):
        print("starting on epoch: ", epoch)
        train_loss = train_loop(train_dataloader, model, loss_fn, optimizer, epoch)
        # train_losses.append(train_loss)
        print("epoch {epoch} loss: ", train_loss)
        if epoch % 3 == 0:
            torch.cuda.empty_cache()
        
            train_losses.append((epoch, train_loss))
            test_loss = test_loop(test_dataloader, model, loss_fn, epoch)
            test_losses.append((epoch, test_loss))

            # Save model
            torch.save(model.state_dict(), f'model_modal_{epoch}.pth')

            # Rewrite the full train loss file
            with open('train_losses.txt', 'w') as f:
                for ep, loss in train_losses:
                    f.write(f"Epoch {ep}, Train Loss: {loss:.4f}\n")

            # Rewrite the full test loss file
            with open('test_losses.txt', 'w') as f:
                for ep, loss in test_losses:
                    f.write(f"Epoch {ep}, Test Loss: {loss:.4f}\n")
            
    torch.cuda.empty_cache()
    # Final memory report
    print("\nFinal Memory Report:")
    print(f"Allocated: {torch.cuda.memory_allocated(0)/1024**2:.2f} MB")
    print(f"Cached: {torch.cuda.memory_reserved(0)/1024**2:.2f} MB")
    print(f"Max allocated: {torch.cuda.max_memory_allocated(0)/1024**2:.2f} MB")
    print(f"Max cached: {torch.cuda.max_memory_reserved(0)/1024**2:.2f} MB")
    
    # Plot training curves
    # plt.figure(figsize=(10, 5))
    # plt.plot(train_losses, label='Training Loss')
    # test_epochs = np.linspace(0, EPOCHS-1, len(test_losses))
    # plt.plot(test_epochs, test_losses, label='Validation Loss')
    # plt.xlabel('Epoch')
    # plt.ylabel('Loss')
    # plt.legend()
    # plt.title('Training Progress')
    # plt.show()
    
    # Save model
    torch.save(model.state_dict(), 'amodal_completion_model.pth')
    print("Model saved to amodal_completion_model.pth")

    # Example visualization using get_sample_dict and make_obj_viz
    # sample_scene = random.choice(train_dataset.scenes)
    # sample_dir = train_dataset.top_dir / sample_scene
    # sample_dict = get_sample_dict(sample_dir)
    
    # Visualize a random camera
    # cam_key = random.choice(list(sample_dict.keys()))
    # grid_tensors = make_obj_viz(sample_dict[cam_key])
    
    # Save visualization as video
    # os.makedirs('outputs', exist_ok=True)
    # make_vid(grid_tensors, 'outputs/visualization.mp4')
    # print("Saved visualization video to outputs/visualization.mp4")

if __name__ == "__main__":
    main()