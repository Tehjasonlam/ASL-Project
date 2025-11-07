import math
import os
import argparse
import random
import re

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = '0'

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable
from torch.optim.lr_scheduler import StepLR, MultiStepLR

from torchvision import transforms
import videotransforms
import numpy as np

from pytorch_i3d import InceptionI3d
from aslcitizen_dataset import ASLCitizen as Dataset
import cv2

from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument('--model_type', type=str, default='i3d', choices=['i3d', 'x3d'], help='Model type to use')
parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from (e.g., saved_weights_may/v1_epoch10_0.750.pt)')
parser.add_argument('--max_epochs', type=int, default=75, help='Maximum number of epochs to train')
args = parser.parse_args()

random.seed(0)
torch.manual_seed(0)
np.random.seed(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

train_transforms = transforms.Compose([videotransforms.RandomCrop(224),
                                       videotransforms.RandomHorizontalFlip()])
test_transforms = transforms.Compose([videotransforms.CenterCrop(224)])

# Update files and paths as needed
video_base_path = './ASL_Citizen/videos/'
train_file = './ASL_Citizen/splits/train.csv'
test_file = './ASL_Citizen/splits/test.csv'

# Update names according to experiment number
save_model = "./saved_weights_may/"
dataset_name = "v1"
log_file = 'logs_may'

if not os.path.exists(save_model):
    os.makedirs(save_model)

if not os.path.exists(log_file):
    os.mkdir(log_file)

def seed_worker(worker_id):
    np.random.seed(0)
    random.seed(0)

g = torch.Generator()
g.manual_seed(0)

# Load datasets
train_ds = Dataset(datadir=video_base_path, transforms=train_transforms, video_file=train_file)
print(len(train_ds.gloss_dict))

test_ds = Dataset(datadir=video_base_path, transforms=test_transforms, video_file=test_file, gloss_dict=train_ds.gloss_dict)
print(len(test_ds.gloss_dict))

# BATCH SIZE HERE
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=6, shuffle=True, num_workers=2, pin_memory=True, worker_init_fn=seed_worker, generator=g)
test_loader = torch.utils.data.DataLoader(test_ds, batch_size=6, shuffle=True, num_workers=2, pin_memory=True, worker_init_fn=seed_worker, generator=g)

# Model selection
if args.model_type == 'i3d':
    model = InceptionI3d(num_classes=2731)
elif args.model_type == 'x3d':
    from pytorch_x3d import X3DModel
    model = X3DModel(num_classes=2731, model_name='x3d_m', pretrained=True)
model.cuda()

lr = 1e-3
weight_decay = 1e-8
optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

num_steps_per_update = 1
steps = 0
best_val_score = 0
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.3)

# Initialize starting epoch and best_val_score
start_epoch = 0
best_val_score = 0

if args.resume:
    checkpoint = torch.load(args.resume)
    if 'model_state_dict' in checkpoint:
        # New-style checkpoint
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_score = checkpoint['best_val_score']
    else:
        # Old-style checkpoint (only model state_dict)
        model.load_state_dict(checkpoint)
        # Parse epoch from filename, assuming format like "v1_epoch10_0.750.pt"
        match = re.search(r'_epoch(\d+)_', os.path.basename(args.resume))
        if match:
            start_epoch = int(match.group(1)) + 1
        else:
            start_epoch = 0
        best_val_score = 0
    print(f"Resuming training from epoch {start_epoch} with best_val_score {best_val_score}")

# Training loop
for epoch in range(start_epoch, args.max_epochs):
    # Setup for writing logs
    output = open(log_file + "/log" + str(epoch) + ".txt", 'w')
    output.write('Epoch {}/{}\n'.format(epoch, args.max_epochs))
    output.write('-' * 10)
    output.write('\n')

    # Each epoch has a training and validation phase
    for phase in ['train', 'test']:
        if phase == 'train':
            model.train(True)
        else:
            model.train(False)  # Set model to evaluate mode

        tot_loss = 0.0  # Total loss (classification only)
        tot_cls_loss = 0.0  # Classification loss
        num_iter = 0
        correct = 0  # Number of correctly classified videos
        total = 0  # Total number of videos
        optimizer.zero_grad()

        # Iterate over data
        curr_dataloader = train_loader if phase == 'train' else test_loader
        for data in tqdm(curr_dataloader):
            num_iter += 1
            
            inputs, name, labels = data

            # Wrap them in Variable and move to GPU
            inputs = inputs.cuda()
            labels = labels.cuda()

            # Aggregate labels to video-level
            ground_truth = torch.max(labels, dim=2)[0]  # Shape: (batch_size, num_classes)

            # Forward pass: model outputs video-level logits
            logits = model(inputs)  # Shape: (batch_size, num_classes)

            # Compute classification loss
            cls_loss = F.binary_cross_entropy_with_logits(logits, ground_truth)
            tot_cls_loss += cls_loss.data.item()

            # Calculate correctly classified videos
            y_pred_tag = torch.sigmoid(logits)  # Probability for each class
            pred_args = (y_pred_tag > 0.5).float()  # Threshold at 0.5
            correct += (pred_args == ground_truth).all(dim=1).sum().float()  # Fully correct predictions
            total += ground_truth.shape[0]

            # Compute total loss and backpropagate
            loss = cls_loss / num_steps_per_update
            tot_loss += loss.data.item()
            if num_iter == num_steps_per_update // 2:
                output.write(f'Epoch {epoch}, Step {steps}, Loss: {loss.data.item():.4f}\n')
            loss.backward()

            # Update weights during training
            if num_iter == num_steps_per_update and phase == 'train':
                steps += 1
                num_iter = 0
                optimizer.step()
                optimizer.zero_grad()
                # Update logs
                if steps % 10 == 0:
                    acc = float(correct / total)
                    output.write(
                        f'Epoch {epoch} {phase} Cls Loss: {tot_cls_loss / (10 * num_steps_per_update):.4f} '
                        f'Tot Loss: {tot_loss / 10:.4f} Accu: {acc:.4f}\n'
                    )
                    tot_loss = tot_cls_loss = 0.0

        if phase == 'test':
            val_score = float(correct / total)
            # Save model if it's the best or on even epochs
            if val_score > best_val_score or epoch % 2 == 0:
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_val_score': best_val_score
                }
                # Filename format: e.g., "./saved_weights_may/v1_epoch10_0.750.pt"
                model_name = f"{save_model}{dataset_name}_epoch{epoch}_{val_score:.3f}.pt"
                torch.save(checkpoint, model_name)
                output.write(f"{model_name}\n")

            output.write(
                f'VALIDATION: {phase} Cls Loss: {tot_cls_loss / num_iter:.4f} '
                f'Tot Loss: {(tot_loss * num_steps_per_update) / num_iter:.4f} Accu: {val_score:.4f}\n'
            )
            scheduler.step(tot_loss * num_steps_per_update / num_iter)
            if val_score > best_val_score:
                best_val_score = val_score

    output.close()