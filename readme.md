###  ASL Citizen Model Training and Testing
This repository contains code for training and testing models on the ASL Citizen dataset for isolated sign language recognition. The dataset can be downloaded from ASL Citizen Dataset.

## File Descriptions
videotransforms.py: Defines video transformation functions such as random cropping, center cropping, and horizontal flipping, which are essential for preprocessing video data. These transformations are applied during training and testing to augment and standardize video inputs.

aslcitizen_testing.py: Provides a script to evaluate a pretrained model on the ASL Citizen test dataset, generating performance metrics like accuracy, recall, DCG, and MRR. It outputs detailed results including confusion matrices and user-specific statistics to text and CSV files.

aslcitizen_training.py: Contains code to train a model (I3D or X3D) on the ASL Citizen dataset, managing data loading, model optimization, and training loops. It saves model weights periodically, appending validation accuracy to the filenames for easy tracking.

pytorch_x3d.py: Implements the X3D model architecture in PyTorch, a 3D convolutional neural network optimized for efficient video classification. It leverages pretrained weights from torch.hub when initialized with pretrained=True.

pytorch_i3d.py: Offers an implementation of the I3D model in PyTorch, a 3D convolutional network designed for video analysis and action recognition. It includes functionality to replace the logit layer and optionally load pretrained weights, though it defaults to random initialization in this setup.

aslcitizen_dataset.py: Defines a custom dataset class for the ASL Citizen dataset, loading and preprocessing video data from file paths in a CSV. It handles frame standardization, padding, and label encoding, returning tensors suitable for PyTorch data loaders.

subset.py: Manages evaluation on a subset of the ASL Citizen dataset, focusing on overlapping glosses with datasets like WLASL for comparative analysis. It tests a pretrained I3D model and computes metrics like DCG and MRR on this subset.

## Using Pretrained Models in Training
When you run aslcitizen_training.py with --model_type x3d, the X3D model is initialized with pretrained weights (e.g., from Kinetics 400) by default, as specified by pretrained=True in pytorch_x3d.py.

To train a model, execute: `python aslcitizen_training.py --model_type [i3d|x3d]`

Before running, update the dataset and CSV file paths in aslcitizen_training.py to match your local setup.

## Testing with Existing Model Weights
The aslcitizen_testing.py script allows direct evaluation of existing model weights by specifying the --weights_path argument with the path to your .pt file (e.g., weights saved from training).
Run it with --model_type [i3d|x3d] to match the model architecture of your weights, and it will load the specified weights using load_state_dict for testing on the ASL Citizen test set.

Example command: `python aslcitizen_testing.py --model_type [i3d|x3d] --weights_path path/to/weights.pt`

Ensure dataset and CSV paths are updated in aslcitizen_testing.py (lines 56-58) before execution.