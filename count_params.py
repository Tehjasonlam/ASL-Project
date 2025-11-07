import torch
import sys

def main():
    if len(sys.argv) != 2:
        print("Usage: python script.py <weight_path>")
        sys.exit(1)
    
    weight_path = sys.argv[1]
    
    obj = torch.load(weight_path)
    
    if isinstance(obj, torch.nn.Module):
        total_params = sum(p.numel() for p in obj.parameters() if p.requires_grad)
    elif isinstance(obj, dict):
        if 'model_state_dict' in obj:
            state_dict = obj['model_state_dict']
        elif 'state_dict' in obj:
            state_dict = obj['state_dict']
        else:
            state_dict = obj
        buffer_suffixes = ['running_mean', 'running_var', 'num_batches_tracked']
        total_params = sum(v.numel() for k, v in state_dict.items() if isinstance(v, torch.Tensor) and k.split('.')[-1] not in buffer_suffixes)
    else:
        raise ValueError("Loaded object is neither a model nor a dict")
    
    print(f"Total tunable parameters: {total_params:,}")

if __name__ == "__main__":
    main()