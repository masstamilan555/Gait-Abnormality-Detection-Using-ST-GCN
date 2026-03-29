"""Quick test: load the Kaggle-trained model and verify it works."""
import torch, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.stgcn import STGCN

model = STGCN(in_channels=3, num_classes=6)
cp = torch.load('stgcn_gait_final.pth', map_location='cpu', weights_only=False)
print(f"Checkpoint keys: {list(cp.keys())}")
print(f"Model type: {cp.get('model_type')}")

model.load_state_dict(cp['model_state_dict'])
model.eval()
print("Model loaded successfully!")

x = torch.randn(1, 3, 50, 25)
probs, pred = model.predict(x)
print(f"Random input prediction: class {pred.item()}")
print(f"Probabilities: {[f'{p:.3f}' for p in probs[0].tolist()]}")

# Test with real CSV
from data_utils.preprocess import parse_csv, extract_sequence, normalize_skeleton, to_stgcn_tensor
csv_path = r'Pathological_Gaits\human10_antalgic1\human10_antalgic1_SkeletonData1.csv'
data = parse_csv(csv_path)
seq = extract_sequence(data)
norm = normalize_skeleton(seq)
tensor = to_stgcn_tensor(norm)
inp = torch.FloatTensor(tensor).unsqueeze(0)
probs, pred = model.predict(inp)
from data_utils.skeleton_graph import GAIT_TYPES
print(f"\nReal CSV prediction: {GAIT_TYPES[pred.item()]} ({probs[0][pred.item()].item()*100:.1f}%)")
for i, g in enumerate(GAIT_TYPES):
    print(f"  {g}: {probs[0][i].item()*100:.1f}%")
