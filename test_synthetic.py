"""Test all synthetic CSVs against the Flask app."""
import requests, os, re

test_dir = r'd:\Masstamilan\Gait project\New folder\patho -using kinect\test app'

for fname in sorted(os.listdir(test_dir)):
    if not fname.endswith('.csv'):
        continue
    fpath = os.path.join(test_dir, fname)
    with open(fpath, 'rb') as f:
        r = requests.post('http://127.0.0.1:5000/predict', files={'file': f})
    
    if r.status_code == 200:
        pred_match = re.search(r'badge-text[^>]*>([^<]+)', r.text)
        conf_match = re.search(r'confidence-ring[^>]*data-value="([\d.]+)"', r.text)
        if not conf_match:
            conf_match = re.search(r'(\d+\.\d)%', r.text)

        pred = pred_match.group(1).strip() if pred_match else '???'
        conf = conf_match.group(1).strip() if conf_match else '?'

        expected = fname.split('_sample')[0]
        correct = expected.replace('_', '') in pred.lower().replace(' ', '').replace('-', '')
        mark = 'OK' if correct else 'MISS'
        print(f"[{mark:4s}] {fname:32s} -> {pred:22s} {conf:>6s}%")
    else:
        print(f"[ERR ] {fname:32s} -> HTTP {r.status_code}")
