"""
Flask Web App for Pathological Gait Classification.

Routes:
    GET  /               -> Upload page
    POST /predict        -> Process CSV, run inference, return results page
    GET  /api/frames/<uid> -> Return skeleton frames as JSON for animation
    GET  /report/<uid>   -> Clinical report page (print-friendly)
"""

import os
import sys
import json
import uuid
import math
import numpy as np
import torch

from flask import Flask, request, render_template, jsonify, redirect, url_for

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_utils.preprocess import parse_csv, extract_sequence, normalize_skeleton, to_stgcn_tensor
from data_utils.skeleton_graph import GAIT_TYPES, BONE_CONNECTIONS, JOINT_NAMES
from models.stgcn import STGCN, STGCNLight

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ===== Global Model & Cache =====
MODEL = None
DEVICE = torch.device('cpu')
FRAME_CACHE = {}      # uid -> frame data for animation
ANALYSIS_CACHE = {}   # uid -> gait analysis results
RESULT_CACHE = {}     # uid -> prediction results for report

# ===== Joint Indices (Kinect v2) =====
JOINT = {
    'SpineBase': 0, 'SpineMid': 1, 'Neck': 2, 'Head': 3,
    'HipLeft': 12, 'KneeLeft': 13, 'AnkleLeft': 14, 'FootLeft': 15,
    'HipRight': 16, 'KneeRight': 17, 'AnkleRight': 18, 'FootRight': 19,
    'SpineShoulder': 20,
}

# ===== Clinical Descriptions =====
GAIT_DESCRIPTIONS = {
    'normal': {
        'name': 'Normal Gait',
        'description': 'A healthy, balanced walking pattern with symmetric stride length, proper heel-to-toe progression, and coordinated arm swing.',
        'affected': 'None',
        'severity': 'none',
        'color': '#4ade80',
    },
    'antalgic': {
        'name': 'Antalgic Gait',
        'description': 'A pain-avoidance gait where the person minimizes weight-bearing time on the affected leg. The stance phase on the painful side is shortened.',
        'affected': 'Hip, knee, or ankle joint (painful side)',
        'severity': 'moderate',
        'color': '#fb923c',
    },
    'lurch': {
        'name': 'Lurching Gait',
        'description': 'The trunk lurches backward upon heel strike of the affected leg. This compensatory movement indicates weakness in hip extensors.',
        'affected': 'Hip extensors (gluteus maximus)',
        'severity': 'moderate',
        'color': '#f97316',
    },
    'stiff_legged': {
        'name': 'Stiff-Legged Gait',
        'description': 'The affected leg does not bend at the knee during swing phase, creating an outward semicircular movement. Often seen in spastic conditions.',
        'affected': 'Knee joint – limited flexion',
        'severity': 'high',
        'color': '#ef4444',
    },
    'steppage': {
        'name': 'Steppage Gait',
        'description': 'The foot drops and scrapes the ground, requiring exaggerated knee lifting (high stepping). Indicates weakness in ankle dorsiflexors.',
        'affected': 'Ankle dorsiflexors (foot drop)',
        'severity': 'high',
        'color': '#e11d48',
    },
    'trendelenburg': {
        'name': 'Trendelenburg Gait',
        'description': 'The pelvis drops on the unsupported side during stance phase. The trunk lurches toward the stance leg. Indicates hip abductor weakness.',
        'affected': 'Hip abductors (gluteus medius)',
        'severity': 'moderate',
        'color': '#a855f7',
    },
}

# ===== Rehabilitation Exercises =====
REHAB_EXERCISES = {
    'normal': [],
    'antalgic': [
        {
            'name': 'Gentle Range of Motion',
            'description': 'Slowly move the affected joint through its full range without pain. Focus on controlled, smooth movements.',
            'sets': '3 sets × 10 reps',
            'target': 'Affected joint mobility',
            'difficulty': 'Easy',
            'icon': '🔄',
        },
        {
            'name': 'Aquatic Walking',
            'description': 'Walk in waist-deep water to reduce joint loading while maintaining movement patterns. Water buoyancy reduces weight-bearing stress.',
            'sets': '15–20 minutes',
            'target': 'Pain-free gait retraining',
            'difficulty': 'Easy',
            'icon': '🏊',
        },
        {
            'name': 'Seated Leg Press (Light)',
            'description': 'Use a leg press machine with minimal weight to strengthen the affected leg without full weight-bearing.',
            'sets': '3 sets × 12 reps',
            'target': 'Lower limb strength',
            'difficulty': 'Moderate',
            'icon': '🦵',
        },
        {
            'name': 'Static Balance Training',
            'description': 'Stand on the affected leg for gradually increasing durations. Use a wall for support as needed.',
            'sets': '5 × 30 seconds',
            'target': 'Proprioception & balance',
            'difficulty': 'Moderate',
            'icon': '⚖️',
        },
    ],
    'lurch': [
        {
            'name': 'Glute Bridges',
            'description': 'Lie on your back, bend knees, lift hips toward ceiling. Squeeze glutes at top. Hold 3 seconds. This directly targets the weak hip extensors.',
            'sets': '3 sets × 15 reps',
            'target': 'Gluteus maximus strength',
            'difficulty': 'Easy',
            'icon': '🍑',
        },
        {
            'name': 'Single-Leg Deadlift',
            'description': 'Stand on one leg, hinge at hips while extending the other leg behind. Keep back straight. Use support initially.',
            'sets': '3 sets × 10 each leg',
            'target': 'Hip extensor & hamstring',
            'difficulty': 'Moderate',
            'icon': '🏋️',
        },
        {
            'name': 'Step-Ups',
            'description': 'Step onto a raised platform (15–20cm), driving through the heel. Alternate legs. Increase height progressively.',
            'sets': '3 sets × 12 each leg',
            'target': 'Hip/knee extension power',
            'difficulty': 'Moderate',
            'icon': '🪜',
        },
        {
            'name': 'Prone Hip Extension',
            'description': 'Lie face down, lift one leg straight behind you without rotating hips. Hold 3 seconds. Isolates gluteus maximus.',
            'sets': '3 sets × 12 each leg',
            'target': 'Gluteus maximus isolation',
            'difficulty': 'Easy',
            'icon': '🔙',
        },
    ],
    'stiff_legged': [
        {
            'name': 'Hamstring Stretches',
            'description': 'Sit with one leg extended. Lean forward from hips toward toes. Hold 30 seconds. A key exercise for increasing knee flexion range.',
            'sets': '4 × 30 sec each leg',
            'target': 'Knee flexion range',
            'difficulty': 'Easy',
            'icon': '🧘',
        },
        {
            'name': 'Seated Knee Flexion/Extension',
            'description': 'Sit in a chair. Slowly bend and straighten the knee through full available range. Add ankle weight progressively.',
            'sets': '3 sets × 15 reps',
            'target': 'Knee joint mobility',
            'difficulty': 'Easy',
            'icon': '🦿',
        },
        {
            'name': 'Cycling (Stationary Bike)',
            'description': 'Pedal on a stationary bike with low resistance. The cyclic motion promotes knee flexion and smooth movement patterns.',
            'sets': '15–20 minutes',
            'target': 'Cyclic knee flexion',
            'difficulty': 'Moderate',
            'icon': '🚴',
        },
        {
            'name': 'Wall Slides',
            'description': 'Stand with back against wall. Slowly slide down bending knees to 45°–60°. Hold 5 seconds. Slide back up.',
            'sets': '3 sets × 10 reps',
            'target': 'Quadriceps & knee control',
            'difficulty': 'Moderate',
            'icon': '🧱',
        },
    ],
    'steppage': [
        {
            'name': 'Ankle Dorsiflexion with Band',
            'description': 'Sit with leg extended, resistance band around forefoot. Pull toes toward shin against resistance. The primary exercise for foot drop.',
            'sets': '3 sets × 15 reps',
            'target': 'Tibialis anterior strength',
            'difficulty': 'Easy',
            'icon': '🦶',
        },
        {
            'name': 'Heel Walking',
            'description': 'Walk on heels only for short distances. This forces ankle dorsiflexion and directly strengthens the weak muscles.',
            'sets': '4 × 15 meters',
            'target': 'Dorsiflexor activation',
            'difficulty': 'Moderate',
            'icon': '🚶',
        },
        {
            'name': 'Marble Pickup',
            'description': 'Use toes to pick up marbles from the floor and place them in a bowl. Improves fine motor control of foot intrinsic muscles.',
            'sets': '20 marbles × 3 sets',
            'target': 'Foot intrinsic muscles',
            'difficulty': 'Easy',
            'icon': '🔴',
        },
        {
            'name': 'Treadmill Training with Cues',
            'description': 'Walk on treadmill at slow speed while consciously lifting toes before each step. Verbal or visual cueing helps retrain the pattern.',
            'sets': '10–15 minutes',
            'target': 'Gait pattern retraining',
            'difficulty': 'Moderate',
            'icon': '🏃',
        },
    ],
    'trendelenburg': [
        {
            'name': 'Clamshells',
            'description': 'Lie on side with knees bent. Keep feet together, lift top knee. Hold 3 seconds. This is the gold standard for gluteus medius activation.',
            'sets': '3 sets × 15 each side',
            'target': 'Gluteus medius activation',
            'difficulty': 'Easy',
            'icon': '🐚',
        },
        {
            'name': 'Lateral Band Walks',
            'description': 'Place resistance band around ankles. Walk sideways in a half-squat position. Maintain tension throughout.',
            'sets': '3 × 15 steps each way',
            'target': 'Hip abductor endurance',
            'difficulty': 'Moderate',
            'icon': '↔️',
        },
        {
            'name': 'Single-Leg Standing',
            'description': 'Stand on the affected leg while keeping pelvis level. Focus on preventing the opposite hip from dropping. Use mirror for feedback.',
            'sets': '5 × 30 seconds each leg',
            'target': 'Pelvic stability',
            'difficulty': 'Moderate',
            'icon': '🧍',
        },
        {
            'name': 'Side-Lying Hip Abduction',
            'description': 'Lie on side with legs straight. Lift top leg toward ceiling keeping it straight. Do not rotate hip. Hold 3 seconds.',
            'sets': '3 sets × 12 each side',
            'target': 'Gluteus medius strength',
            'difficulty': 'Easy',
            'icon': '🦵',
        },
    ],
}


# ╔══════════════════════════════════════════════════════════════╗
# ║             GAIT BIOMECHANICAL ANALYSIS                     ║
# ╚══════════════════════════════════════════════════════════════╝

def calc_angle(a, b, c):
    """Calculate angle at point b given three 3D points (in degrees)."""
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return math.degrees(math.acos(cos_angle))


def analyze_gait(frames):
    """
    Extract biomechanical metrics from raw skeleton frames.
    
    Args:
        frames: list of frames, each frame is (25, 3) joint positions
    
    Returns:
        dict with gait analysis metrics
    """
    n_frames = len(frames)
    
    # Per-frame joint angles
    knee_left_angles = []
    knee_right_angles = []
    hip_left_angles = []
    hip_right_angles = []
    ankle_left_angles = []
    ankle_right_angles = []
    
    # Foot positions for stride analysis
    foot_left_y = []
    foot_right_y = []
    hip_left_y = []
    hip_right_y = []
    
    for frame in frames:
        # Knee angles: Hip -> Knee -> Ankle
        kl = calc_angle(frame[JOINT['HipLeft']], frame[JOINT['KneeLeft']], frame[JOINT['AnkleLeft']])
        kr = calc_angle(frame[JOINT['HipRight']], frame[JOINT['KneeRight']], frame[JOINT['AnkleRight']])
        knee_left_angles.append(kl)
        knee_right_angles.append(kr)
        
        # Hip angles: SpineMid -> Hip -> Knee
        hl = calc_angle(frame[JOINT['SpineMid']], frame[JOINT['HipLeft']], frame[JOINT['KneeLeft']])
        hr = calc_angle(frame[JOINT['SpineMid']], frame[JOINT['HipRight']], frame[JOINT['KneeRight']])
        hip_left_angles.append(hl)
        hip_right_angles.append(hr)
        
        # Ankle angles: Knee -> Ankle -> Foot
        al = calc_angle(frame[JOINT['KneeLeft']], frame[JOINT['AnkleLeft']], frame[JOINT['FootLeft']])
        ar = calc_angle(frame[JOINT['KneeRight']], frame[JOINT['AnkleRight']], frame[JOINT['FootRight']])
        ankle_left_angles.append(al)
        ankle_right_angles.append(ar)
        
        # Foot heights
        foot_left_y.append(frame[JOINT['FootLeft']][1])
        foot_right_y.append(frame[JOINT['FootRight']][1])
        hip_left_y.append(frame[JOINT['HipLeft']][1])
        hip_right_y.append(frame[JOINT['HipRight']][1])
    
    # Numpy arrays for analysis
    kl = np.array(knee_left_angles)
    kr = np.array(knee_right_angles)
    hl = np.array(hip_left_angles)
    hr = np.array(hip_right_angles)
    al = np.array(ankle_left_angles)
    ar = np.array(ankle_right_angles)
    
    # ---- Symmetry Analysis ----
    knee_symmetry = 1.0 - np.mean(np.abs(kl - kr)) / (np.mean(kl + kr) / 2 + 1e-8)
    hip_symmetry = 1.0 - np.mean(np.abs(hl - hr)) / (np.mean(hl + hr) / 2 + 1e-8)
    overall_symmetry = (knee_symmetry + hip_symmetry) / 2
    
    # ---- Range of Motion ----
    knee_rom_left = float(np.max(kl) - np.min(kl))
    knee_rom_right = float(np.max(kr) - np.min(kr))
    hip_rom_left = float(np.max(hl) - np.min(hl))
    hip_rom_right = float(np.max(hr) - np.min(hr))
    
    # ---- Step Height Analysis ----
    fl_y = np.array(foot_left_y)
    fr_y = np.array(foot_right_y)
    step_height_left = float(np.max(fl_y) - np.min(fl_y))
    step_height_right = float(np.max(fr_y) - np.min(fr_y))
    
    # ---- Pelvic Stability ----
    hl_y = np.array(hip_left_y)
    hr_y = np.array(hip_right_y)
    pelvic_tilt = np.mean(np.abs(hl_y - hr_y))
    pelvic_stability = max(0, 1.0 - pelvic_tilt * 10)  # Normalize
    
    return {
        # Per-frame data (for charts)
        'knee_left': [round(v, 1) for v in knee_left_angles],
        'knee_right': [round(v, 1) for v in knee_right_angles],
        'hip_left': [round(v, 1) for v in hip_left_angles],
        'hip_right': [round(v, 1) for v in hip_right_angles],
        'ankle_left': [round(v, 1) for v in ankle_left_angles],
        'ankle_right': [round(v, 1) for v in ankle_right_angles],
        
        # Summary metrics
        'knee_rom_left': round(knee_rom_left, 1),
        'knee_rom_right': round(knee_rom_right, 1),
        'hip_rom_left': round(hip_rom_left, 1),
        'hip_rom_right': round(hip_rom_right, 1),
        'knee_mean_left': round(float(np.mean(kl)), 1),
        'knee_mean_right': round(float(np.mean(kr)), 1),
        'hip_mean_left': round(float(np.mean(hl)), 1),
        'hip_mean_right': round(float(np.mean(hr)), 1),
        
        # Symmetry (0 to 1, 1 = perfect)
        'knee_symmetry': round(float(knee_symmetry) * 100, 1),
        'hip_symmetry': round(float(hip_symmetry) * 100, 1),
        'overall_symmetry': round(float(overall_symmetry) * 100, 1),
        
        # Step/stride
        'step_height_left': round(step_height_left, 4),
        'step_height_right': round(step_height_right, 4),
        
        # Pelvic
        'pelvic_stability': round(float(pelvic_stability) * 100, 1),
        
        'num_frames': n_frames,
    }


# ╔══════════════════════════════════════════════════════════════╗
# ║                     MODEL LOADING                           ║
# ╚══════════════════════════════════════════════════════════════╝

def load_model(model_path=None):
    """Load the trained ST-GCN model."""
    global MODEL, DEVICE
    
    if model_path is None:
        candidates = [
            'stgcn_gait_final.pth',
            'stgcn_gait_classifier.pth',
            'models/stgcn_gait_final.pth',
        ]
        for c in candidates:
            full = os.path.join(os.path.dirname(__file__), c)
            if os.path.exists(full):
                model_path = full
                break
    
    if model_path is None or not os.path.exists(model_path):
        print("WARNING: No trained model found! Place 'stgcn_gait_final.pth' in the project root.")
        print("The app will run but predictions will be random.")
        return False
    
    print(f"Loading model from: {model_path}")
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    
    model_type = checkpoint.get('model_type', 'stgcn')
    num_classes = checkpoint.get('num_classes', 6)
    in_channels = checkpoint.get('in_channels', 3)
    
    if model_type == 'stgcn_light':
        MODEL = STGCNLight(in_channels=in_channels, num_classes=num_classes)
    else:
        MODEL = STGCN(in_channels=in_channels, num_classes=num_classes)
    
    MODEL.load_state_dict(checkpoint['model_state_dict'])
    MODEL.to(DEVICE)
    MODEL.eval()
    print(f"Model loaded successfully ({model_type}, {sum(p.numel() for p in MODEL.parameters()):,} parameters)")
    return True


# ╔══════════════════════════════════════════════════════════════╗
# ║                       ROUTES                                ║
# ╚══════════════════════════════════════════════════════════════╝

@app.route('/')
def index():
    """Upload page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Process CSV upload and return prediction with analysis."""
    if 'file' not in request.files:
        return render_template('index.html', error='No file uploaded')
    
    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', error='No file selected')
    
    if not file.filename.endswith('.csv'):
        return render_template('index.html', error='Please upload a CSV file')
    
    uid = str(uuid.uuid4())[:8]
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], f'{uid}_{file.filename}')
    file.save(filepath)
    
    try:
        skeleton_data = parse_csv(filepath)
        if skeleton_data is None:
            return render_template('index.html', error='Could not parse CSV file. Ensure it is in Kinect v2 format.')
        
        sequence = extract_sequence(skeleton_data)
        if sequence is None:
            return render_template('index.html', 
                error=f'Not enough frames. Found {skeleton_data.shape[0]} frames, need at least 60.')
        
        # Store raw frames for visualization
        raw_frames = sequence.tolist()
        FRAME_CACHE[uid] = raw_frames
        
        # --- Gait Biomechanical Analysis ---
        analysis = analyze_gait(raw_frames)
        ANALYSIS_CACHE[uid] = analysis
        
        # Normalize and predict
        normalized = normalize_skeleton(sequence)
        tensor = to_stgcn_tensor(normalized)
        input_tensor = torch.FloatTensor(tensor).unsqueeze(0).to(DEVICE)
        
        if MODEL is not None:
            with torch.no_grad():
                logits = MODEL(input_tensor)
                # Temperature scaling for better-calibrated probabilities
                temperature = 2.0
                scaled_logits = logits / temperature
                probs = torch.nn.functional.softmax(scaled_logits, dim=1)
                probs = probs.cpu().numpy()[0]
                pred_class = int(np.argmax(probs))
        else:
            probs = np.random.dirichlet(np.ones(6))
            pred_class = np.argmax(probs)
        
        gait_type = GAIT_TYPES[pred_class]
        gait_info = GAIT_DESCRIPTIONS.get(gait_type, GAIT_DESCRIPTIONS['normal'])
        
        # Class probabilities
        class_probs = []
        for i, name in enumerate(GAIT_TYPES):
            info = GAIT_DESCRIPTIONS.get(name, {})
            class_probs.append({
                'name': info.get('name', name),
                'key': name,
                'probability': float(probs[i] * 100),
                'color': info.get('color', '#888'),
            })
        class_probs.sort(key=lambda x: x['probability'], reverse=True)
        
        # Rehabilitation exercises
        exercises = REHAB_EXERCISES.get(gait_type, [])
        
        # Cache results for report page
        RESULT_CACHE[uid] = {
            'filename': file.filename,
            'num_frames': skeleton_data.shape[0],
            'prediction': gait_info['name'],
            'gait_type': gait_type,
            'confidence': float(probs[pred_class] * 100),
            'description': gait_info['description'],
            'affected': gait_info['affected'],
            'severity': gait_info['severity'],
            'color': gait_info['color'],
            'class_probs': class_probs,
            'exercises': exercises,
        }
        
        return render_template('result.html',
            uid=uid,
            filename=file.filename,
            num_frames=skeleton_data.shape[0],
            used_frames=50,
            prediction=gait_info['name'],
            confidence=float(probs[pred_class] * 100),
            description=gait_info['description'],
            affected=gait_info['affected'],
            severity=gait_info['severity'],
            color=gait_info['color'],
            class_probs=class_probs,
            bone_connections=BONE_CONNECTIONS,
            joint_names=JOINT_NAMES,
            analysis=analysis,
            exercises=exercises,
        )
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return render_template('index.html', error=f'Error processing file: {str(e)}')
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


@app.route('/api/frames/<uid>')
def get_frames(uid):
    """Return skeleton frame data for animation."""
    if uid not in FRAME_CACHE:
        return jsonify({'error': 'Session expired. Please upload again.'}), 404
    
    return jsonify({
        'frames': FRAME_CACHE[uid],
        'bone_connections': BONE_CONNECTIONS,
        'joint_names': JOINT_NAMES,
        'num_frames': len(FRAME_CACHE[uid]),
    })


@app.route('/api/analysis/<uid>')
def get_analysis(uid):
    """Return gait analysis data as JSON."""
    if uid not in ANALYSIS_CACHE:
        return jsonify({'error': 'Session expired.'}), 404
    return jsonify(ANALYSIS_CACHE[uid])


@app.route('/report/<uid>')
def report(uid):
    """Render a print-friendly clinical report."""
    if uid not in RESULT_CACHE or uid not in ANALYSIS_CACHE:
        return render_template('index.html', error='Session expired. Please upload and analyze again.')
    
    result = RESULT_CACHE[uid]
    analysis = ANALYSIS_CACHE[uid]
    
    from datetime import datetime
    
    return render_template('report.html',
        uid=uid,
        report_date=datetime.now().strftime('%B %d, %Y at %I:%M %p'),
        result=result,
        analysis=analysis,
        exercises=result.get('exercises', []),
    )


if __name__ == '__main__':
    load_model()
    print("\n" + "=" * 50)
    print("Pathological Gait Classification Web App")
    print("Open http://127.0.0.1:5000 in your browser")
    print("=" * 50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
