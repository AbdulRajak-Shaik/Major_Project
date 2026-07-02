from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import os
import sqlite3
from database.db import get_user_by_username, execute_query, init_db
from models.logistic import LogisticHeartDiseaseModel
import pandas as pd
import subprocess
import sys

global_model = LogisticHeartDiseaseModel()
dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset', 'heart.csv')
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'global_model.pkl')

if os.path.exists(dataset_path):
    try:
        df = pd.read_csv(dataset_path)
        # Always train on full dataset first — this fits the scaler properly
        global_model.train(df)
        print("Baseline model trained on full dataset (scaler fitted).")
        
        # Then overlay federated weights (without overwriting the fitted scaler)
        if global_model.load_weights_only(model_path):
            print("Loaded Federated Global Model weights.")
        else:
            print("No federated global model found. Using baseline model.")
    except Exception as e:
        print(f"Failed to initialize global model: {e}")

app = Flask(__name__)
app.secret_key = 'super_secret_key_healthcare'

# Ensure DB initialized
if not os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'database', 'healthcare.db')):
    init_db()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        user = get_user_by_username(username)
        if user and user['password'] == password:
            session['user_id'] = user['id']
            session['role'] = user['role']
            session['username'] = user['username']
            
            if user['role'] == 'admin':
                return redirect(url_for('admin_dashboard'))
            elif user['role'] == 'hospital':
                return redirect(url_for('hospital_dashboard'))
            elif user['role'] == 'doctor':
                return redirect(url_for('doctor_dashboard'))
                
        return render_template('login.html', error="Invalid Credentials")
        
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        role = request.form['role']
        
        # Check if user exists
        existing = get_user_by_username(username)
        if existing:
            return render_template('register.html', error="Username already exists")
            
        try:
            execute_query("INSERT INTO users (username, password, role) VALUES (?, ?, ?)", 
                          (username, password, role), commit=True)
            return redirect(url_for('login'))
        except Exception as e:
            return render_template('register.html', error="Database error occurred.")
            
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

@app.route('/admin_dashboard')
def admin_dashboard():
    if session.get('role') != 'admin':
        return redirect(url_for('login'))
        
    # Get stats
    users_count = execute_query("SELECT COUNT(*) as count FROM users", fetchone=True)['count']
    hospitals_count = execute_query("SELECT COUNT(*) as count FROM hospitals", fetchone=True)['count']
    predictions_count = execute_query("SELECT COUNT(*) as count FROM predictions", fetchone=True)['count']
    
    rounds = execute_query("SELECT * FROM federated_rounds ORDER BY id DESC LIMIT 10", fetchall=True)
    
    return render_template('admin_dashboard.html', 
                           users_count=users_count, 
                           hospitals_count=hospitals_count,
                           predictions_count=predictions_count,
                           rounds=rounds)

@app.route('/hospital_dashboard')
def hospital_dashboard():
    if session.get('role') != 'hospital':
        return redirect(url_for('login'))
    return render_template('hospital_dashboard.html')

@app.route('/upload_dataset', methods=['POST'])
def upload_dataset():
    if session.get('role') != 'hospital':
        return redirect(url_for('login'))

    file = request.files.get('dataset_file')
    if not file or not file.filename.endswith('.csv'):
        return render_template('hospital_dashboard.html',
                               error='Please upload a valid CSV file.')
    try:
        import io
        raw_df = pd.read_csv(io.BytesIO(file.read()))

        # Step 1: Detect target column BEFORE encoding
        TARGET_CANDIDATES = ['num', 'target', 'HeartDisease', 'heart_disease',
                             'condition', 'label', 'class', 'output', 'disease']
        target_col = None
        for candidate in TARGET_CANDIDATES:
            if candidate in raw_df.columns:
                target_col = candidate
                break
        if target_col is None:
            target_col = raw_df.columns[-1]

        # Step 2: Drop non-predictive metadata columns (keep target)
        DROP_COLS = ['id', 'dataset', 'index', 'patient_id', 'name']
        cols_to_drop = [c for c in DROP_COLS if c in raw_df.columns and c != target_col]
        raw_df = raw_df.drop(columns=cols_to_drop, errors='ignore')

        # Step 3: Only drop rows where the TARGET is missing
        raw_df = raw_df.dropna(subset=[target_col])

        # Step 4: Explicitly map known string columns to UCI standard integers
        # This prevents pd.factorize from randomly scrambling the feature space!
        def clean_val(v):
            return str(v).lower().strip() if pd.notnull(v) else ""

        if 'sex' in raw_df.columns:
            raw_df['sex'] = raw_df['sex'].apply(lambda x: 1 if 'male' in clean_val(x) and 'female' not in clean_val(x) else (0 if 'female' in clean_val(x) else x))
        if 'cp' in raw_df.columns:
            raw_df['cp'] = raw_df['cp'].apply(lambda x: 1 if 'typical' in clean_val(x) and 'atypical' not in clean_val(x) else (2 if 'atypical' in clean_val(x) else (3 if 'non' in clean_val(x) else (4 if 'asymptom' in clean_val(x) else x))))
        if 'fbs' in raw_df.columns:
            raw_df['fbs'] = raw_df['fbs'].apply(lambda x: 1 if clean_val(x) in ['true', 'yes', '1'] or x is True else (0 if clean_val(x) in ['false', 'no', '0'] or x is False else x))
        if 'exang' in raw_df.columns:
            raw_df['exang'] = raw_df['exang'].apply(lambda x: 1 if clean_val(x) in ['true', 'yes', '1'] or x is True else (0 if clean_val(x) in ['false', 'no', '0'] or x is False else x))
        if 'restecg' in raw_df.columns:
            raw_df['restecg'] = raw_df['restecg'].apply(lambda x: 0 if 'norm' in clean_val(x) else (1 if 'st' in clean_val(x) or 'abnorm' in clean_val(x) else (2 if 'hyper' in clean_val(x) or 'lv' in clean_val(x) else x)))
        if 'slope' in raw_df.columns:
            raw_df['slope'] = raw_df['slope'].apply(lambda x: 1 if 'up' in clean_val(x) else (2 if 'flat' in clean_val(x) else (3 if 'down' in clean_val(x) else x)))
        if 'thal' in raw_df.columns:
            raw_df['thal'] = raw_df['thal'].apply(lambda x: 3 if 'norm' in clean_val(x) else (6 if 'fix' in clean_val(x) else (7 if 'revers' in clean_val(x) else x)))

        # For any remaining string/boolean columns, fallback to factorize
        for col in raw_df.columns:
            if raw_df[col].dtype == object or str(raw_df[col].dtype) == 'bool':
                raw_df[col] = pd.factorize(raw_df[col])[0]
            raw_df[col] = pd.to_numeric(raw_df[col], errors='coerce')

        # Step 5: Fill remaining missing values with column median (NOT dropna)
        raw_df = raw_df.fillna(raw_df.median(numeric_only=True))

        # Step 6: Rename target to 'num' and binarize (0 vs >0)
        if target_col != 'num':
            raw_df = raw_df.rename(columns={target_col: 'num'})
        raw_df['num'] = raw_df['num'].apply(lambda x: 1 if x > 0 else 0)

        # Step 7: Select the 13 standard UCI feature columns if they exist
        UCI_FEATURES = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
                        'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        
        # Auto-map misspelled columns (like 'thalch' -> 'thalach')
        col_rename_map = {}
        for c in raw_df.columns:
            if c not in UCI_FEATURES and c != 'num':
                if c == 'thalch': col_rename_map[c] = 'thalach'
                
        if col_rename_map:
            raw_df = raw_df.rename(columns=col_rename_map)

        feature_cols = [c for c in raw_df.columns if c != 'num']
        matching_uci = [c for c in UCI_FEATURES if c in feature_cols]
        if len(matching_uci) == 13:
            raw_df = raw_df[UCI_FEATURES + ['num']]
        elif len(feature_cols) >= 13:
            raw_df = raw_df[feature_cols[:13] + ['num']]

        if len(raw_df) < 5:
            return render_template('hospital_dashboard.html',
                                   error=f'Too few valid rows ({len(raw_df)}) after processing. Check your file.')

        # Step 8: Save preprocessed CSV
        save_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'dataset',
            f"{session['username']}_data.csv"
        )
        raw_df.to_csv(save_path, index=False)
        high = int(raw_df['num'].sum())
        low = len(raw_df) - high
        return render_template('hospital_dashboard.html',
                               success=f'Dataset uploaded! {len(raw_df)} records saved '
                                       f'({high} high-risk, {low} low-risk).')

    except Exception as e:
        return render_template('hospital_dashboard.html',
                               error=f'Upload failed: {str(e)}')

@app.route('/doctor_dashboard', methods=['GET', 'POST'])
def doctor_dashboard():
    if session.get('role') != 'doctor':
        return redirect(url_for('login'))

    prediction = None
    if request.method == 'POST':
        data = request.form.to_dict()
        try:
            # Reload federated weights without overwriting the fitted scaler
            if os.path.exists(model_path):
                global_model.load_weights_only(model_path)

            features_dict = {k: float(v) for k, v in data.items()}
            if global_model.is_trained:
                pred, prob = global_model.predict(features_dict)
                risk_level = 'High Risk' if pred == 1 else 'Low Risk'
                probability = round(prob * 100, 2)
                prediction = {
                    'risk_level': risk_level,
                    'probability': probability
                }
                # Save prediction to database
                execute_query(
                    "INSERT INTO predictions (doctor_id, risk_level, probability) VALUES (?, ?, ?)",
                    (session['user_id'], risk_level, probability),
                    commit=True
                )
            else:
                prediction = {'risk_level': 'Model not trained', 'probability': 0.0}
        except Exception as e:
            prediction = {'risk_level': f'Error: {str(e)}', 'probability': 0.0}

    # Fetch recent predictions by this doctor
    history = execute_query(
        "SELECT * FROM predictions WHERE doctor_id = ? ORDER BY id DESC LIMIT 10",
        (session['user_id'],), fetchall=True
    )

    return render_template('doctor_dashboard.html', prediction=prediction, history=history)

@app.route('/start_fl_round', methods=['POST'])
def start_fl_round():
    if session.get('role') != 'admin':
        return jsonify({'error': 'Unauthorized'}), 401
    
    # Launch federated learning asynchronously
    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'federated', 'run_fl.py')
    subprocess.Popen([sys.executable, script_path])
    
    return jsonify({'success': True, 'message': 'Federated Learning Round Started asynchronously!'})

@app.route('/research_dashboard')
def research_dashboard():
    # BUG FIX: Added login guard — route was previously accessible without authentication
    if session.get('role') != 'admin':
        return redirect(url_for('login'))

    from evaluation.comparison import evaluate_models
    from evaluation.communication import evaluate_communication_cost
    from evaluation.latency import evaluate_latency
    comp_results = evaluate_models()
    comm_results = evaluate_communication_cost()
    lat_results  = evaluate_latency()

    # BUG FIX: Ensure lat_results always has required keys so template never crashes
    lat_results.setdefault('avg_federated_latency', 'N/A')
    lat_results.setdefault('max_federated_latency', 'N/A')
    lat_results.setdefault('min_federated_latency', 'N/A')
    lat_results.setdefault('centralized_latency', 'N/A')

    return render_template('research_dashboard.html', comp=comp_results, comm=comm_results, lat=lat_results)

@app.route('/privacy_dashboard')
def privacy_dashboard():
    return render_template('privacy_dashboard.html')

@app.route('/architecture')
def architecture():
    return render_template('architecture.html')

# --- New OCR Medical Report Scan Routes ---
@app.route('/scan_report', methods=['GET'])
def scan_report():
    if session.get('role') != 'doctor':
        return redirect(url_for('login'))
    return redirect(url_for('doctor_dashboard', scan=True))

@app.route('/upload_report', methods=['POST'])
def upload_report():
    if session.get('role') != 'doctor':
        return jsonify({'success': False, 'error': 'Unauthorized access'}), 403

    if 'report_file' not in request.files:
        return jsonify({'success': False, 'error': 'No file provided'}), 400

    file = request.files['report_file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'Empty filename'}), 400

    # Validate file type
    allowed_extensions = {'.pdf', '.png', '.jpg', '.jpeg'}
    _, ext = os.path.splitext(file.filename.lower())
    if ext not in allowed_extensions:
        return jsonify({'success': False, 'error': f'Unsupported file format: {ext}. Allowed: PDF, PNG, JPG, JPEG'}), 400

    # Ensure upload directory exists
    upload_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'temp_uploads')
    os.makedirs(upload_dir, exist_ok=True)

    from werkzeug.utils import secure_filename
    filename = secure_filename(file.filename)
    file_path = os.path.join(upload_dir, filename)

    try:
        # Save file temporarily
        file.save(file_path)

        # Parse file using OCR/PDF parser
        from ocr.report_parser import parse_report_file
        result = parse_report_file(file_path)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500
    finally:
        # Clean up temporary file
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass

@app.route('/extract_parameters', methods=['POST'])
def extract_parameters_route():
    if session.get('role') != 'doctor':
        return jsonify({'success': False, 'error': 'Unauthorized'}), 403

    raw_text = request.json.get('text', '') if request.is_json else request.form.get('text', '')
    if not raw_text:
        return jsonify({'success': False, 'error': 'No text provided'}), 400

    try:
        from ocr.parameter_extractor import extract_parameters
        parameters = extract_parameters(raw_text)
        return jsonify({'success': True, 'parameters': parameters})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
